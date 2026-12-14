"""Server process management and Prometheus speculative metrics collection."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .catalog import DrafterSpec, TargetModelSpec
from .downloader import ResolvedArtifacts
from .gguf_probe import GgufDraftInfo, inspect_gguf
from .runtime import UnslothRuntime


@dataclass(frozen=True)
class LaunchPlan:
    """Fully resolved command and metadata to launch a model server."""

    engine: str
    cmd: List[str]
    env: Dict[str, str]
    effective_spec_type: Optional[str]
    effective_n_max: Optional[int]
    effective_p_min: Optional[float]
    warnings: List[str]
    draft_info: Optional[GgufDraftInfo] = None


@dataclass(frozen=True)
class SpecMetrics:
    """Speculative decoding counters parsed from llama-server /metrics."""

    predicted_tokens: int
    predicted_seconds: float
    draft_tokens: int
    accepted_tokens: int
    verify_steps: int

    @property
    def acceptance_rate(self) -> Optional[float]:
        return (self.accepted_tokens / self.draft_tokens) if self.draft_tokens > 0 else None

    @property
    def mean_acceptance_length(self) -> Optional[float]:
        return (1.0 + self.accepted_tokens / self.verify_steps) if self.verify_steps > 0 else None

    @property
    def decode_tok_per_s(self) -> Optional[float]:
        return (self.predicted_tokens / self.predicted_seconds) if self.predicted_seconds > 0 else None


def _negotiate_drafter_settings(
    model: TargetModelSpec,
    drafter: Optional[DrafterSpec],
    artifacts: ResolvedArtifacts,
    *,
    with_vision: bool,
    draft_n_max: Optional[int],
    draft_p_min: Optional[float],
    draft_sampling: Optional[str],
    force_spec_type: Optional[str] = None,
) -> Tuple[Optional[str], Optional[int], Optional[float], Optional[str], List[str], Optional[GgufDraftInfo]]:
    """Inspect local draft GGUF headers to resolve safe spec flags and surface incompatibilities."""
    warnings: List[str] = []
    if artifacts.draft_path is None:
        return None, None, None, None, warnings, None

    requested_spec = force_spec_type or (drafter.spec_type if drafter else "draft-dspark")
    n_max = draft_n_max if draft_n_max is not None else (drafter.default_n_max if drafter else 4)
    p_min = draft_p_min if draft_p_min is not None else (drafter.default_p_min if drafter else 0.0)
    sampling = draft_sampling or (drafter.default_sampling if drafter else "greedy")

    draft_info: Optional[GgufDraftInfo] = None
    if not artifacts.draft_path.is_file():
        warnings.append(
            f"Draft GGUF is not cached locally yet ({artifacts.draft_path}); "
            f"skipping header inspection and using catalog --spec-type {requested_spec}."
        )
        if drafter and drafter.compatibility_note:
            warnings.append(drafter.compatibility_note)
        if with_vision and drafter and drafter.vision_warning:
            warnings.append(drafter.vision_warning)
        return requested_spec, n_max, p_min, sampling, warnings, None

    try:
        draft_info = inspect_gguf(artifacts.draft_path)
    except Exception as exc:
        warnings.append(f"Could not inspect draft GGUF header ({exc}); passing --spec-type {requested_spec}.")
        return requested_spec, n_max, p_min, sampling, warnings, None

    if draft_info.arch == "dspark":
        raise RuntimeError(
            f"Draft file {artifacts.draft_path.name} uses experimental architecture 'dspark', "
            "which is not supported by Unsloth's llama.cpp runtime (requires 'dflash' arch with "
            "markov/selector tensors or 'gemma4-assistant')."
        )

    effective_spec = force_spec_type or draft_info.effective_spec_type(requested_spec)
    if effective_spec != requested_spec:
        warnings.append(
            f"Requested '{requested_spec}' but {artifacts.draft_path.name} has arch={draft_info.arch!r}, "
            f"markov={draft_info.has_markov}, dflash2_selector={draft_info.has_dflash2_selector}; "
            f"auto-selecting --spec-type {effective_spec}."
        )
        if drafter and drafter.compatibility_note:
            warnings.append(drafter.compatibility_note)

    if effective_spec == "draft-dspark" and p_min > 0.0 and not draft_info.has_confidence_head:
        warnings.append(
            f"Draft {artifacts.draft_path.name} has no confidence head (conf_proj); "
            f"clamping --spec-draft-p-min from {p_min} to 0.0."
        )
        p_min = 0.0

    if with_vision and drafter and drafter.vision_warning:
        try:
            target_info = inspect_gguf(artifacts.target_path)
            if target_info.has_mrope_sections and not draft_info.has_mrope_sections:
                warnings.append(drafter.vision_warning)
        except Exception:
            warnings.append(drafter.vision_warning)

    return effective_spec, n_max, p_min, sampling, warnings, draft_info


def build_launch_plan(
    runtime: UnslothRuntime,
    model: TargetModelSpec,
    drafter: Optional[DrafterSpec],
    artifacts: ResolvedArtifacts,
    *,
    engine: str = "llama",
    host: str = "0.0.0.0",
    port: int = 8000,
    alias: Optional[str] = None,
    ctx_size: Optional[int] = None,
    parallel: int = 8,
    gpu_layers: str = "all",
    with_vision: bool = True,
    draft_n_max: Optional[int] = None,
    draft_p_min: Optional[float] = None,
    draft_sampling: Optional[str] = None,
    force_spec_type: Optional[str] = None,
    cache_type_k: Optional[str] = None,
    cache_type_v: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
) -> LaunchPlan:
    """Build the command line and environment for Unsloth's llama-server or `unsloth run`."""
    effective_ctx = ctx_size or model.default_ctx_size
    served_alias = alias or model.key

    (
        effective_spec,
        n_max,
        p_min,
        sampling,
        warnings,
        draft_info,
    ) = _negotiate_drafter_settings(
        model,
        drafter,
        artifacts,
        with_vision=with_vision,
        draft_n_max=draft_n_max,
        draft_p_min=draft_p_min,
        draft_sampling=draft_sampling,
        force_spec_type=force_spec_type,
    )

    llama_flags: List[str] = [
        "--host",
        host,
        "--port",
        str(port),
        "--alias",
        served_alias,
        "--ctx-size",
        str(effective_ctx),
        "--parallel",
        str(parallel),
        "--kv-unified",
        "--flash-attn",
        "on",
        "--n-gpu-layers",
        str(gpu_layers),
        "--jinja",
        "--metrics",
    ]
    if cache_type_k:
        llama_flags.extend(["--cache-type-k", cache_type_k])
    if cache_type_v:
        llama_flags.extend(["--cache-type-v", cache_type_v])
    if artifacts.mmproj_path is not None:
        llama_flags.extend(["--mmproj", str(artifacts.mmproj_path)])
    else:
        llama_flags.append("--no-mmproj")

    llama_flags.extend(model.extra_llama_args)

    if artifacts.draft_path is not None and effective_spec:
        llama_flags.extend(
            [
                "--model-draft",
                str(artifacts.draft_path),
                "--spec-type",
                effective_spec,
                "--spec-draft-n-max",
                str(n_max),
                "--spec-draft-p-min",
                f"{p_min:.2f}",
            ]
        )
        if sampling and effective_spec in ("draft-dspark", "draft-dflash", "draft-dflash2"):
            llama_flags.extend(["--spec-draft-sampling", sampling])

    if extra_args:
        llama_flags.extend(extra_args)

    env = dict(os.environ)

    if engine == "studio":
        if runtime.unsloth_bin is None:
            raise RuntimeError(
                "Unsloth CLI binary not found. Install Unsloth first: "
                "curl -fsSL https://unsloth.ai/install.sh | sh"
            )
        studio_cmd: List[str] = [
            str(runtime.unsloth_bin),
            "run",
            "--model",
            str(artifacts.target_path),
            "--api-only",
            "--host",
            host,
            "--port",
            str(port),
            "--max-seq-length",
            str(effective_ctx),
            "--parallel",
            str(parallel),
            "--yes",
        ]
        # Strip flags managed directly by `unsloth run` before forwarding passthrough llama-server args.
        managed = {"--host", "--port", "--ctx-size", "--parallel"}
        passthrough: List[str] = []
        skip_next = False
        for tok in llama_flags:
            if skip_next:
                skip_next = False
                continue
            if tok in managed:
                skip_next = True
                continue
            passthrough.append(tok)
        if passthrough:
            studio_cmd.append("--")
            studio_cmd.extend(passthrough)
        return LaunchPlan(
            engine="studio",
            cmd=studio_cmd,
            env=env,
            effective_spec_type=effective_spec,
            effective_n_max=n_max,
            effective_p_min=p_min,
            warnings=warnings,
            draft_info=draft_info,
        )

    if runtime.llama_server is None:
        raise RuntimeError(
            "Unsloth llama-server binary not found under ~/.unsloth/llama.cpp. "
            "Run `unsloth studio setup` or `curl -fsSL https://unsloth.ai/install.sh | sh`."
        )

    cmd = [str(runtime.llama_server), "-m", str(artifacts.target_path), *llama_flags]
    return LaunchPlan(
        engine="llama",
        cmd=cmd,
        env=env,
        effective_spec_type=effective_spec,
        effective_n_max=n_max,
        effective_p_min=p_min,
        warnings=warnings,
        draft_info=draft_info,
    )


def wait_for_ready(
    base_url: str,
    proc: subprocess.Popen,
    *,
    timeout_s: float = 300.0,
) -> None:
    """Poll /health (or /v1/models) until the server is ready or the process exits."""
    health_url = base_url.rstrip("/")
    if health_url.endswith("/v1"):
        root_url = health_url[:-3]
    else:
        root_url = health_url
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"Server exited early with code {rc}")
        for probe in (f"{root_url}/health", f"{root_url}/v1/models"):
            try:
                req = urllib.request.Request(probe, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except urllib.error.HTTPError as err:
                # 401 from Unsloth Studio still proves HTTP listener readiness.
                if err.code == 401:
                    return
            except Exception:
                pass
        time.sleep(0.5)
    raise TimeoutError(f"Server at {root_url} did not become ready within {timeout_s:.0f}s")


def stop_process(proc: subprocess.Popen, grace_s: float = 10.0) -> None:
    """Terminate a child server process cleanly."""
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def fetch_spec_metrics(base_url: str) -> Optional[SpecMetrics]:
    """Fetch and parse speculative decoding Prometheus counters from llama-server."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(f"{root}/metrics", timeout=5.0) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:
        return None

    def _metric_val(name: str) -> float:
        m = re.search(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)$", text, re.M)
        return float(m.group(1)) if m else 0.0

    return SpecMetrics(
        predicted_tokens=int(_metric_val("llamacpp:tokens_predicted_total")),
        predicted_seconds=_metric_val("llamacpp:tokens_predicted_seconds_total"),
        draft_tokens=int(_metric_val("llamacpp:spec_decode_num_draft_tokens_total")),
        accepted_tokens=int(_metric_val("llamacpp:spec_decode_num_accepted_tokens_total")),
        verify_steps=int(_metric_val("llamacpp:spec_decode_num_drafts_total")),
    )
