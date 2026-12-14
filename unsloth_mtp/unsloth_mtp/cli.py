"""Easy-to-use CLI to run Unsloth models with DSpark, DFlash, and MTP for qwen_grading_bench."""

from __future__ import annotations

import base64
import json
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .bench_runner import (
    DEFAULT_BENCH_DIR,
    build_bench_command,
    run_analyze,
    summarize_results,
)
from .catalog import (
    MODELS,
    VALID_MTP_METHODS,
    normalize_method,
    resolve_drafter,
    resolve_model,
)
from .downloader import is_file_cached, resolve_artifacts
from .runtime import (
    check_port_available,
    find_unsloth_runtime,
    get_gpu_summary,
    get_memory_summary_gib,
)
from .server import (
    SpecMetrics,
    build_launch_plan,
    fetch_spec_metrics,
    stop_process,
    wait_for_ready,
)

app = typer.Typer(
    name="unsloth-mtp",
    no_args_is_help=True,
    help=(
        "Run open-source models via Unsloth with DSpark, DFlash, or MTP speculative "
        "decoding and benchmark them on qwen_grading_bench."
    ),
)
console = Console()
err_console = Console(stderr=True)


def _format_cmd(cmd: List[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _print_spec_metrics(metrics: Optional[SpecMetrics]) -> None:
    if metrics is None:
        return
    table = Table(title="Speculative Decoding Metrics (/metrics)", show_header=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Predicted tokens", str(metrics.predicted_tokens))
    if metrics.decode_tok_per_s is not None:
        table.add_row("Decode throughput", f"{metrics.decode_tok_per_s:.2f} tok/s")
    table.add_row("Draft tokens generated", str(metrics.draft_tokens))
    table.add_row("Draft tokens accepted", str(metrics.accepted_tokens))
    table.add_row("Verify steps", str(metrics.verify_steps))
    if metrics.acceptance_rate is not None:
        table.add_row("Draft acceptance rate", f"{metrics.acceptance_rate:.3f}")
    if metrics.mean_acceptance_length is not None:
        table.add_row("Mean acceptance length", f"{metrics.mean_acceptance_length:.3f}")
    console.print(table)


def _pick_free_port(start_port: int, host: str) -> int:
    for port in range(start_port, start_port + 50):
        if check_port_available(host, port):
            return port
    raise RuntimeError(f"No free port found in range {start_port}..{start_port + 49}")


def _prepare_plan(
    *,
    model_name: str,
    mtp: str,
    quant: Optional[str],
    draft_quant: Optional[str],
    draft_repo: Optional[str],
    draft_file: Optional[str],
    spec_type: Optional[str],
    draft_n_max: Optional[int],
    draft_p_min: Optional[float],
    draft_sampling: Optional[str],
    engine: str,
    host: str,
    port: int,
    alias: Optional[str],
    ctx_size: Optional[int],
    parallel: int,
    gpu_layers: str,
    vision: bool,
    cache_type_k: Optional[str],
    cache_type_v: Optional[str],
    local_only: bool,
    hf_token: Optional[str],
    llama_args: Optional[List[str]],
    dry_run: bool = False,
):
    model = resolve_model(model_name)
    drafter = resolve_drafter(model, mtp)
    rt = find_unsloth_runtime()
    artifacts = resolve_artifacts(
        model,
        drafter,
        quant=quant,
        draft_quant=draft_quant,
        draft_repo_override=draft_repo,
        draft_file_override=draft_file,
        with_vision=vision,
        local_only=local_only,
        token=hf_token,
        dry_run=dry_run,
    )
    plan = build_launch_plan(
        rt,
        model,
        drafter,
        artifacts,
        engine=engine,
        host=host,
        port=port,
        alias=alias,
        ctx_size=ctx_size,
        parallel=parallel,
        gpu_layers=gpu_layers,
        with_vision=vision,
        draft_n_max=draft_n_max,
        draft_p_min=draft_p_min,
        draft_sampling=draft_sampling,
        force_spec_type=spec_type,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        extra_args=llama_args,
    )
    return model, drafter, rt, artifacts, plan


def _print_bench_summary(bench_dir: Path, run_tag: str, analyze: bool) -> None:
    results_path = bench_dir / f"results_{run_tag}.json"
    ref_path = bench_dir / "reference.json"
    if not results_path.is_file():
        return
    if analyze and ref_path.is_file():
        summary = summarize_results(results_path, ref_path)
        if summary["students_evaluated"] == summary["total_students_in_ref"]:
            run_analyze(bench_dir=bench_dir, tags=[run_tag])
            return
        table = Table(title=f"Grading Summary ({run_tag}, subset)", show_header=False)
        table.add_column("Field", style="cyan")
        table.add_column("Value")
        table.add_row("Students", f"{summary['students_evaluated']}/{summary['total_students_in_ref']}")
        table.add_row("In-range %", f"{summary['in_range_pct']}%")
        table.add_row("Parse failures", str(summary["parse_failures"]))
        table.add_row("OCR / Grade secs", f"{summary['ocr_secs']}s / {summary['grade_secs']}s")
        for sname, tots in summary["student_totals"].items():
            table.add_row(sname, f"{tots} (ref {summary['ref_totals'][sname]})")
        console.print(table)


@app.command("list")
def list_models() -> None:
    """List supported models, DSpark/DFlash/MTP drafters, and local cache status."""
    table = Table(title="Supported Unsloth Models & MTP Implementations")
    table.add_column("Model", style="bold cyan", no_wrap=True)
    table.add_column("Method (Spec)", style="bold green", no_wrap=True)
    table.add_column("Target & Drafter Repos (Default Quant)")
    table.add_column("n_max", justify="right", no_wrap=True)
    table.add_column("Cached", no_wrap=True)

    for mkey, spec in MODELS.items():
        target_fn = spec.resolve_filename()
        target_cached = is_file_cached(spec.hf_repo, target_fn) is not None
        for idx, (mname, dspec) in enumerate(spec.drafters.items()):
            dfn = dspec.resolve_filename()
            dcached = is_file_cached(dspec.hf_repo, dfn) is not None
            repo_col = (
                f"[bold]T:[/bold] {spec.hf_repo}:{spec.default_quant}\n"
                f"[bold]D:[/bold] {dspec.hf_repo} ({dfn})"
                if idx == 0
                else f"[bold]D:[/bold] {dspec.hf_repo} ({dfn})"
            )
            cache_txt = (
                f"T:{'yes' if target_cached else 'no'} D:{'yes' if dcached else 'no'}"
            )
            table.add_row(
                mkey if idx == 0 else "",
                f"{mname} ({dspec.spec_type})",
                repo_col,
                str(dspec.default_n_max),
                cache_txt,
            )
    console.print(table)
    console.print(
        "[dim]Aliases: qwen/qwen3.8-27b -> qwen27b | inkling/inkling-2-mini -> inkling2 | "
        "gemma4/gemma-4-12b -> gemma4-12b | --mtp none disables speculation.[/dim]"
    )


@app.command()
def doctor() -> None:
    """Check Unsloth installation, llama-server binary, GPU, memory, and bench paths."""
    rt = find_unsloth_runtime()
    table = Table(title="unsloth-mtp Doctor", show_header=False)
    table.add_column("Check", style="cyan")
    table.add_column("Status")

    table.add_row("UNSLOTH_HOME", str(rt.unsloth_home))
    table.add_row("unsloth CLI", str(rt.unsloth_bin or "NOT FOUND"))
    table.add_row("Studio Python", str(rt.studio_python or "NOT FOUND"))
    table.add_row(
        "Unsloth llama-server",
        f"{rt.llama_server} ({rt.llama_version or 'unknown build'})"
        if rt.llama_server
        else "NOT FOUND",
    )
    table.add_row("GPU", get_gpu_summary())
    mem = get_memory_summary_gib()
    if mem:
        table.add_row("System Memory", f"{mem[0]} GiB available / {mem[1]} GiB total")
    table.add_row(
        "Port 8000",
        "free" if check_port_available("127.0.0.1", 8000) else "IN USE (pass --port 8001 or --auto-port)",
    )
    table.add_row(
        "qwen_grading_bench",
        str(DEFAULT_BENCH_DIR / "bench.py")
        if (DEFAULT_BENCH_DIR / "bench.py").is_file()
        else "NOT FOUND",
    )
    console.print(table)
    if not rt.llama_server:
        raise typer.Exit(code=1)


@app.command()
def download(
    model: Optional[str] = typer.Argument(
        None, help="Model key or alias (qwen27b, inkling2, gemma4-12b)."
    ),
    mtp: str = typer.Option(
        "all",
        "--mtp",
        "-m",
        help="Drafter(s) to download: dspark, dflash, mtp, all, or none.",
    ),
    quant: Optional[str] = typer.Option(None, "--quant", "-q", help="Target GGUF quant preset."),
    draft_quant: Optional[str] = typer.Option(None, "--draft-quant", help="Drafter GGUF quant."),
    vision: bool = typer.Option(True, "--vision/--no-vision", help="Also download mmproj GGUF."),
    all_models: bool = typer.Option(False, "--all-models", help="Download all 3 catalog models."),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HF_TOKEN"),
) -> None:
    """Pre-download Unsloth GGUF target, mmproj, and DSpark/DFlash/MTP drafters."""
    targets = list(MODELS.keys()) if all_models else ([model] if model else [])
    if not targets:
        err_console.print("[red]Specify a model (qwen27b, inkling2, gemma4-12b) or --all-models.[/red]")
        raise typer.Exit(code=2)

    for mname in targets:
        spec = resolve_model(mname)
        if mtp.strip().lower() == "all":
            methods = list(spec.drafters.keys())
        elif normalize_method(mtp) == "none":
            methods = []
        else:
            methods = [normalize_method(mtp)]

        console.print(f"[bold cyan]Downloading {spec.display_name}[/bold cyan] ({spec.hf_repo})...")
        if not methods:
            art = resolve_artifacts(
                spec, None, quant=quant, with_vision=vision, token=hf_token
            )
            console.print(f"  target: {art.target_path}")
            if art.mmproj_path:
                console.print(f"  mmproj: {art.mmproj_path}")
            continue

        for method in methods:
            drafter = resolve_drafter(spec, method)
            art = resolve_artifacts(
                spec,
                drafter,
                quant=quant,
                draft_quant=draft_quant,
                with_vision=vision,
                token=hf_token,
            )
            console.print(f"  target: {art.target_path}")
            if art.mmproj_path:
                console.print(f"  mmproj: {art.mmproj_path}")
            if art.draft_path:
                console.print(f"  [{method}] draft: {art.draft_path}")


@app.command("serve")
@app.command("run", hidden=False)
def serve(
    model: str = typer.Argument(..., help="Model: qwen27b, inkling2, or gemma4-12b."),
    mtp: str = typer.Option(
        "dspark",
        "--mtp",
        "-m",
        help=f"MTP implementation: {', '.join(VALID_MTP_METHODS)}.",
    ),
    quant: Optional[str] = typer.Option(
        None, "--quant", "-q", help="Target GGUF quant (default: UD-Q4_K_XL)."
    ),
    draft_quant: Optional[str] = typer.Option(
        None, "--draft-quant", help="Drafter GGUF quant (e.g. Q8_0, Q4_K_M, BF16)."
    ),
    draft_repo: Optional[str] = typer.Option(
        None, "--draft-repo", help="Override drafter HF repository."
    ),
    draft_file: Optional[str] = typer.Option(
        None, "--draft-file", help="Override drafter filename or local GGUF path."
    ),
    spec_type: Optional[str] = typer.Option(
        None, "--spec-type", help="Force llama-server --spec-type (e.g. draft-dspark, draft-dflash2)."
    ),
    draft_n_max: Optional[int] = typer.Option(
        None, "--draft-n-max", "-k", help="Max speculative draft tokens per step."
    ),
    draft_p_min: Optional[float] = typer.Option(
        None, "--draft-p-min", help="Confidence gating threshold (--spec-draft-p-min)."
    ),
    draft_sampling: Optional[str] = typer.Option(
        None, "--draft-sampling", help="Draft sampling mode: greedy or probabilistic."
    ),
    engine: str = typer.Option(
        "llama",
        "--engine",
        help="Runtime: 'llama' (Unsloth llama-server, keyless /v1) or 'studio' (`unsloth run`).",
    ),
    host: str = typer.Option("0.0.0.0", "--host", "-H", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    auto_port: bool = typer.Option(
        False, "--auto-port", help="Pick the next free port if --port is already in use."
    ),
    alias: Optional[str] = typer.Option(
        None, "--alias", "-a", help="Served OpenAI model name (default: model key)."
    ),
    ctx_size: Optional[int] = typer.Option(
        None, "--ctx-size", "-c", help="Total unified KV cache size across slots."
    ),
    parallel: int = typer.Option(
        8, "--parallel", "-np", help="Parallel decode slots (matches bench.py workers)."
    ),
    gpu_layers: str = typer.Option("all", "--gpu-layers", "-ngl", help="Layers to offload to GPU."),
    vision: bool = typer.Option(
        True, "--vision/--no-vision", help="Load mmproj for multimodal OCR."
    ),
    cache_type_k: Optional[str] = typer.Option(None, "--cache-type-k", "-ctk", help="KV K dtype."),
    cache_type_v: Optional[str] = typer.Option(None, "--cache-type-v", "-ctv", help="KV V dtype."),
    local_only: bool = typer.Option(False, "--local-only", help="Fail instead of downloading."),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HF_TOKEN"),
    llama_arg: Optional[List[str]] = typer.Option(
        None, "--llama-arg", help="Extra arg forwarded to llama-server (repeatable)."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Resolve artifacts and print the launch command without running."
    ),
) -> None:
    """Serve an Unsloth model with DSpark, DFlash, or MTP on an OpenAI /v1 endpoint."""
    try:
        if not dry_run and not check_port_available(host, port):
            if auto_port:
                port = _pick_free_port(port + 1, host)
                console.print(f"[yellow]Port busy; auto-selected free port {port}.[/yellow]")
            else:
                err_console.print(
                    f"[red]Port {port} is already in use.[/red] Pass --port 8001 or --auto-port."
                )
                raise typer.Exit(code=1)

        spec, drafter, _rt, artifacts, plan = _prepare_plan(
            model_name=model,
            mtp=mtp,
            quant=quant,
            draft_quant=draft_quant,
            draft_repo=draft_repo,
            draft_file=draft_file,
            spec_type=spec_type,
            draft_n_max=draft_n_max,
            draft_p_min=draft_p_min,
            draft_sampling=draft_sampling,
            engine=engine,
            host=host,
            port=port,
            alias=alias,
            ctx_size=ctx_size,
            parallel=parallel,
            gpu_layers=gpu_layers,
            vision=vision,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            local_only=local_only,
            hf_token=hf_token,
            llama_args=llama_arg,
            dry_run=dry_run,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    for warn in plan.warnings:
        err_console.print(f"[yellow]Warning:[/yellow] {warn}")

    summary = (
        f"[bold]{spec.display_name}[/bold] | method=[green]{normalize_method(mtp)}[/green] "
        f"| spec=[cyan]{plan.effective_spec_type or 'none'}[/cyan] "
        f"| alias=[magenta]{alias or spec.key}[/magenta]\n"
        f"Target: {artifacts.target_path}\n"
        f"Vision: {artifacts.mmproj_path or 'disabled'}\n"
        f"Draft:  {artifacts.draft_path or 'none'}"
    )
    console.print(Panel(summary, title=f"unsloth-mtp ({plan.engine})"))
    console.print(f"[dim]$ {_format_cmd(plan.cmd)}[/dim]\n")

    if dry_run:
        return

    proc = subprocess.Popen(plan.cmd, env=plan.env)

    def _forward_sig(signum, _frame):
        stop_process(proc)
        raise typer.Exit(code=128 + signum)

    signal.signal(signal.SIGINT, _forward_sig)
    signal.signal(signal.SIGTERM, _forward_sig)

    try:
        rc = proc.wait()
    finally:
        metrics = fetch_spec_metrics(f"http://127.0.0.1:{port}")
        _print_spec_metrics(metrics)
    raise typer.Exit(code=rc)


@app.command()
def bench(
    model: str = typer.Argument(..., help="Model: qwen27b, inkling2, or gemma4-12b."),
    mtp: str = typer.Option(
        "dspark",
        "--mtp",
        "-m",
        help=f"MTP implementation: {', '.join(VALID_MTP_METHODS)}.",
    ),
    tag: Optional[str] = typer.Option(
        None, "--tag", "-t", help="Results tag (default: <model>_<mtp>)."
    ),
    quant: Optional[str] = typer.Option(None, "--quant", "-q", help="Target GGUF quant preset."),
    draft_quant: Optional[str] = typer.Option(None, "--draft-quant", help="Drafter GGUF quant."),
    draft_repo: Optional[str] = typer.Option(None, "--draft-repo", help="Override drafter HF repo."),
    draft_file: Optional[str] = typer.Option(None, "--draft-file", help="Override drafter file/path."),
    spec_type: Optional[str] = typer.Option(None, "--spec-type", help="Force --spec-type."),
    draft_n_max: Optional[int] = typer.Option(None, "--draft-n-max", "-k", help="Max draft tokens."),
    draft_p_min: Optional[float] = typer.Option(None, "--draft-p-min", help="Draft confidence threshold."),
    draft_sampling: Optional[str] = typer.Option(None, "--draft-sampling", help="greedy or probabilistic."),
    port: int = typer.Option(8000, "--port", "-p", help="Port for managed server."),
    auto_port: bool = typer.Option(
        True, "--auto-port/--no-auto-port", help="Auto-pick next free port if --port is busy."
    ),
    base_url: Optional[str] = typer.Option(
        None,
        "--base-url",
        help="Use an already-running OpenAI /v1 server instead of starting one.",
    ),
    alias: Optional[str] = typer.Option(None, "--alias", "-a", help="Served model name."),
    ctx_size: Optional[int] = typer.Option(None, "--ctx-size", "-c", help="Unified KV size."),
    parallel: int = typer.Option(4, "--parallel", "-np", help="Parallel decode slots."),
    workers: int = typer.Option(4, "--workers", "-w", help="bench.py concurrent workers."),
    repeats: int = typer.Option(1, "--repeats", "-r", help="bench.py repeats per student."),
    students: Optional[str] = typer.Option(
        None, "--students", "-s", help="Comma-separated 0-based student indices (e.g. 0 or 0,1)."
    ),
    transcripts_from: Optional[Path] = typer.Option(
        None, "--transcripts-from", help="Skip OCR and grade transcripts from an existing results JSON."
    ),
    timeout: int = typer.Option(1800, "--timeout", help="bench.py per-request HTTP timeout (s)."),
    vision: bool = typer.Option(
        True, "--vision/--no-vision", help="Load mmproj (set --no-vision for text-only transcripts)."
    ),
    analyze: bool = typer.Option(True, "--analyze/--no-analyze", help="Run analyze.py afterward."),
    bench_dir: Path = typer.Option(
        DEFAULT_BENCH_DIR, "--bench-dir", help="Path to qwen_grading_bench directory."
    ),
    log_file: Optional[Path] = typer.Option(
        None, "--log-file", help="Server log path (default: <bench_dir>/unsloth_<tag>_server.log)."
    ),
    local_only: bool = typer.Option(False, "--local-only"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HF_TOKEN"),
    llama_arg: Optional[List[str]] = typer.Option(None, "--llama-arg"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print server & bench commands and exit."),
) -> None:
    """Start Unsloth server, run qwen_grading_bench/bench.py, print spec metrics, and analyze."""
    spec = resolve_model(model)
    norm_mtp = normalize_method(mtp)
    run_tag = tag or f"{spec.key}_{norm_mtp}"
    served_name = alias or spec.key

    if base_url:
        effective_base = base_url.rstrip("/")
        bench_cmd = build_bench_command(
            bench_dir=bench_dir,
            model_name=served_name,
            tag=run_tag,
            base_url=effective_base,
            repeats=repeats,
            workers=workers,
            timeout=timeout,
            students=students,
            transcripts_from=transcripts_from,
        )
        console.print(f"[dim]$ {_format_cmd(bench_cmd)}[/dim]")
        if dry_run:
            return
        res = subprocess.run(bench_cmd, cwd=str(bench_dir))
        _print_spec_metrics(fetch_spec_metrics(effective_base))
        if res.returncode == 0:
            _print_bench_summary(bench_dir, run_tag, analyze)
        raise typer.Exit(code=res.returncode)

    effective_vision = vision and (transcripts_from is None)

    if not dry_run and not check_port_available("127.0.0.1", port):
        if auto_port:
            port = _pick_free_port(port + 1, "127.0.0.1")
            console.print(f"[yellow]Port busy; using free port {port}.[/yellow]")
        else:
            err_console.print(f"[red]Port {port} is in use.[/red]")
            raise typer.Exit(code=1)

    try:
        _, _, _, artifacts, plan = _prepare_plan(
            model_name=model,
            mtp=mtp,
            quant=quant,
            draft_quant=draft_quant,
            draft_repo=draft_repo,
            draft_file=draft_file,
            spec_type=spec_type,
            draft_n_max=draft_n_max,
            draft_p_min=draft_p_min,
            draft_sampling=draft_sampling,
            engine="llama",
            host="127.0.0.1",
            port=port,
            alias=served_name,
            ctx_size=ctx_size,
            parallel=parallel,
            gpu_layers="all",
            vision=effective_vision,
            cache_type_k=None,
            cache_type_v=None,
            local_only=local_only,
            hf_token=hf_token,
            llama_args=llama_arg,
            dry_run=dry_run,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    for warn in plan.warnings:
        err_console.print(f"[yellow]Warning:[/yellow] {warn}")

    effective_base = f"http://127.0.0.1:{port}/v1"
    bench_cmd = build_bench_command(
        bench_dir=bench_dir,
        model_name=served_name,
        tag=run_tag,
        base_url=effective_base,
        repeats=repeats,
        workers=workers,
        timeout=timeout,
        students=students,
        transcripts_from=transcripts_from,
    )
    srv_log = log_file or (bench_dir / f"unsloth_{run_tag}_server.log")

    console.print(f"[bold cyan]Server:[/bold cyan] {_format_cmd(plan.cmd)}")
    console.print(f"[bold cyan]Bench: [/bold cyan] {_format_cmd(bench_cmd)}")
    console.print(f"[dim]Server log: {srv_log}[/dim]")
    if dry_run:
        return

    with srv_log.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(plan.cmd, env=plan.env, stdout=log_fh, stderr=subprocess.STDOUT)
        try:
            console.print(f"Waiting for server on {effective_base} ...")
            wait_for_ready(effective_base, proc, timeout_s=300.0)
            console.print("[green]Server ready.[/green] Running qwen_grading_bench...")
            res = subprocess.run(bench_cmd, cwd=str(bench_dir))
            metrics = fetch_spec_metrics(effective_base)
            _print_spec_metrics(metrics)
            if res.returncode == 0:
                _print_bench_summary(bench_dir, run_tag, analyze)
            raise typer.Exit(code=res.returncode)
        finally:
            stop_process(proc)


@app.command()
def chat(
    model: str = typer.Argument(..., help="Model: qwen27b, inkling2, or gemma4-12b."),
    prompt: str = typer.Option(..., "--prompt", "-P", help="Prompt text to send."),
    mtp: str = typer.Option("dspark", "--mtp", "-m", help="MTP implementation."),
    image: Optional[Path] = typer.Option(None, "--image", "-i", help="Optional image file."),
    base_url: Optional[str] = typer.Option(
        None, "--base-url", help="Send request to an already-running server /v1 URL."
    ),
    quant: Optional[str] = typer.Option(None, "--quant", "-q"),
    draft_quant: Optional[str] = typer.Option(None, "--draft-quant"),
    port: int = typer.Option(8010, "--port", "-p", help="Ephemeral server port if --base-url unset."),
    max_tokens: int = typer.Option(512, "--max-tokens"),
    temperature: float = typer.Option(0.6, "--temperature"),
    no_think: bool = typer.Option(False, "--no-think", help="Pass enable_thinking=false."),
    local_only: bool = typer.Option(False, "--local-only"),
) -> None:
    """Run a single prompt (and optional image) with Unsloth + speculative decoding."""
    spec = resolve_model(model)
    content: object
    if image is not None:
        b64 = base64.b64encode(image.read_bytes()).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]
    else:
        content = prompt

    payload = {
        "model": spec.key,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": content}],
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    def _send(url: str) -> None:
        req = urllib.request.Request(
            f"{url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.load(resp)
        dt = time.time() - t0
        msg = data["choices"][0]["message"]
        if msg.get("reasoning_content"):
            console.print(Panel(msg["reasoning_content"], title="Thinking", style="dim"))
        console.print(msg.get("content") or "")
        usage = data.get("usage", {})
        console.print(
            f"[dim]tokens: prompt={usage.get('prompt_tokens')} "
            f"completion={usage.get('completion_tokens')} wall={dt:.2f}s[/dim]"
        )

    if base_url:
        _send(base_url)
        _print_spec_metrics(fetch_spec_metrics(base_url))
        return

    if not check_port_available("127.0.0.1", port):
        port = _pick_free_port(port + 1, "127.0.0.1")

    _, _, _, _, plan = _prepare_plan(
        model_name=model,
        mtp=mtp,
        quant=quant,
        draft_quant=draft_quant,
        draft_repo=None,
        draft_file=None,
        spec_type=None,
        draft_n_max=None,
        draft_p_min=None,
        draft_sampling=None,
        engine="llama",
        host="127.0.0.1",
        port=port,
        alias=spec.key,
        ctx_size=16384,
        parallel=1,
        gpu_layers="all",
        vision=image is not None,
        cache_type_k=None,
        cache_type_v=None,
        local_only=local_only,
        hf_token=None,
        llama_args=None,
    )
    for warn in plan.warnings:
        err_console.print(f"[yellow]Warning:[/yellow] {warn}")
    proc = subprocess.Popen(plan.cmd, env=plan.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/v1"
    try:
        wait_for_ready(url, proc, timeout_s=300.0)
        _send(url)
        _print_spec_metrics(fetch_spec_metrics(url))
    finally:
        stop_process(proc)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
