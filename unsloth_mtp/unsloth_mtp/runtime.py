"""Discover the local Unsloth installation, llama-server binary, and host resources."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class UnslothRuntime:
    """Resolved paths to the Unsloth Studio environment and llama-server binary."""

    unsloth_home: Path
    unsloth_bin: Optional[Path]
    studio_python: Optional[Path]
    llama_server: Optional[Path]
    llama_version: Optional[str]


def _default_unsloth_home() -> Path:
    env_home = (os.environ.get("UNSLOTH_HOME") or "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".unsloth"


def find_unsloth_runtime() -> UnslothRuntime:
    """Locate Unsloth CLI, Unsloth Studio Python, and Unsloth's llama-server."""
    home = _default_unsloth_home()
    studio_dir = Path(os.environ.get("UNSLOTH_STUDIO_HOME") or (home / "studio")).expanduser()

    studio_py = studio_dir / "unsloth_studio" / "bin" / "python"
    if not studio_py.is_file():
        studio_py = None

    unsloth_candidates = [
        studio_dir / "unsloth_studio" / "bin" / "unsloth",
        Path.home() / ".local" / "bin" / "unsloth",
    ]
    which_unsloth = shutil.which("unsloth")
    if which_unsloth:
        unsloth_candidates.insert(0, Path(which_unsloth))
    unsloth_bin = next((p for p in unsloth_candidates if p.is_file()), None)

    llama_candidates = [
        home / "llama.cpp" / "llama-server",
        home / "llama.cpp" / "build" / "bin" / "llama-server",
    ]
    which_llama = shutil.which("llama-server")
    if which_llama:
        llama_candidates.append(Path(which_llama))
    llama_server = next((p for p in llama_candidates if p.is_file()), None)

    llama_version: Optional[str] = None
    info_file = home / "llama.cpp" / "UNSLOTH_PREBUILT_INFO.json"
    if info_file.is_file():
        try:
            import json

            data = json.loads(info_file.read_text(encoding="utf-8"))
            llama_version = data.get("release_tag") or data.get("tag")
        except Exception:
            pass

    return UnslothRuntime(
        unsloth_home=home,
        unsloth_bin=unsloth_bin,
        studio_python=studio_py,
        llama_server=llama_server,
        llama_version=llama_version,
    )


def check_port_available(host: str, port: int) -> bool:
    """Return True if TCP (host, port) can be bound right now."""
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((bind_host, port)) != 0


def get_memory_summary_gib() -> Optional[tuple[float, float]]:
    """Return (available_gib, total_gib) from /proc/meminfo if available."""
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, rest = line.split(":", 1)
            info[key] = int(rest.strip().split()[0])
        total_gib = info["MemTotal"] / (1024 * 1024)
        avail_gib = info["MemAvailable"] / (1024 * 1024)
        return round(avail_gib, 1), round(total_gib, 1)
    except Exception:
        return None


def get_gpu_summary() -> str:
    """Query nvidia-smi for device name and active compute processes."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "nvidia-smi not found"
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        procs = subprocess.check_output(
            [smi, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if procs:
            return f"{out} (active GPU processes: {procs.replace(chr(10), '; ')})"
        return out
    except Exception as exc:
        return f"nvidia-smi error: {exc}"
