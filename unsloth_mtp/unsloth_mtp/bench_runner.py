"""Integration helpers for running /home/sawyer/qwen_grading_bench."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_BENCH_DIR = Path("/home/sawyer/qwen_grading_bench")


def build_bench_command(
    *,
    bench_dir: Path,
    model_name: str,
    tag: str,
    base_url: str,
    repeats: int,
    workers: int,
    timeout: int,
    students: Optional[str],
    transcripts_from: Optional[Path],
    python_exe: Optional[str] = None,
) -> List[str]:
    """Construct the subprocess argv to invoke qwen_grading_bench/bench.py."""
    bench_py = bench_dir / "bench.py"
    if not bench_py.is_file():
        raise FileNotFoundError(f"bench.py not found at {bench_py}")
    py = python_exe or sys.executable
    cmd = [
        py,
        str(bench_py),
        "--model",
        model_name,
        "--tag",
        tag,
        "--base",
        base_url,
        "--repeats",
        str(repeats),
        "--workers",
        str(workers),
        "--timeout",
        str(timeout),
    ]
    if students is not None:
        cmd.extend(["--students", students])
    if transcripts_from is not None:
        cmd.extend(["--transcripts-from", str(transcripts_from)])
    return cmd


def summarize_results(results_path: Path, reference_path: Path) -> Dict[str, object]:
    """Compute grading summary metrics even for a single-student subset run."""
    data = json.loads(results_path.read_text(encoding="utf-8"))
    ref = json.loads(reference_path.read_text(encoding="utf-8"))["students"]
    students = data["students"]
    in_range = 0
    total_cells = 0
    failures = 0
    student_totals: Dict[str, List[float]] = {}
    ref_totals: Dict[str, float] = {}
    for name, sdata in students.items():
        runs = sdata.get("runs") or []
        student_totals[name] = []
        ref_totals[name] = round(sum(ref[name][f"q{i}"][0] for i in range(1, 8)), 2)
        for run in runs:
            tot = 0.0
            for i in range(1, 8):
                qid = f"q{i}"
                cell = run.get(qid, {})
                score = cell.get("score")
                _pt, lo, hi = ref[name][qid]
                if score is None:
                    failures += 1
                    sc = 0.0
                else:
                    sc = float(score)
                if lo - 0.5 <= sc <= hi + 0.5:
                    in_range += 1
                total_cells += 1
                tot += sc
            student_totals[name].append(round(tot, 2))
    return {
        "tag": data.get("tag"),
        "model": data.get("model"),
        "students_evaluated": len(students),
        "total_students_in_ref": len(ref),
        "ocr_secs": data.get("ocr_secs"),
        "grade_secs": data.get("grade_secs"),
        "in_range_pct": round(100.0 * in_range / total_cells, 1) if total_cells else 0.0,
        "parse_failures": failures,
        "student_totals": student_totals,
        "ref_totals": ref_totals,
    }


def run_analyze(
    *,
    bench_dir: Path,
    tags: List[str],
    exclude: Optional[str] = None,
    python_exe: Optional[str] = None,
) -> int:
    """Run qwen_grading_bench/analyze.py on one or more full result tags."""
    analyze_py = bench_dir / "analyze.py"
    if not analyze_py.is_file():
        raise FileNotFoundError(f"analyze.py not found at {analyze_py}")
    py = python_exe or sys.executable
    cmd = [py, str(analyze_py), *tags]
    if exclude:
        cmd.extend(["--exclude", exclude])
    proc = subprocess.run(cmd, cwd=str(bench_dir))
    return proc.returncode
