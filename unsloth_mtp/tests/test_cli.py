"""Unit tests for unsloth_mtp catalog, GGUF inspection, launch planning, and CLI."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
from typer.testing import CliRunner

from unsloth_mtp.bench_runner import build_bench_command, summarize_results
from unsloth_mtp.catalog import resolve_drafter, resolve_model
from unsloth_mtp.cli import app
from unsloth_mtp.downloader import ResolvedArtifacts
from unsloth_mtp.gguf_probe import inspect_gguf
from unsloth_mtp.runtime import UnslothRuntime
from unsloth_mtp.server import build_launch_plan

runner = CliRunner()


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "dflash",
    tensors: tuple[str, ...] = (),
    mrope: bool = False,
) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str(arch)),
        ("dflash.block_size", 5, struct.pack("<I", 8)),
    ]
    if mrope:
        kvs.append(
            (
                f"{arch}.rope.dimension_sections",
                9,
                struct.pack("<IQ4I", 5, 4, 11, 11, 10, 0),
            )
        )

    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs))
    for k, vt, val_bytes in kvs:
        buf += pack_str(k)
        buf += struct.pack("<I", vt)
        buf += val_bytes
    for tname in tensors:
        buf += pack_str(tname)
        buf += struct.pack("<IQIQ", 1, 4, 0, 0)  # ndim=1, dim0=4, type=0 (u32), off=0 (u64)
    path.write_bytes(bytes(buf))


def test_catalog_resolution_and_aliases():
    assert resolve_model("qwen-27b").key == "qwen27b"
    assert resolve_model("Inkling-2-Mini").key == "inkling2"
    assert resolve_model("Gemma 4 12B".replace(" ", "-")).key == "gemma4-12b"

    assert resolve_drafter(resolve_model("qwen27b"), "dspark").spec_type == "draft-dspark"
    assert resolve_drafter(resolve_model("qwen27b"), "dflash").spec_type == "draft-dflash2"
    assert resolve_drafter(resolve_model("inkling2"), "dspark").spec_type == "draft-dspark"
    assert resolve_drafter(resolve_model("inkling2"), "dflash").spec_type == "draft-dflash2"
    assert resolve_drafter(resolve_model("gemma4-12b"), "dflash").spec_type == "draft-dflash"
    assert resolve_drafter(resolve_model("gemma4-12b"), "mtp").spec_type == "draft-mtp"
    assert resolve_drafter(resolve_model("qwen27b"), "none") is None

    with pytest.raises(ValueError):
        resolve_drafter(resolve_model("inkling2"), "mtp")


def test_gguf_probe_and_launch_plan_negotiation(tmp_path: Path):
    target = tmp_path / "target.gguf"
    mmproj = tmp_path / "mmproj.gguf"
    dspark_real = tmp_path / "qwen_dspark.gguf"
    dspark_nomarkov = tmp_path / "gemma_nomarkov.gguf"
    dflash2 = tmp_path / "inkling_dflash2.gguf"

    _write_synthetic_gguf(target, arch="qwen35", tensors=("output.weight",), mrope=True)
    mmproj.write_bytes(b"mm")
    _write_synthetic_gguf(
        dspark_real,
        arch="dflash",
        tensors=("markov_w1.weight", "markov_w2.weight", "conf_proj.weight"),
    )
    _write_synthetic_gguf(dspark_nomarkov, arch="dflash", tensors=("fc.weight",))
    _write_synthetic_gguf(
        dflash2,
        arch="dflash",
        tensors=("selector_hidden.weight", "token_embd_norm.weight"),
    )

    assert inspect_gguf(dspark_real).effective_spec_type("draft-dspark") == "draft-dspark"
    assert inspect_gguf(dspark_nomarkov).effective_spec_type("draft-dspark") == "draft-dflash"
    assert inspect_gguf(dflash2).effective_spec_type("draft-dflash2") == "draft-dflash2"

    rt = UnslothRuntime(
        unsloth_home=tmp_path,
        unsloth_bin=tmp_path / "unsloth",
        studio_python=tmp_path / "python",
        llama_server=tmp_path / "llama-server",
        llama_version="b13042",
    )

    # Gemma4 DSpark fallback when markov_w1 is absent
    model_g = resolve_model("gemma4-12b")
    plan_g = build_launch_plan(
        rt,
        model_g,
        resolve_drafter(model_g, "dspark"),
        ResolvedArtifacts(target, mmproj, dspark_nomarkov, "t.gguf", "d.gguf"),
        port=8001,
    )
    assert plan_g.effective_spec_type == "draft-dflash"
    assert "--image-max-tokens" in plan_g.cmd
    assert any("markov=" in w for w in plan_g.warnings)

    # Qwen27B + DFlash2 + vision should emit M-RoPE vision warning
    model_q = resolve_model("qwen27b")
    plan_q = build_launch_plan(
        rt,
        model_q,
        resolve_drafter(model_q, "dflash"),
        ResolvedArtifacts(target, mmproj, dflash2, "t.gguf", "d.gguf"),
        with_vision=True,
    )
    assert plan_q.effective_spec_type == "draft-dflash2"
    assert any("M-RoPE" in w for w in plan_q.warnings)


def test_bench_command_builder(tmp_path: Path):
    (tmp_path / "bench.py").write_text("# stub\n")
    cmd = build_bench_command(
        bench_dir=tmp_path,
        model_name="gemma4-12b",
        tag="g4_dflash",
        base_url="http://127.0.0.1:8001/v1",
        repeats=2,
        workers=4,
        timeout=900,
        students="0,1",
        transcripts_from=None,
        python_exe="/usr/bin/python3",
    )
    assert cmd[:3] == ["/usr/bin/python3", str(tmp_path / "bench.py"), "--model"]
    assert "--students" in cmd and "0,1" in cmd


def test_cli_list_and_doctor():
    res_list = runner.invoke(app, ["list"])
    assert res_list.exit_code == 0
    assert "qwen27b" in res_list.stdout
    assert "inkling2" in res_list.stdout
    assert "gemma4-12b" in res_list.stdout

    res_help = runner.invoke(app, ["serve", "--help"])
    assert res_help.exit_code == 0
    assert "--mtp" in res_help.stdout


def test_summarize_results_subset(tmp_path: Path):
    import json

    ref_path = tmp_path / "reference.json"
    ref_path.write_text(
        json.dumps(
            {
                "students": {
                    "Alice": {f"q{i}": [2, 2, 2] for i in range(1, 8)},
                    "Bob": {f"q{i}": [2, 2, 2] for i in range(1, 8)},
                }
            }
        )
    )
    res_path = tmp_path / "results_test.json"
    res_path.write_text(
        json.dumps(
            {
                "tag": "test",
                "model": "gemma4-12b",
                "ocr_secs": 10.0,
                "grade_secs": 20.0,
                "students": {
                    "Alice": {
                        "runs": [{f"q{i}": {"score": 2} for i in range(1, 8)}]
                    }
                },
            }
        )
    )
    summary = summarize_results(res_path, ref_path)
    assert summary["students_evaluated"] == 1
    assert summary["total_students_in_ref"] == 2
    assert summary["in_range_pct"] == 100.0
    assert summary["student_totals"]["Alice"] == [14.0]
    assert summary["ref_totals"]["Alice"] == 14


def test_dry_run_all_cached_or_studio(tmp_path: Path):
    target = tmp_path / "target.gguf"
    draft = tmp_path / "draft.gguf"
    target.write_bytes(b"GGUF")
    draft.write_bytes(b"GGUF")
    rt = UnslothRuntime(
        unsloth_home=tmp_path,
        unsloth_bin=tmp_path / "unsloth",
        studio_python=tmp_path / "python",
        llama_server=tmp_path / "llama-server",
        llama_version="b13042",
    )
    model_i = resolve_model("inkling2")
    plan_s = build_launch_plan(
        rt,
        model_i,
        resolve_drafter(model_i, "dspark"),
        ResolvedArtifacts(target, None, draft, "t.gguf", "d.gguf"),
        engine="studio",
        port=8888,
        with_vision=False,
    )
    assert plan_s.cmd[1:3] == ["run", "--model"]
    assert "--api-only" in plan_s.cmd
    assert "--model-draft" in plan_s.cmd


@pytest.mark.parametrize(
    ("model", "mtp", "expected_spec"),
    [
        ("qwen27b", "dspark", "draft-dspark"),
        ("qwen27b", "dflash", "draft-dflash2"),
        ("inkling2", "dspark", "draft-dspark"),
        ("inkling2", "dflash", "draft-dflash2"),
        ("gemma4-12b", "dspark", "draft-dspark"),
        ("gemma4-12b", "dflash", "draft-dflash"),
    ],
)
def test_cli_serve_and_bench_dry_run_uncached(
    monkeypatch, model: str, mtp: str, expected_spec: str
):
    monkeypatch.setattr("unsloth_mtp.downloader.is_file_cached", lambda _repo, _fn: None)

    res_serve = runner.invoke(app, ["serve", model, "--mtp", mtp, "--dry-run"])
    assert res_serve.exit_code == 0, res_serve.output
    assert "<hf-cache>" in res_serve.stdout
    assert expected_spec in res_serve.stdout

    res_bench = runner.invoke(
        app, ["bench", model, "--mtp", mtp, "--students", "0", "--dry-run"]
    )
    assert res_bench.exit_code == 0, res_bench.output
    assert "<hf-cache>" in res_bench.stdout
    assert "bench.py" in res_bench.stdout
