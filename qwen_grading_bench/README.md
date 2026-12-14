# `qwen_grading_bench`

Two-stage grading benchmark mirroring the GradeAI pipeline—**Stage 1 VLM OCR** of handwritten discrete-math quiz pages followed by **Stage 2 per-question rubric grading**—used to evaluate accuracy, consistency, throughput, and speculative decoding performance against [`demo_quiz1`](../demo_quiz1/).

## Purpose

- Measure end-to-end grading quality (`in_range_pct`, per-question MAE, error detection rate, false deductions, Spearman rank correlation, and run-to-run variance) against ground-truth scores in [`reference.json`](reference.json).
- Measure serving throughput and speculative decoding efficiency (acceptance rate and mean acceptance length) on a realistic mixed vision + structured JSON grading workload.
- Store baseline and experimental result files (`results_*.json`) and reports (such as [`inkling2_benchmark_report.md`](inkling2_benchmark_report.md)).

## Prerequisites

- An OpenAI-compatible `/v1/chat/completions` server (e.g. launched via [`unsloth-mtp`](../unsloth_mtp/), `llama-server`, or vLLM).
- `pdftoppm` (from `poppler-utils`) to render PDF pages from [`demo_quiz1`](../demo_quiz1/) into PNGs on first run.
- Note: `bench.py` defaults `QUIZ` to `/home/sawyer/demo_quiz1`. Adjust `QUIZ` in [`bench.py`](bench.py) if running from a different directory layout.

## How to Use

### Run the full benchmark (`bench.py`)

```bash
# Run Stage 1 OCR + Stage 2 grading (all 10 students, 3 repeats)
python3 bench.py --model qwen27b --tag q27 --base http://localhost:8000/v1

# Quick smoke test on student 0 with 1 repeat
python3 bench.py --model gemma4-12b --tag gemma4_test --base http://localhost:8001/v1 --students 0 --repeats 1 --workers 1

# Skip OCR and re-grade existing transcripts (OCR-swap / text-only comparison)
python3 bench.py --model qwen27b --tag q27_dspark --base http://localhost:8001/v1 --transcripts-from results_q27.json
```

Outputs `results_<tag>.json` in this directory. You can also run this entire flow via `unsloth-mtp bench` (see [`unsloth_mtp/README.md`](../unsloth_mtp/README.md)).

### Analyze and compare runs (`analyze.py`)

```bash
# Compare one or more results_<tag>.json runs against reference.json
python3 analyze.py q27 ink2_dflash ink2_q8_dflash
```

### Other scripts in this directory

- `tput.py <label>`: throughput probe sending 64 fixed grading prompts (32 in parallel) and reporting wall time, completion tokens, and aggregate `tok/s`.
- `screen.py`: screening benchmark for MTP/speculative decoding experiments using 32 fixed grading requests per round.
- `spec_metrics.py <log> [start_line] [k]`: parses vLLM periodic `SpecDecoding` counters from a server log.
- `copy_rate.py <tag> [min_n]`: offline n-gram copy-rate analysis on saved transcripts/answers.
- `serve_*.sh` / `run_*.sh`: helper scripts for launching specific server and experiment configurations.
