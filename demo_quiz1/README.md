# `demo_quiz1`

Handwritten discrete-math quiz dataset (**ECS20 Quiz 1**) and instructor grading rubrics used by [`qwen_grading_bench`](../qwen_grading_bench/) and [`unsloth-mtp`](../unsloth_mtp/).

## Purpose

Provides a realistic, multi-page handwritten student submission corpus together with the official solution and structured per-question JSON rubrics for benchmarking VLM OCR and LLM rubric grading pipelines.

## Contents

- **Student submissions (PDFs)**: `ECS20_Quiz_1_Alex.pdf`, `ECS20_Quiz_1_Jinyue.pdf`, `ECS20_Quiz_1_Sam.pdf`, `ECS20_Quiz_1_Submissions1.pdf`, `ECS20_Quiz_1_Submissions2.pdf`, `ECS20_Quiz_1_Submissions3_1st_half.pdf`, `ECS20_Quiz_1_Submissions3_2nd_half.pdf`, `clean demo quiz 1.pdf`, `clean demo quiz 1 w error.pdf`, `demo_quiz1_2nd_Page.pdf`, and `ECS20_Quiz_1_empty.pdf`.
- **Official solution**: `ECS20 Quiz 1 Solution.pdf`.
- **Structured grading rubrics**: `ECS20_Quiz_1_Solution_pdf_*_rubric_*.json` (with `ECS20_Quiz_1_Solution_pdf_20260410_132250_rubric_855a2f4f.json` used as the active rubric in `qwen_grading_bench/bench.py`).
- **Roster & notes**: `gradeai-demo-roster-ecs20-quiz1.csv` and `dev_report_*.md`.

## How to Use

`demo_quiz1` is consumed automatically by [`qwen_grading_bench/bench.py`](../qwen_grading_bench/bench.py):

1. `bench.py` renders the `ECS20_Quiz_1_*.pdf` files (excluding `empty`) to 144 DPI PNGs using `pdftoppm` for Stage 1 VLM OCR.
2. Stage 2 grading loads the 7 questions, reference answers, and deductive/banded/micro-deduction rules from `ECS20_Quiz_1_Solution_pdf_20260410_132250_rubric_855a2f4f.json`.

See [`qwen_grading_bench/README.md`](../qwen_grading_bench/README.md) or [`unsloth_mtp/README.md`](../unsloth_mtp/README.md) for commands to run the benchmark.
