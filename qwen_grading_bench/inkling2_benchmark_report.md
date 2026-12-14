# Inkling 2 Mini vs. Qwen 3.8 27B on `qwen_grading_bench`

## 1. Experimental Setup

- **Hardware & Environment**: NVIDIA GB10 (`121.7 GiB` unified memory, driver `580.178.04`). The existing `bench-q27` vLLM container (`Qwen3.8-27B-FP8`, `93,016 MiB`) remained running on port `8000`, leaving `~25.8 GiB` available for Inkling 2 Mini on port `8001`.
- **Benchmark**: [bench.py](file:///home/sawyer/qwen_grading_bench/bench.py) across all `10` students (`20` quiz page images in Stage 1 OCR, `7` questions × `2` repeats = `140` grading calls in Stage 2), evaluated against [reference.json](file:///home/sawyer/qwen_grading_bench/reference.json) via [analyze.py](file:///home/sawyer/qwen_grading_bench/analyze.py).
- **Baseline (`q27`)**: `Qwen3.8-27B-FP8` (`qwen27b`) served on vLLM with native MTP-3 (`results_q27.json`).
- **Inkling 2 Mini (`ink2_dflash` Q4 & `ink2_q8_dflash` Q8)**:
  - **Runtime & CLI**: `unsloth-mtp` ([unsloth_mtp](file:///home/sawyer/unsloth_mtp)) launching Unsloth's `llama-server` (`b13042-mix-589382b`).
  - **Checkpoints**: `unsloth/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-UD-Q4_K_XL.gguf` and `Inkling-2-Mini-UD-Q8_K_XL.gguf`, with `mmproj-F16.gguf`) paired with DFlash2 drafter `maternion/Inkling-2-Mini-DFlash2-GGUF` (`Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf`, `--spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0.00 --spec-draft-sampling greedy`). DFlash2 was chosen over DSpark (`draft-dspark`, `n_max=3`, `probabilistic`) after 1-student smoke tests showed higher acceptance length (`3.946` vs. `2.858`), faster grading (`120.6s` vs. `149.3s`), and cleaner OCR (`85.7%` vs. `57.1%` in-range).
  - **Stability & Compatibility Adjustments**:
    - `--cache-ram 0`: Disabled `llama-server`'s default `8192 MiB` host-RAM prompt cache to prevent swap thrashing alongside `bench-q27`.
    - `--parallel 1 --workers 1` (`--ctx-size 32768` for Q4, `--ctx-size 24576` for Q8 to fit `22.9 GB` weights in remaining memory): Avoided a `llama.cpp` `common_memory::seq_rm` abort (`failed to remove sequence 3 with p0=2764, p1=-1`) encountered at `--parallel 4` when multi-ubatch vision prompts collided with speculative rollback on Inkling 2 Mini's `shortconv` recurrent state.
    - **Stage 1 OCR `max_tokens` (`3000` → `12000`)**: [bench.py](file:///home/sawyer/qwen_grading_bench/bench.py) passes `enable_thinking: False` with `max_tokens: 3000` for OCR, which Qwen honors (`46.3s` total). Inkling 2 Mini's chat template uses `reasoning_effort` (defaulting to `0.9`) and ignores `enable_thinking`; lowering `reasoning_effort` degraded handwritten OCR accuracy, while `3000` tokens truncated pages mid-thinking (`content=''`). A local pass-through proxy ([ocr_maxtokens_proxy.py](file:///home/sawyer/.gemini/antigravity-cli/brain/b961acd7-63fc-4e87-9133-4a2630b3890d/scratch/ocr_maxtokens_proxy.py)) raised Stage 1 OCR `max_tokens` to `12000` while leaving `bench.py` and Stage 2 grading unmodified.

---

## 2. Results Summary

| Metric | `q27` (`qwen27b`) | `ink2_dflash` (`UD-Q4_K_XL`) | `ink2_q8_dflash` (`UD-Q8_K_XL`) |
|---|---:|---:|---:|
| `name_exact` / `id_exact` | `9/10` / `10/10` | `9/10` / `10/10` | `9/10` / `10/10` |
| `in_range_pct` | **83.6%** | 75.7% (76.2% excl. Pat) | 73.6% (75.4% excl. Morgan) |
| `q_mae_vs_point` | **1.058** | 1.414 (1.268 excl. Pat) | 1.522 (1.210 excl. Morgan) |
| `mean_dist_outside_range` | **0.571** | 0.881 | 0.964 |
| `errors_caught` | **28/28** | 26/28 | **28/28** |
| `false_deductions` | **6/64** | 11/64 | 13/64 |
| `total_mae` | **6.10** | 9.14 (8.04 excl. Pat) | 10.10 (7.86 excl. Morgan) |
| `total_bias` | **-5.84** | -8.93 | -10.05 |
| `spearman` | **0.924** | 0.723 | 0.512 |
| `run_to_run_sd` | 0.38 | **0.32** | 0.73 |
| `jinyue_vs_sam_gap` | **0.40** | 10.08 | 2.60 |
| `parse_failures` | 0 | 0 | 0 |
| `ocr_secs` / `grade_secs` | **46.3s / 1263.8s** | 971.7s / 5607.2s | 1157.0s / 6478.6s |
| `mean_completion_tokens` | 1713 | 2208 | 2203 |

**Per-question in-range % (`q27` vs. `ink2_dflash` vs. `ink2_q8_dflash`)**: `q1` (`100` vs. `80` vs. `80`), `q2` (`95` vs. `100` vs. `95`), `q3` (`100` vs. `75` vs. `65`), `q4` (`100` vs. `100` vs. `100`), `q5` (`60` vs. `55` vs. `55`), `q6` (`100` vs. `80` vs. `90`), `q7` (`30` vs. `40` vs. `30`).

**Speculative decoding (single-slot `/metrics`)**:
- `ink2_dflash` (`UD-Q4_K_XL`): `370,272` predicted tokens at **`57.41 tok/s`**, `277,969 / 645,069` draft tokens accepted (**`0.431` acceptance rate**, **`4.016` mean acceptance length**).
- `ink2_q8_dflash` (`UD-Q8_K_XL`): `373,930` predicted tokens at **`49.97 tok/s`**, `280,763 / 651,118` draft tokens accepted (**`0.431` acceptance rate**, **`4.018` mean acceptance length**).

---

## 3. Key Findings

1. **OCR thinking loops & edge-case truncation**: Even at `max_tokens=12000`, one page in each run hit the `12,000`-token thinking cap (`content=''`), dropping that student's Q5–Q7 to `0.0`:
   - On Q4 (`ink2_dflash`): `Pat Synthdata` Page 2 ([ECS20_Quiz_1_Submissions1-2.png](file:///home/sawyer/qwen_grading_bench/pages/ECS20_Quiz_1_Submissions1-2.png)) looped (`[18.6, 18.6]` vs. `ref 37.67`).
   - On Q8 (`ink2_q8_dflash`): `Pat Synthdata` completed cleanly (`[33.37, 32.97]`), while `Morgan Sandboxuser` Page 2 looped (`159.5s`, `12,000` tokens -> `[18.7, 18.71]` vs. `ref 49.00`), which lowered Q8's overall `spearman` (`0.512`).
2. **Q8 vs. Q4 quality on non-truncated students**: Excluding the single truncated student in each run, Q8 (`75.4%` in-range, `q_mae=1.210`, `total_mae=7.86`) slightly improved MAE over Q4 (`76.2%`, `q_mae=1.268`, `total_mae=8.04`), caught **`28/28`** errors (vs. `26/28` on Q4, eliminating the `ℤ` hallucination on `Sam Mockstudent` Q6), and reduced `jinyue_vs_sam_gap` (`2.60` vs. `10.08`), at ~13% lower decode throughput (`49.97` vs. `57.41 tok/s`).
3. **OCR & grading divergences vs. `q27`**: On both Q4 and Q8, Inkling omitted the printed `Σ_{i=1}^{4}` prefix in Q1 (`Jinyue Song`, `Sam Mockstudent` -> `0.0`) and applied stricter deductions (`total_bias` `-8.93` / `-10.05` vs. `-5.84`) with longer reasoning (`~2205` vs. `1713` completion tokens) and zero JSON parse failures.

### Artifacts
- [results_ink2_dflash.json](file:///home/sawyer/qwen_grading_bench/results_ink2_dflash.json) & [results_ink2_q8_dflash.json](file:///home/sawyer/qwen_grading_bench/results_ink2_q8_dflash.json)
- [summary_7q.json](file:///home/sawyer/qwen_grading_bench/summary_7q.json)
- [run_ink2_dflash.log](file:///home/sawyer/qwen_grading_bench/run_ink2_dflash.log) & [run_ink2_q8_dflash.log](file:///home/sawyer/qwen_grading_bench/run_ink2_q8_dflash.log)
- [unsloth_ink2_dflash_server.log](file:///home/sawyer/qwen_grading_bench/unsloth_ink2_dflash_server.log) & [unsloth_ink2_q8_dflash_server.log](file:///home/sawyer/qwen_grading_bench/unsloth_ink2_q8_dflash_server.log)
