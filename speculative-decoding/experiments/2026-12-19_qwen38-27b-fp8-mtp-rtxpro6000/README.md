# Qwen3.8-27B-FP8 Native MTP Draft-Length & Concurrency Sweep on RTX PRO 6000

> **Date:** 2026-12-19
> **Status:** Complete
> **Data provenance:** All figures in this directory are **measured here**.

## Question

How does native Multi-Token Prediction (`mtp`) speculative decoding (`num_speculative_tokens` in `{0, 2, 3, 5}`) scale across concurrency (`C = 1, 8, 16`) for `Qwen/Qwen3.8-27B-FP8` on a 96 GB Blackwell workstation GPU under production-style **structured JSON grading** and **handwritten math OCR** workloads, and where is the optimal draft length for multi-user concurrent serving?

## Conditions (Reporting Rules)

- **Tasks:**
  1. **Smoke & single-stream baseline (B0):** Short text response, JSON-schema grading check, single-page handwritten math vision transcription, and 600-token decode speed test.
  2. **Handwritten math OCR (B1):** 20 scanned handwritten discrete-math exam pages (10 multi-page submissions, not redistributed here) transcribed verbatim to Markdown + LaTeX (`MTP n=2`).
  3. **Concurrent structured JSON grading:** 30 real student-by-question prompts (10 submissions x 3 discrete-math proof/logic questions) evaluated with strict `guided_json` per-rule deductive verdict schemas (including per-field `maxLength` guards) at concurrency `C = 1` (6 requests), `C = 8` (30 requests), and `C = 16` (30 requests), plus 1.3K-token and 5.1K-token prefill checks.
- **Decoding:** Greedy (`temperature = 0.0`), reasoning/thinking disabled via API `chat_template_kwargs: {"enable_thinking": false}`. Benchmark harness used `max_tokens = 600` for the concurrent grading sweep (see note under Quality).
- **Load & Speculative Config:** Concurrency `C in {1, 8, 16}`; vLLM native `mtp` method with `num_speculative_tokens in {0, 2, 3, 5}`.
- **Software:**
  - Inference engine: Docker image `vllm/vllm-openai:latest` (vLLM `0.35.0`, PyTorch `2.14.0+cu132`, digest `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`)
  - Model: [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`
  - OS / Driver: Ubuntu 26.04.1 LTS (kernel `7.0.0-48-generic`), NVIDIA Driver `620.73.04` (`nvidia-driver-620-open`, Persistence Mode ON), CUDA `13.5`
- **Hardware:**
  - Workstation: HP OMEN 45L (Intel Core Ultra 9 285K, 64 GB DDR5, 2 TB NVMe)
  - GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`97,887 MiB` GDDR7 ECC, `300 W` power cap, SM 12.0, PCIe 5.0 x16)
- **Serving Configuration:** `--max-model-len 64000 --max-num-seqs 64 --kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.85 --enable-prefix-caching` (see [`config.yaml`](config.yaml) and [`run.sh`](run.sh)).

## Results (All Measured Here)

### 1. Smoke & Single-Stream Decode (B0)

| MTP `n` | Cold Start (s) | Text (s) | JSON Schema (s) | Vision 1-Page (s) | Decode Speed (`tok/s`, 600-tok cap) | Speedup vs `n=0` | Smoke Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `0` | 87 | 1.0 | 3.7 | 6.8 | 50.0 | 1.00x | PASS |
| `2` | 108 | 0.5 | 2.2 | 3.1 | 107.2 | 2.14x | PASS |
| `3` | 114 | 0.5 | 2.1 | 2.6 | 119.8 | 2.40x | PASS |
| `5` | 122 | 0.5 | 2.2 | 2.3 | 124.6 | 2.49x | PASS |

### 2. Handwritten Math OCR Batch (B1, `MTP n=2`, 20 Pages Serial)

| Metric | Value (measured here) |
|---|---|
| First-try pass rate | `20 / 20` (0 failed, 0 retry) |
| Degeneration check (`degeneration()`) | `0 / 20` degenerate |
| Total wall time (20 pages) | `62.7 s` (`3.13 s / page`, range `2.1-3.4 s`) |
| Output volume & decode speed | `6,315` tokens, `100.7 tok/s` |
| Mean acceptance length (`tau`) | `2.95 - 2.97` / `3.00` |
| Per-position draft acceptance | Pos 1: `99.1% - 100.0%`, Pos 2: `96.0% - 97.7%` (mean `98.4%`) |

### 3. Concurrent Structured JSON Grading (`C = 1, 8, 16`) & Prefill

| MTP `n` | C=1 Per-Req (`tok/s`) | C=8 Wall (`s`) / Agg (`tok/s`) / Per-Req | C=16 Wall (`s`) / Agg (`tok/s`) / Per-Req | 1.3K Prefill (`tok/s` / TTFT) | 5.1K Prefill (`tok/s` / TTFT) | Post-Load Health |
|---|---:|---|---|---|---|---|
| `0` | 49.2 | `39.22 s` / **311.2** / `43.8` | `25.72 s` / **479.3** / `40.7` | `6,429.7` (`204 ms`) | `7,558.9` (`680 ms`) | OK |
| `2` | 106.2 (2.16x) | `20.92 s` / **571.2** / `82.6` | `14.70 s` / **785.7** / `67.6` | `6,262.8` (`210 ms`) | `7,437.9` (`691 ms`) | OK |
| `3` | 125.8 (2.56x) | **`19.25 s` / 646.3 / `93.0`** | **`13.95 s` / 865.5 / `74.9`** | `6,186.9` (`212 ms`) | `7,387.5` (`695 ms`) | OK |
| `5` | **137.8 (2.80x)** | `19.50 s` / 632.8 / `92.4` | `13.90 s` / 857.3 / `73.6` | `6,066.9` (`216 ms`) | `7,311.3` (`703 ms`) | OK |

### 4. MTP Acceptance Rates During Concurrent Structured JSON Grading

| MTP `n` | Mean Acceptance Length `tau` (max `n+1`) | Per-Position Acceptance (Pos 1 -> Pos `n`) | Mean Draft Acceptance |
|---|---|---|---|
| `2` | `2.54 - 2.74` / `3.0` | `82.6-89.0%` -> `75.1-84.8%` | `78.8% - 86.9%` |
| `3` | `3.27 - 3.57` / `4.0` | `83.2-89.7%` -> `75.8-86.2%` -> `68.2-80.9%` | `75.7% - 85.6%` |
| `5` | `3.87 - 4.35` / `6.0` | `79.4-81.1%` -> `72.8-75.2%` -> `64.2-68.5%` -> `55.9-60.9%` -> `50.4-53.3%` | `57.4% - 67.0%` |

### 5. Memory & KV-Cache Footprint (Third Axis)

All runs used `--gpu-memory-utilization 0.85` (~81.3 GiB allocated VRAM ceiling on the 97,887 MiB GPU; ~30.9 GB FP8 checkpoint weights):

| MTP `n` | Available KV Cache Memory | GPU KV Cache Capacity (tokens) | Max Concurrency @ 64K ctx |
|---|---:|---:|---:|
| `0` | `50.31 GiB` | `1,295,673` | `20.24x` |
| `2` | `49.70 GiB` | `1,030,981` | `16.11x` |
| `3` | `49.70 GiB` | `976,551` | `15.26x` |
| `5` | `49.70 GiB` | `869,587` | `13.59x` |

## Quality & Harness Notes

- **Exactness:** All B0 checks (`text`, `json_schema` scoring logic, `vision`) passed for `n in {0, 2, 3, 5}`. B1 OCR passed `20/20` pages with `0/20` degeneration and strict verbatim LaTeX fidelity.
- **Harness `max_tokens` caveat:** The concurrent grading sweep set `max_tokens = 600`, which truncated long multi-step two-column proof explanations (~620-680 tokens natural length) mid-JSON (`schema_valid` 23-28 / 30 at `C=8/16`). This was confirmed to be output-length truncation rather than `guided_json` + MTP corruption; subsequent experiments should use `max_tokens >= 1024`.

## Key Findings

1. **`MTP n=3` is the concurrency sweet spot (`C=8` and `C=16`) on vLLM `0.35.0`.** While `n=5` reaches the highest single-stream decode speed (`137.8 tok/s`, 2.80x), serial 5-step drafting adds batch overhead that makes `n=5` slightly slower than `n=3` at `C=8` (`632.8` vs `646.3 tok/s`) and `C=16` (`857.3` vs `865.5 tok/s`). Moving from `n=2` to `n=3` gains `+13.1%` at `C=8` and `+10.2%` at `C=16` with zero stability regressions.
2. **Structured grading and OCR exhibit high late-position draft acceptance.** Even at draft position 5, native MTP maintains `50.4-53.3%` acceptance on structured deductive JSON grading, and `98.4%` mean acceptance on verbatim handwritten math OCR (`n=2`). This strongly motivates parallel block drafters (e.g., DFlash2 / DMTP) that predict `block_size=8` tokens in one forward pass rather than serial MTP steps.
3. **No 1K-2K prefill cliff on SM120.** Prefill throughput scales smoothly from `6,187 tok/s` (1,312 prompt tokens) to `7,388 tok/s` (5,137 prompt tokens) at `n=3`.
4. **Unexpected observation: `Prefix cache hit rate: 0.0%` on short (~300-token) shared prompts.** Despite `--enable-prefix-caching`, vLLM logs reported `0.0%` prefix cache hits across all runs for `Qwen3.8-27B` (hybrid Gated DeltaNet / Mamba architecture) with ~300-token system prompts. Hybrid linear-attention block alignment and minimum prefix length thresholds warrant separate investigation for long shared-rubric prefixes.
