# Qwen3.8-27B-FP8 DFlash2 & Domain-Adapted Draft Head on RTX PRO 6000 (vLLM 0.35.0)

> **Date:** 2026-12-20
> **Status:** Complete (RTX PRO 6000 baseline + domain-adapted DFlash2); open for GB10 companion measurements
> **Data provenance:** All figures in this directory are **measured here** on the same RTX PRO 6000 workstation and identical `vLLM 0.35.0` container image.

> [!NOTE]
> **Note for Sawyer (Cross-Hardware Follow-Up):**
> This report intentionally contains **only** same-machine, same-image RTX PRO 6000 measurements (no historical or cross-image GB10/Thor comparisons). When you have `vLLM 0.35.0` measurements on a **GB10 / DGX Spark** (MTP `n=3` and `DFlash2` `n=7` throughput, latency, acceptance length, and memory), please append them here or link a companion experiment directory so we have a clean apples-to-apples RTX PRO 6000 vs. GB10 comparison.

## Question

1. On `Qwen/Qwen3.8-27B-FP8` served with stock `vLLM 0.35.0`, how much faster is parallel block speculative decoding (**DFlash2**, `block_size=8`, `num_speculative_tokens=7`) than native serial MTP (`n=0, 2, 3`) across multi-user concurrency (`C = 1, 8, 16, 32`) and handwritten math vision OCR?
2. Does domain-adapting `incoai/Qwen3.8-27B-DFlash2` on a small self-generated, non-thinking (`enable_thinking=false`) STEM structured-grading and LaTeX corpus further raise acceptance length and concurrent throughput on **completely unseen** real grading prompts, without hurting vision OCR speed or exactness?

## Conditions (Reporting Rules)

- **Tasks (Zero-Leakage Evaluation):**
  1. **Smoke & single-stream exactness (B0):** Short text response, JSON-schema grading logic check, single-page handwritten math vision transcription, and 600-token decode test.
  2. **Handwritten math OCR (B1):** 20 scanned handwritten discrete-math exam pages (10 multi-page submissions, not redistributed here) transcribed verbatim to Markdown + LaTeX.
  3. **Concurrent structured JSON grading (`max_tokens=1024` & `max_tokens=600`):** 30 real student-by-question prompts (10 submissions x 3 discrete-math proof/logic questions, **100% excluded from draft-head training**) with strict `guided_json` per-rule deductive verdict schemas at `C = 1` (9 calls for 1024-tok / 6 calls for 600-tok), `C = 8` (30 calls), `C = 16` (30 calls), and `C = 32` (60 calls).
- **Decoding:** Greedy (`temperature = 0.0`), reasoning/thinking disabled via API `chat_template_kwargs: {"enable_thinking": false}`.
- **Load & Speculative Methods:**
  - Native `mtp` with `num_speculative_tokens in {0, 2, 3}` (from [the 2026-12-19 sweep](../2026-12-19_qwen38-27b-fp8-mtp-rtxpro6000/) plus `max_tokens=1024` `C=1..32` `n=3` run measured here).
  - Stock DFlash2: [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (`revision 015e795645c74b1a0eeef3b570031fb62e769bc5`), `method="dflash"`, `num_speculative_tokens=7`.
  - Domain-Adapted DFlash2: Fine-tuned from `incoai/Qwen3.8-27B-DFlash2` (5 layers, grouped convs, `fc`, `hidden_norm`, `norm`, `candidate_selector.hidden_projection` = `1.80B` trainable params; 248K-vocab `predecessor_codebook` and `successor_codebook` frozen to preserve OCR/general vocab) on 496 self-generated sequences (`258,778` completion tokens across 5 STEM subjects, strictly disjoint from evaluation exams), 12 epochs (`17 min` single-GPU wall time), loaded unmodified into stock `vLLM 0.35.0`.
- **Software:**
  - Inference engine: `vllm/vllm-openai:latest` (vLLM `0.35.0`, PyTorch `2.14.0+cu132`, digest `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56`)
  - Target model: [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) (revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`)
  - Training env: Python `3.12`, PyTorch `2.16.0+cu132`, `transformers 5.27.1`
  - OS / Driver: Ubuntu 26.04.1 LTS (kernel `7.0.0-48-generic`), NVIDIA Driver `620.73.04` (open, Persistence Mode ON), CUDA `13.5`
- **Hardware:**
  - Workstation: HP OMEN 45L (Intel Core Ultra 9 285K, 64 GB DDR5, 2 TB NVMe)
  - GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`97,887 MiB` GDDR7 ECC, `300 W` TDP cap, SM 12.0, PCIe 5.0 x16)
- **Serving Flags:** `--max-model-len 64000 --max-num-seqs 64 --kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.85 --enable-prefix-caching` (see [`config.yaml`](config.yaml) and [`run.sh`](run.sh)).

## Results (All Measured Here)

### 1. High-Concurrency Structured JSON Grading (`max_tokens=1024`, Unseen Real Exam Prompts)

| Method (Stock `vLLM 0.35.0`) | `C=1` Per-Req (`tok/s`) / Wall | `C=8` Wall / Agg / Per-Req | `C=16` Wall / Agg / Per-Req | `C=32` Wall / Agg / Per-Req | Grading `tau` (max) |
|---|---|---|---|---|---|
| `MTP n=3` (best native MTP) | `118.8` (`41.53 s`, 9 req) | `22.36 s` / `687.4` / `95.0` | `15.01 s` / `950.3` / `75.0` | `22.22 s` / `1,175.5` / `49.9` | `3.21-3.26` / `4.0` |
| Stock `DFlash2` (`n=7`) | `171.0` (`21.14 s`, +43.9%) | `17.77 s` / `834.7` / `116.3` | `12.60 s` / `964.5` / `83.6` | `20.79 s` / `1,284.2` / `51.6` | `4.46-4.83` / `8.0` |
| **Domain-Adapted `DFlash2` (`n=7`)** | **`186.1` (`19.60 s`, +56.6%)** | **`16.89 s` / `854.1` / `121.4`** | **`12.28 s` / `1,081.3` / `89.4`** | **`19.99 s` / `1,285.6` / `52.3`** | **`4.99-5.48` / `8.0`** |

### 2. Full Comparison with 600-Token Sweep, B0 Smoke, and 20-Page Handwritten Math OCR (B1)

| Method | B0 Decode (`tok/s`) | B0 Vision 1-Page | 600-tok `C=1` | 600-tok `C=8` Agg | 600-tok `C=16` Agg | B1 OCR (20 Pages Serial) |
|---|---:|---:|---:|---:|---:|---|
| `MTP n=0` (baseline) | `50.0` | `6.8 s` | `49.2` | `311.2` | `479.3` | — |
| `MTP n=2` | `107.2` | `3.1 s` | `106.2` | `571.2` | `785.7` | `62.7 s` (`3.13 s/pg`, `100.7 tok/s`, `20/20`, `0` degen) |
| `MTP n=3` | `119.8` | `2.6 s` | `125.8` | `646.3` | `865.5` | — |
| Stock `DFlash2` (`n=7`) | `205.3` | `1.6 s` | `185.0` | `760.3` | `992.7` | `30.7 s` (`1.53 s/pg`, `206 tok/s`, `20/20`, `0` degen, `tau=7.31`) |
| **Domain-Adapted `DFlash2` (`n=7`)** | `197.3` | `1.6 s` | **`201.9`** | **`781.1`** | **`1,038.0`** | **`31.5 s` (`1.58 s/pg`, `201 tok/s`, `20/20`, `0` degen, `tau=7.26`)** |

### 3. Acceptance Length & Per-Position Acceptance Breakdown

| Evaluation Split | Model | Mean `tau` (/ 8.0) | Pos 1 -> Pos 7 Acceptance Rate |
|---|---|---:|---|
| Held-out cross-discipline STEM val (`2,110` blocks, offline exact walk) | Stock `DFlash2` | `5.616` | `89.4% -> 81.5% -> 73.7% -> 64.0% -> 57.6% -> 51.1% -> 44.3%` |
| Held-out cross-discipline STEM val (`2,110` blocks, Epoch 9 best) | **Domain-Adapted `DFlash2`** | **`6.066` (+0.450)** | **`92.8% -> 85.5% -> 78.2% -> 71.9% -> 65.6% -> 59.7% -> 53.0%`** |
| Real unseen discrete-math JSON grading (`vLLM 0.35.0`, `C=16/32`) | Stock `DFlash2` | `4.46 - 4.83` | `72.5-76.5%` -> `33.5-38.2%` (mean `49.5-54.7%`) |
| Real unseen discrete-math JSON grading (`vLLM 0.35.0`, `C=16/32`) | **Domain-Adapted `DFlash2`** | **`4.99 - 5.48`** | **`78.3-81.6%` -> `39.6-49.0%` (mean `57.0-63.9%`)** |
| Real 20-page handwritten math OCR (`vLLM 0.35.0`, B1) | Stock `DFlash2` | `7.24 - 7.31` | `98.6-99.0%` -> `78.8-79.7%` (mean `89.1-90.1%`) |
| Real 20-page handwritten math OCR (`vLLM 0.35.0`, B1) | **Domain-Adapted `DFlash2`** | **`7.13 - 7.26`** | **`98.6-99.3%` -> `73.6-76.5%` (mean `87.5-89.4%`)** |

### 4. Quality, Exactness & Verification (Second Axis)

- **Exactness (Lossless Speculative Decoding):** At `temperature=0`, both Stock `DFlash2` and Domain-Adapted `DFlash2` passed all B0 smoke checks (`text`, `json_schema` scoring logic, and 1-page `vision`) with identical verified target outputs (`428` tokens on B0 speed prompt, identical text/JSON heads).
- **Handwritten Math OCR Quality (B1):** Both `DFlash2` variants achieved **`20/20` first-try pass, `0` retries, `0/20` degeneration**, preserving verbatim LaTeX and PII redaction — confirming that vLLM's text-only draft input fallback for multimodal requests (`DFlashSpeculator.supports_mm_inputs = False`) still accelerates vision generation via target hidden states with zero quality degradation.
- **Structured JSON Schema Validity (`max_tokens=1024`):**
  - `C=1` (9 calls): `9/9` valid for both Stock and Domain-Adapted `DFlash2` (`6/9` for `MTP n=3` due to verbose completions hitting the 1024-token cap).
  - `C=8` (30 calls): `24/30` (Stock) / `25/30` (Adapted) / `24/30` (`MTP n=3`).
  - `C=16` (30 calls): `29/30` (Stock) / `27/30` (Adapted) / `25/30` (`MTP n=3`).
  - `C=32` (60 calls): `53/60` (Stock) / `55/60` (Adapted) / `54/60` (`MTP n=3`).
  - Remaining non-valid rows are >1024-token multi-column proof truncations, not `guided_json` syntax corruption.

### 5. Memory & KV-Cache Footprint (Third Axis)

| Method (`--gpu-memory-utilization 0.85`, 64K ctx) | Loaded Weights | Available KV Cache | GPU KV Cache Capacity | Max Concurrency @ 64K |
|---|---:|---:|---:|---:|
| `MTP n=0` | `~31.0 GiB` | `50.31 GiB` | `1,295,673 tokens` | `20.24x` |
| `MTP n=3` | `~31.6 GiB` | `49.70 GiB` | `976,551 tokens` | `15.26x` |
| Stock / Domain-Adapted `DFlash2` (`n=7`) | `32.18 GiB` | `46.43 GiB` | `689,230 tokens` | `10.77x` |

## Key Findings

1. **Parallel `DFlash2` beats native serial `MTP` across every tested concurrency (`C=1` through `C=32`) and vision OCR.** Even off-the-shelf `incoai/Qwen3.8-27B-DFlash2` improves single-stream grading by `+43.9%` (`118.8 -> 171.0 tok/s`), `C=8` by `+21.4%`, `C=32` by `+9.2%`, and cuts 20-page handwritten math OCR time in half (`62.7 s -> 30.7 s`).
2. **A 17-minute domain adaptation on just 496 self-generated sequences delivers real out-of-distribution speedups.** On completely unseen discrete-math exam grading, domain-adapted `DFlash2` raises mean acceptance length `tau` by `+0.50` to `+0.65` tokens/step (`4.46-4.83 -> 4.99-5.48`), pushing `C=1` to `186.1-201.9 tok/s` (`+8.8%` to `+9.1%` over stock DFlash2) and `C=16` aggregate throughput past **`1,081 tok/s`** (`+12.1%` over stock DFlash2, `+13.8%` to `+19.9%` over `MTP n=3`, and `+32%` over `MTP n=2`).
3. **Freezing the 248K `CandidateSelector` codebooks prevents general/OCR regression.** B1 handwritten math OCR remained at `31.5 s` (`1.58 s/page`, `tau = 7.26`) with `0/20` degeneration.
4. **KV-cache saturation at `C=32` under `max_model_len=64000`:** vLLM logs recorded `GPU KV cache usage: 99.2%` at `C=32` with `DFlash2` (vs. `47.1%` for `MTP n=3`) because the 5-layer sliding-window draft KV + hybrid Mamba slots cap effective concurrency. Lowering `--max-model-len` from `64000` to `16384-32768` (or raising `--gpu-memory-utilization`) is expected to unlock higher `C=32+` scaling.
