# `unsloth-mtp`

CLI tool powered by **Unsloth** (`unslothai/llama.cpp` + Unsloth GGUF checkpoints) to serve, test, and benchmark open-weight LLMs with speculative decoding / Multi-Token Prediction (**DSpark**, **DFlash / DFlash2**, and native **MTP**) on [`qwen_grading_bench`](../qwen_grading_bench/).

## Purpose

`unsloth-mtp` automates model/drafter resolution, Hugging Face GGUF downloads, GGUF header probing, `llama-server` launch flags, and end-to-end grading benchmarks so you can compare speculative decoding methods (DSpark, DFlash/DFlash2, native MTP, or no speculation) with a single command.

## Installation

```bash
cd unsloth_mtp
pip install -e .
```

Requires Python `>=3.10` (`typer`, `rich`, `huggingface_hub`) and a local Unsloth `llama-server` installation (checked via `unsloth-mtp doctor`).

## Supported Models & Drafters

| Model Key | Target Repo (Default Quant) | DSpark (`--mtp dspark`) | DFlash (`--mtp dflash`) | Native MTP (`--mtp mtp`) |
|---|---|---|---|---|
| `qwen27b` | `unsloth/Qwen3.8-27B-GGUF` (`UD-Q4_K_XL`) | `erlidev/Qwen3.8-27B-DSpark-GGUF` (`Q8_0`) | `z-lab/Qwen3.8-27B-DFlash2-GGUF` (`Q8_0`) | `unsloth/Qwen3.8-27B-GGUF` (`MTP/mtp-Qwen3.8-27B-Q4_0.gguf`) |
| `inkling2` | `unsloth/Inkling-2-Mini-GGUF` (`UD-Q4_K_XL`) | `unsloth/Inkling-2-Mini-GGUF` (`dspark-Inkling-2-Mini-Q8_0.gguf`) | `maternion/Inkling-2-Mini-DFlash2-GGUF` (`Q8_0`) | N/A |
| `gemma4-12b` | `unsloth/gemma-4-12b-it-GGUF` (`UD-Q4_K_XL`) | `williamliao/dspark_gemma4_12b-GGUF` (`Q8_0`)* | `williamliao/gemma-4-12B-it-DFlash-GGUF` (`Q8_0`) | `unsloth/gemma-4-12b-it-GGUF` (`MTP/mtp-gemma-4-12b-it-Q8_0.gguf`) |

Aliases: `qwen` / `qwen3.8-27b` -> `qwen27b`, `inkling` / `inkling-2-mini` -> `inkling2`, `gemma4` / `gemma-4-12b` -> `gemma4-12b`. Pass `--mtp none` to disable speculative decoding.

\* Note on Gemma 4 12B DSpark: `williamliao/dspark_gemma4_12b-GGUF` converts `deepseek-ai/dspark_gemma4_12b_block7` without `markov_w1`/`conf_proj` tensors; `unsloth-mtp` inspects the GGUF header and automatically selects `--spec-type draft-dflash` when `markov_w1` is absent.

## How to Use

### 1. Inspect catalog and environment

```bash
# List supported models, drafters, and local cache status
unsloth-mtp list

# Check Unsloth runtime, llama-server binary, GPU, memory, port 8000, and qwen_grading_bench
unsloth-mtp doctor
```

### 2. Pre-download models and drafters

```bash
# Download target, mmproj, and all drafters for a model
unsloth-mtp download gemma4-12b --mtp all

# Download only a specific drafter or all catalog models
unsloth-mtp download qwen27b --mtp dspark --quant UD-Q4_K_XL
unsloth-mtp download --all-models --mtp all
```

### 3. Serve an OpenAI-compatible `/v1` endpoint

```bash
# Serve on port 8000 (or pass --port 8001 / --auto-port if 8000 is busy)
unsloth-mtp serve gemma4-12b --mtp dflash --port 8001
unsloth-mtp serve qwen27b --mtp dspark --port 8001
unsloth-mtp serve inkling2 --mtp dflash --port 8001 --parallel 1 --ctx-size 32768
```

Useful `serve` options: `--quant`, `--draft-quant`, `--draft-n-max` (`-k`), `--draft-p-min`, `--draft-sampling` (`greedy` or `probabilistic`), `--spec-type`, `--no-vision`, `--llama-arg`, and `--dry-run`.

### 4. Run `qwen_grading_bench` end-to-end

`bench` starts a managed `llama-server` (or connects to an existing server via `--base-url`), runs `qwen_grading_bench/bench.py`, prints speculative decoding `/metrics`, and runs `analyze.py`:

```bash
# Full or subset OCR + grading benchmark
unsloth-mtp bench gemma4-12b --mtp dflash --students 0 --repeats 1

# Text-only grading using transcripts from an existing results JSON
unsloth-mtp bench qwen27b --mtp dspark --no-vision --transcripts-from ../qwen_grading_bench/results_q27.json

# Point to a custom bench directory or existing server
unsloth-mtp bench inkling2 --mtp dflash --bench-dir ../qwen_grading_bench --parallel 1 --workers 1
```

### 5. Quick single-prompt smoke test

```bash
unsloth-mtp chat gemma4-12b --mtp dflash --prompt "Prove De Morgan's law."
unsloth-mtp chat gemma4-12b --mtp dflash --image page.png --prompt "Transcribe this page."
```

## Tests

```bash
cd unsloth_mtp
pytest
```
