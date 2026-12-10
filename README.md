# edge-llm-optimization

Research code from GradeAI on making open-weight large language models run **faster, better and smaller** on edge hardware, without retraining the base model.

> **Status: early.** This repository currently holds the structure and the reporting rules. Code and results are added as each line of work becomes reproducible. Nothing here is a published result yet.

## Scope

We take existing open-weight models and modify them after training. The work falls on three axes:

| Axis | Goal | Techniques |
|---|---|---|
| **Faster** | Same quality, less time | Quantization, speculative decoding, trained draft heads, early exit |
| **Better** | Same weights, higher quality | Layer looping (re-running a block of layers), iterative refinement, other test-time compute |
| **Smaller** | Same capability, less memory | KV-cache compression and tiering, prefix caching, low-bit formats |

Most techniques move more than one axis at once: quantization saves memory and time but can cost quality, and layer looping buys quality with time. For that reason the code is organised by technique, and every result reports all three axes together (see [Reporting rules](#reporting-rules)).

## Target hardware

Small unified-memory machines, where memory bandwidth and capacity are the binding constraints rather than raw compute:

- NVIDIA GB10-class systems (DGX Spark and equivalents)
- NVIDIA Jetson AGX Thor

Results on other hardware are welcome when the configuration is stated in full.

## Layout

| Directory | Contents |
|---|---|
| [`quantization/`](quantization/) | Low-bit weight formats and their speed, memory and quality cost |
| [`speculative-decoding/`](speculative-decoding/) | Draft models and trained draft heads; acceptance-rate and speed-up measurements |
| [`adaptive-depth/`](adaptive-depth/) | Choosing at inference time how many layers to run: layer looping for quality, early exit for speed |
| [`kv-cache/`](kv-cache/) | KV-cache compression, tiering and prefix caching |
| [`eval/`](eval/) | Shared harness that measures speed, quality and memory in one run |
| [`papers/`](papers/) | Reading list: related papers by other groups, each with a short note in English and Chinese |

Experiments live inside each technique directory as `experiments/YYYY-MM-DD_<short-name>/`. [CONTRIBUTING.md](CONTRIBUTING.md) says where data, results and papers go and what must stay out.

## Reporting rules

A number without its conditions cannot be compared with anything. Every throughput or quality figure in this repository states:

- **Task**: new generation, editing, or structured output
- **Decoding**: greedy or sampling (with parameters); reasoning mode on or off
- **Load**: concurrency; for speculative decoding, the draft method and draft length
- **Software**: inference engine and commit; model repository and revision
- **Hardware**: machine model, memory size, power mode
- **All three axes**: tokens per second and total task time; a quality score on a named benchmark; peak memory

Each figure is labelled by source: **measured here**, **author-reported**, or **third-party**. Only *measured here* figures count as results of this repository.

## What is not in this repository

- Model weights. Scripts download them from their original source, under the original license.
- Datasets that we do not have the right to redistribute.

## License

Copyright 2026 Grade AI, Inc.

Code in this repository is released under the [PolyForm Noncommercial License 1.0.0](LICENSE.md); see also [NOTICE](NOTICE).

- **Noncommercial use is permitted**, including research, teaching and personal study.
- **Commercial use is not permitted** under this license. For a commercial license, contact Grade AI, Inc. at <jinyue@gradeai.us>.

Models and datasets referenced by the scripts keep their own licenses; check them before use.

## Citation

Citation details will be added with the first paper. Reproduction scripts and result tables for our own papers will be added in a `publications/` directory at that point.
