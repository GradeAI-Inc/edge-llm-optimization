# papers — reading list

> **Version**: v1.1.0 · **Last modified**: 2026-12-10 · **Language**: English | [中文](README_zh.md)

Papers by other groups that bear on this repository, each with a short note on what it shows and what it means for our work.

| Paper | Source | Added | Topic | In one line | Note |
|---|---|---|---|---|---|
| Scaling Looped Language Models: Regularization and Efficiency in Depth | [arXiv:2612.13385v1](https://arxiv.org/abs/2612.13385) · Xiaomi, SJTU | 2026-12-10 | [`adaptive-depth/`](../adaptive-depth/) | Running a 22-layer block twice in a 700B model, sharing only the experts, matches a 38%-larger model with 0.74% more parameters after fine-tuning | [EN](notes/2612.13385_looped-lm.md) · [中文](notes/2612.13385_looped-lm_zh.md) |
| DMTP: A Better First Token for Block Drafting via MTP | [arXiv:2611.37561v2](https://arxiv.org/abs/2611.37561) · Alibaba, ZJU, HUST, USTC | 2026-12-10 | [`speculative-decoding/`](../speculative-decoding/) | Let the model's native MTP module draft the first token and a parallel drafter the rest; accepted length rises 11% to 28% over the parallel drafter alone | [EN](notes/2611.37561_dmtp.md) · [中文](notes/2611.37561_dmtp_zh.md) |

## Queue

Papers worth reading that have no note yet. Adding a row here needs only the link and one line; the note can follow later, from anyone. When a note is written, move the row to the table above.

| Paper | Source | Added | Topic | Why it matters |
|---|---|---|---|---|
| *(empty)* | | | | |

## Rules

- **Add to the queue first.** A paper does not need a note to be listed. Keep the queue identical in both language versions.

- **One note per paper, in English and Chinese.** File names: `notes/<arxiv_id>_<short-name>.md` and `notes/<arxiv_id>_<short-name>_zh.md`.
- **The two language versions carry the same version number and date.** Change both in the same commit. Raise the patch number for corrections, the minor number when content is added, the major number for a rewrite.
- **This index follows the same rule** as its Chinese counterpart, [`README_zh.md`](README_zh.md).
- **Numbers in notes are author-reported** unless marked as our estimate or as measured here.
- **PDFs are not committed.** Most arXiv papers are not licensed for redistribution. Keep local copies in `papers/pdf/` (ignored by git), named `<arxiv_id>_<short-name>.pdf`, and link to the source instead.
