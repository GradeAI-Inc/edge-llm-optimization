# Contributing

This repository is public. It is the shared place for experiment data, results and related papers, so that everyone working on these topics can see the same material.

Early and rough is fine. A result with its conditions stated is more useful here than a polished one that stays on a single machine.

## Where things go

| You have | Put it in | Minimum to include |
|---|---|---|
| A paper worth reading | The **Queue** table in [`papers/README.md`](papers/README.md) and [`papers/README_zh.md`](papers/README_zh.md) | Title, link, one line on why it matters |
| A note on a paper | `papers/notes/`, following the [rules in `papers/`](papers/README.md#rules) | English and Chinese versions with the same version number |
| An experiment: data, results, scripts | `<technique>/experiments/YYYY-MM-DD_<short-name>/` | A `README.md` stating the question, the conditions and the outcome |
| Measurement code shared by several techniques | [`eval/`](eval/) | How to run it |

`<technique>` is one of [`quantization/`](quantization/), [`speculative-decoding/`](speculative-decoding/), [`adaptive-depth/`](adaptive-depth/) or [`kv-cache/`](kv-cache/). If an experiment spans several, put it under the technique being varied and link to it from the others.

## Experiment directories

```
speculative-decoding/experiments/2026-12-10_draft-length-sweep/
├── README.md        question, conditions, outcome
├── run.sh           the exact command or script that produced the numbers
├── config.yaml      settings that are not on the command line
└── results.csv      summarized results, small enough to read in a diff
```

The `README.md` states the conditions listed under [Reporting rules](README.md#reporting-rules), and labels each figure as **measured here**, **author-reported** or **third-party**. Negative results and failed runs belong here too; say what was tried and what happened.

## What stays out

- **Model weights and checkpoints.** Link to the source repository and revision.
- **Raw logs and large outputs.** Keep them on the machine and commit the summary. `results/raw/` and `*.log` are ignored by git.
- **Third-party paper PDFs.** Keep local copies in `papers/pdf/` (ignored by git) and link to the source.
- **Third-party code, weights or data whose license does not allow redistribution.** Link to it instead.
- **Anything private:** access tokens, hostnames, internal addresses, personal names, unreleased internal documents.

## How to submit

- Small additions (a paper link, a note, a new experiment directory) can be pushed to a branch and merged through a pull request without waiting for a long review.
- Changes to shared files (the top-level README, the reporting rules, `eval/`) go through a pull request with a reviewer.
- For questions, or material you are not sure belongs here, open an issue.
