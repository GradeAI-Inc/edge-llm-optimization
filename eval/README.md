# eval

Shared measurement harness. Every technique in this repository is measured here, so results are comparable across directories.

One run reports all three axes:

| Axis | Measurements |
|---|---|
| Speed | Tokens per second, time to first token, total task time |
| Quality | Score on a named benchmark, compared with the unmodified model under the same decoding settings |
| Memory | Peak memory during the run |

Each result file also records the conditions listed under *Reporting rules* in the [top-level README](../README.md#reporting-rules).

**Status:** no code yet. The first version will define the result file format and a baseline run for an unmodified model.
