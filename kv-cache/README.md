# kv-cache

Reducing what the key-value cache costs in memory, and reusing it across requests.

**Covers:** KV-cache compression, moving cold cache entries to slower storage, and prefix caching (reusing the cache for a shared prompt prefix).

**Questions:** how long a context fits on a given machine under each scheme; what prefix caching saves on real multi-turn workloads; where reuse breaks down.

**Axes moved:** smaller; prefix caching also makes repeated prompts faster.

**Status:** no code yet.

Experiments go in `experiments/YYYY-MM-DD_<short-name>/` (see [CONTRIBUTING](../CONTRIBUTING.md)). Each one records context length, cache hit rate, peak memory, and results from the shared harness in [`../eval/`](../eval/).
