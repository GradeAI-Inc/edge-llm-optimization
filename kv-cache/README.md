# kv-cache

Reducing what the key-value cache costs in memory, and reusing it across requests.

**Covers:** KV-cache compression, moving cold cache entries to slower storage, and prefix caching (reusing the cache for a shared prompt prefix).

**Questions:** how long a context fits on a given machine under each scheme; what prefix caching saves on real multi-turn workloads; where reuse breaks down.

**Axes moved:** smaller; prefix caching also makes repeated prompts faster.

**Status:** no code yet.

Each experiment added here records context length, cache hit rate, peak memory, and results from the shared harness in [`../eval/`](../eval/).
