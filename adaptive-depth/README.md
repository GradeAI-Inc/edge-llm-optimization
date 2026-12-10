# adaptive-depth

Choosing at inference time how many layers a model runs, without changing its weights.

- **Layer looping:** a block of middle layers is run more than once, giving the model extra computation on the same input. Trades time for quality.
- **Early exit:** the forward pass stops before the last layer when the answer is already settled. Trades quality for time.

Both are the same control turned in opposite directions, so they share code and are measured the same way.

**Questions:** which layer ranges can be repeated or skipped without breaking the model; how the quality gain scales with the number of extra passes; whether the choice can be made per token.

**Axes moved:** better (looping) or faster (early exit).

**Status:** no code yet.

**Related reading:** [Scaling Looped Language Models](../papers/notes/2612.13385_looped-lm.md) (layer looping with fine-tuning; expert-tied second pass).

Experiments go in `experiments/YYYY-MM-DD_<short-name>/` (see [CONTRIBUTING](../CONTRIBUTING.md)). Each one records the layer range, the number of passes or the exit rule, and results from the shared harness in [`../eval/`](../eval/).
