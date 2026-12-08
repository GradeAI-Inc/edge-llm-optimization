# speculative-decoding

A cheap drafter proposes several tokens; the full model verifies them in one pass. Output is unchanged when verification is exact, so the gain is pure speed.

**Question:** how much speed-up does each kind of drafter give on edge hardware, and what does a drafter trained for a specific target model add over a generic one?

**Covers:** separate draft models, draft heads attached to the target model, and the training recipes for those heads.

**Axes moved:** faster; costs some memory for the drafter.

**Status:** no code yet.

Each experiment added here records the draft method, draft length, acceptance rate, and results from the shared harness in [`../eval/`](../eval/).
