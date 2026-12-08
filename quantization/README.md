# quantization

Low-bit weight formats for open-weight models on edge hardware.

**Question:** for a given model and machine, which format gives the best trade between speed, peak memory and quality?

**Axes moved:** faster, smaller; quality usually drops and must be measured.

**Status:** no code yet.

Each experiment added here records the source model and revision, the quantization tool and its commit, the calibration data, and results from the shared harness in [`../eval/`](../eval/).
