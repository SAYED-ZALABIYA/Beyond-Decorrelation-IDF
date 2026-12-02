# W9 bounded validation (not a replacement for the historical pipeline)

This folder contains COPIES of original `train.py`, `models.py`, `metrics.py`, a raw-data generator `datasets_raw.py`, and a leakage-free `datasets.py` that standardizes with training statistics only. The original historical code and CSV are not overwritten.

From this folder:

```powershell
python w9_d1.py --output results/w9
python w9_d2.py --output results/w9
```

D1 uses 15 dataset×seed combinations and performs **no training**. D2 performs 30 normal-training runs, 40 epochs each, with original hyperparameters and original seed-based split. It does **not** reproduce the 90 other historical control runs or the additional W1/W2 ablations.

D2's `delta_final_block` and `delta_tc_sum` are **raw Epoch 40 minus Epoch 1**. `final_test_accuracy` is evaluation against original held-out labels.

Compare D2 against the original `pilot_expanded_results.csv` by `(dataset, architecture, seed)`; avoid comparing values from different baselines or mixing final TC levels with signed deltas. Identical seed IDs do not guarantee bitwise-identical trajectories across machines.

Important: the D1 generator preserves the original dataset functions except for removing their pre-split standardization. The old pipeline uses global standardization before splitting. D1 is a diagnostic of input transformations, not an evaluation of effects on learning. D2 must be evaluated before making claims of robustness to leakage correction.
