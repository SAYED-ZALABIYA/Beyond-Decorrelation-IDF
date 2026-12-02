# W2 architecture ablation

Place `w2_architecture_controls.py` inside the existing project's `src/` folder next to `datasets.py`, `models.py`, and `metrics.py`. This is a new experiment, not a re-analysis of original training checkpoints.

## Full run

```powershell
python src/w2_architecture_controls.py --output results/w2_matched
```

## Smoke test

```powershell
python src/w2_architecture_controls.py --datasets moons --seeds 0 --epochs 2 --output results/w2_smoke
```

## Variants

- original_mlp2: two-layer original TinyMLP.
- original_rnn_double3: original 3-step TinyRNN with extra tanh.
- standard_rnn3: same TinyRNN weights/initialization but only built-in RNNCell tanh.
- depth_mlp3: three-layer feedforward MLP, 8 hidden units per layer.
- untied_rnn3: three separate RNNCells with repeated x injection and no extra tanh.

**Important limitations:** Matching the number of measured blocks and width does NOT equate parameter counts, input injection, computation graph, or activation statistics. `standard_rnn3` vs `untied_rnn3` isolates weight tying more closely than comparison to depth_mlp3. Differences in initializations across model families remain. The original RNN reuses x at every step; the MLP does not. The first two variants reproduce the original *model definitions and hyperparameters*, but this is a fresh training run and not guaranteed byte-for-byte equality to the historical results. Do not compare summed TC across 2 vs 3 blocks as a primary outcome. The primary outcome is change in final-block Gaussian TC (epoch 40 minus epoch 0) at the same ridge, with per-seed paired contrasts and final test accuracy. Five seeds are exploratory. Follow-up analysis should report paired seed differences, uncertainty, and potential interaction by task.

For more faithful reproduction of full trajectories, add `--every-epoch` (slower, larger output).
