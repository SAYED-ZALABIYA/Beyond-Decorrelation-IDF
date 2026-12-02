# W6 — Trajectory Classification Robustness (draft)

Original labels follow `pattern_analysis.py`: Stable if absolute smoothed endpoint change is <5%; otherwise monotonic growth/decay if at least 70% of successive smoothed differences have matching sign; otherwise Non-monotonic.

Sensitivity: stable thresholds 2.5/5/10%; monotonic fractions 60/70/80%; centered smoothing windows 1/3/5. Each run is the unit; grid settings are not independent experiments.

Data begin at epoch 1 (not epoch 0). Relative change is (last-first)/abs(first), whereas signed change in nats is last-first. These are not interchangeable. Smoothing changes endpoints because the rolling mean is centered.

`tc_sum` is comparable as a within-run trajectory but not in magnitude across architectures with different block counts; final-block TC is the preferred cross-architecture diagnostic.

Categories are descriptive and threshold-dependent; avoid calling the 70% rule mathematically monotonic.

## Baseline pattern counts

```
dataset architecture     metric          pattern  n_seeds
  moons          mlp tc_block_2 Monotonic Growth        1
  moons          mlp tc_block_2    Non-monotonic        2
  moons          mlp tc_block_2           Stable        2
  moons          mlp     tc_sum    Non-monotonic        3
  moons          mlp     tc_sum           Stable        2
  moons          rnn tc_block_3 Monotonic Growth        5
  moons          rnn     tc_sum Monotonic Growth        5
 spiral          mlp tc_block_2  Monotonic Decay        1
 spiral          mlp tc_block_2 Monotonic Growth        1
 spiral          mlp tc_block_2    Non-monotonic        2
 spiral          mlp tc_block_2           Stable        1
 spiral          mlp     tc_sum  Monotonic Decay        1
 spiral          mlp     tc_sum Monotonic Growth        1
 spiral          mlp     tc_sum    Non-monotonic        2
 spiral          mlp     tc_sum           Stable        1
 spiral          rnn tc_block_3  Monotonic Decay        2
 spiral          rnn tc_block_3    Non-monotonic        3
 spiral          rnn     tc_sum  Monotonic Decay        5
    xor          mlp tc_block_2  Monotonic Decay        5
    xor          mlp     tc_sum  Monotonic Decay        5
    xor          rnn tc_block_3  Monotonic Decay        5
    xor          rnn     tc_sum  Monotonic Decay        5
```

## Stability

Mean fraction of grid configurations agreeing with the baseline by metric:

```
                mean       min  max
metric                             
tc_block_2  0.851852  0.333333  1.0
tc_block_3  0.837037  0.666667  1.0
tc_sum      0.777778  0.444444  1.0
```
