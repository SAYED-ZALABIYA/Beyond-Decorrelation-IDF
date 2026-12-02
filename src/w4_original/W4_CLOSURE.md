# W4 — Accuracy–TC Correlation Audit

## Scope
- Original normal-training trajectories: 3 datasets × 2 architectures × 5 seeds × 40 epochs.
- Unit of replication: independent training seed/run (n=5 per dataset–architecture). Epochs are dependent repeated observations.
- TC metrics: original `tc_sum` (not comparable in magnitude across different block counts) and final-block TC.
- Raw, linearly detrended, quadratically detrended, and first-difference correlations; Pearson and Spearman; accuracy and loss.
- Detrending is a sensitivity analysis, not proof of causal or independent association. Differencing can be noisy and autocorrelated.
- 95% t intervals summarize variation across five seeds and are exploratory, not robust confirmatory intervals.
- No epoch-wise p-values; no causal claims; no selection of favorable correlation definitions.

## Final-block TC versus accuracy: Pearson correlations (mean across 5 seeds)

| Dataset | Architecture | Raw r | Linear detrended r | Quadratic detrended r | First-difference r |
|---|---|---:|---:|---:|---:|
| moons | mlp | +0.367 | +0.356 | +0.123 | -0.003 |
| moons | rnn | +0.779 | +0.628 | +0.242 | +0.055 |
| spiral | mlp | -0.209 | -0.033 | +0.147 | -0.087 |
| spiral | rnn | -0.904 | -0.612 | -0.434 | -0.207 |
| xor | mlp | -0.915 | -0.885 | -0.752 | -0.295 |
| xor | rnn | -0.886 | -0.814 | -0.553 | -0.401 |

## Interpretation protocol
1. Raw correlations alone cannot support a mechanistic accuracy–TC relationship because both series evolve with training time.
2. If detrending/differencing attenuates or reverses correlations, report temporal-trend confounding explicitly.
3. If a correlation persists, call it a within-run association, not evidence that TC causes performance improvements.
4. Between-seed associations have n=5 and must not be treated as precise estimates.
5. W2 has only epochs 0 and 40; it cannot substitute for the 40-epoch W4 time-series analysis.
6. Accuracy/loss and TC are measured on test data in the original pilot; shared evaluation data and ceiling effects remain limitations.
7. This audit uses the original pilot runs, not the W2 architecture-control retraining; label them separately in the paper.

## Proposed paper language
Epoch-wise correlations between Gaussian TC and predictive performance were re-examined at the independent-run level using detrended and first-difference sensitivity analyses. Because both variables evolve during optimization, raw temporal correlations were not interpreted as evidence of an independent or causal relationship. The reported correlations are descriptive and sensitive to trajectory specification; no causal contribution of TC to learning performance is established.

## Closure
W4 can be closed as an audit of association claims once the full CSV summaries are reviewed and the paper figures/text updated.
