# W4 — Corrected correlation intervals

## Scope and correction
- Source: existing seed-level W4 correlations; no model retraining and no recalculation of individual-run correlations.
- Each correlation is transformed with Fisher z = atanh(r); a t interval is formed across independent training runs on the z scale and back-transformed with tanh.
- The `_mean` columns are now Fisher-z aggregated correlations, **not arithmetic means**. The old arithmetic means are retained in `_arithmetic_mean` columns.
- Fisher z is used as a bounded-scale summary, **not** as a guarantee of valid 95% coverage with only five training seeds.
- Runs may share data-generation seeds, and within-run epoch dependence remains. CIs are exploratory.
- First-difference correlations and detrended correlations can be affected by temporal autocorrelation and ceiling effects.
- No significance claims or causal inference are drawn from the corrected intervals.

## Final-block TC versus accuracy: Pearson, Fisher-z aggregate

| Task | Architecture | Raw r | Quadratic detrended r | First-difference r | First-difference 95% CI |
|---|---|---:|---:|---:|---|
| moons | mlp | +0.522 | +0.153 | -0.006 | [-0.554, +0.546] |
| moons | rnn | +0.786 | +0.277 | +0.055 | [-0.082, +0.190] |
| spiral | mlp | -0.336 | +0.159 | -0.123 | [-0.659, +0.496] |
| spiral | rnn | -0.925 | -0.487 | -0.221 | [-0.525, +0.133] |
| xor | mlp | -0.930 | -0.765 | -0.317 | [-0.623, +0.073] |
| xor | rnn | -0.896 | -0.709 | -0.449 | [-0.775, +0.067] |

## Scientific conclusion
Strong raw accuracy–Gaussian TC correlations were attenuated under detrending and first differences. This sensitivity to shared training-time trends weakens the original association-based interpretation. No independent or causal role of TC in learning performance is established.

## Closure
W4 — Addressed with temporal-trend and statistical-reporting limitations. Do not reopen estimator calibration or architecture experiments on this basis.
