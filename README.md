# Beyond Decorrelation: An Integration Dynamics Framework (IDF) for Neural Network Learning

Research reproducibility archive — **release candidate, pending author approval**.

Authors: Mohamed Ahmed Hussein and ElSayed A. Mohammed, El Shorouk Academy, Cairo, Egypt. IEEE-ICCA 2026, accepted for presentation; publication details pending.

## Scope
Gaussian total correlation does not uniformly decrease under the tested training conditions. IDF is a descriptive reporting protocol, not a causal theory. The study uses XOR, Two Moons and Spiral, compact MLP and repeated-input RNN models, five seeds and 40 epochs.

## Protocols
| Protocol | Endpoint interval | Scope |
|---|---|---|
| Historical | 1–40 | Original preprocessing before split (leakage) |
| W1 | 0–40 for initialization-based audits | Measurement sensitivity |
| W2 | 0–40 | 75 architectural retraining runs |
| W9 | 1–40 | 30 train-only-standardization normal runs |

These are separate experiments; their endpoint changes are not interchangeable. W9 does not correct all historical controls. MNIST and convergence experiments are not included.

## Layout
- `src/`: historical scripts and audit modules grouped by study.
- `results/`: recorded CSV outputs, separated by protocol.
- `configs/`: recorded W2 and W9 configuration/environment files.
- `figures/`: archived four-figure set; confirm against camera-ready source before release.
- `reproduce/`: figure-generation script.
- `docs/`: reproduction instructions and validation status.

## Reproduction
See [instructions](docs/REPRODUCIBILITY.md). Full retraining has not been tested in this packaged layout. Do not overwrite archived results. See [license note](LICENSE_NOTE.md).
