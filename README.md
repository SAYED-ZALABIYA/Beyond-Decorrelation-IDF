
# Beyond Decorrelation: An Integration Dynamics Framework (IDF) for Neural Network Learning

![Python](https://img.shields.io/badge/Python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12.1-orange)
![Research](https://img.shields.io/badge/Research-Neural%20Representation%20Dynamics-blue)
![Conference](https://img.shields.io/badge/IEEE--ICCA-2026-red)
![Status](https://img.shields.io/badge/Status-Reproducibility%20Archive%20in%20Preparation-yellow)

## 1. Overview

This repository is intended to provide the experimental source code, configurations, numerical results, and visualization scripts supporting the research paper:

**Beyond Decorrelation: An Integration Dynamics Framework (IDF) for Neural Network Learning**

The study investigates whether successful neural network optimization consistently reduces statistical dependence within hidden representations.

Using Gaussian Total Correlation (TC), architectural controls, measurement diagnostics, and reproducibility audits, we examine how representation dependence evolves during neural network training.

The Integration Dynamics Framework (IDF) is an operational descriptive reporting protocol rather than a validated mechanistic theory of neural integration.

## 2. Research Objectives

- Characterize statistical dependence dynamics during neural network training.
- Compare feed-forward and repeated-input recurrent architectures.
- Investigate task-dependent and architecture-dependent TC trajectories.
- Evaluate sensitivity to covariance regularization.
- Examine spectral concentration and effective dimensionality.
- Compare Gaussian and noise-regularized non-Gaussian dependence estimates.
- Audit experimental reproducibility and preprocessing validity.

## 3. Main Findings

The experimental results demonstrate that Gaussian Total Correlation does not uniformly decrease during neural network training.

The observed dependence trajectories vary across tasks, architectures, and training seeds.

Key observations include:

- Negative mean final-block TC changes for both XOR architectures.
- Positive mean final-block TC changes for both Two Moons architectures.
- Negative mean final-block TC changes for both Spiral architectures.
- Heterogeneous seed-level directions for Two Moons/MLP and Spiral/MLP.
- Two Moons TC growth is not unique to recurrent architectures.
- Substantial sensitivity of Gaussian TC magnitude to ridge regularization.
- Disagreement between Gaussian TC and noise-regularized kNN-based estimates.
- Preservation of the original change directions after correcting preprocessing leakage.

These findings do not establish a causal relationship between statistical dependence and learning performance.

## 4. Experimental Design

| Component | Configuration |
|---|---|
| Tasks | XOR, Two Moons, Spiral |
| Samples | 1,024 per dataset seed |
| Dataset noise parameter | 0.1 |
| Train/test partition | 80% / 20% |
| Primary architectures | MLP and repeated-input RNN |
| Hidden width | 8 |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Batch size | 128 |
| Training epochs | 40 |
| Independent seeds | 0, 1, 2, 3, 4 |
| Primary ridge | 1e-6 |
| Primary outcome | Signed final-block Gaussian TC change |

## 5. Experimental Protocols

### Historical Protocol

The original experimental pipeline standardized input features before the train-test partition.

This introduced preprocessing leakage.

Historical results are retained for transparency and are explicitly distinguished from the corrected validation.

Signed changes are measured between epochs 1 and 40.

### W1: Measurement Diagnostics

The measurement audit investigates:

- Covariance ridge sensitivity.
- Effective rank.
- Participation ratio.
- Activation saturation.
- Finite-sample sensitivity.
- Shuffled-column null models.
- Non-Gaussian dependence estimation.
- Covariance-matched Gaussian surrogate calibration.

Initialization-based diagnostic changes are measured between epochs 0 and 40.

### W2: Architectural Controls

The architectural-control study consists of 75 training runs across three tasks, five architectural variants, and five seeds per setting.

| Architecture | Parameters |
|---|---:|
| Original two-layer MLP | 114 |
| Original double-tanh RNN | 114 |
| Standard RNNCell | 114 |
| Three-layer MLP | 186 |
| Untied recurrent network | 306 |

W2 endpoint changes are measured between epochs 0 and 40.

The architectural variants are not fully parameter matched.

### Leakage-Free Validation

Thirty normal-training experiments were repeated using training-only input standardization.

All 30 paired seed-level change directions were preserved for both final-block Gaussian TC and summed within-block Gaussian TC.

Six corrected configurations were independently replayed in the recorded computational environment.

## 6. Primary Numerical Results

Mean signed final-block Gaussian TC changes in nats, measured from epoch 1 to epoch 40.

| Task / Architecture | Historical | Corrected | Sign Agreement |
|---|---:|---:|---:|
| XOR / MLP | -9.182 | -9.237 | 5/5 |
| XOR / RNN | -8.022 | -7.933 | 5/5 |
| Two Moons / MLP | +2.884 | +2.637 | 5/5 |
| Two Moons / RNN | +12.773 | +12.725 | 5/5 |
| Spiral / MLP | -1.328 | -1.829 | 5/5 |
| Spiral / RNN | -8.571 | -8.582 | 5/5 |

Sign agreement does not imply identical numerical magnitudes or identical change directions across all seeds within a configuration.

## 7. Measurement Sensitivity

For the Two Moons/RNN final representation, the W1 measurement audit reports the following mean signed changes:

| Ridge regularization | Gaussian TC change (nats) |
|---|---:|
| 1e-6 | +11.856 |
| 1e-4 | +7.904 |
| 1e-2 | +3.274 |

The positive direction persists across the evaluated ridge settings, while the magnitude decreases substantially.

These results are accompanied by reduced effective rank and participation ratio.

Consequently, Gaussian TC growth should not be interpreted as direct evidence of increased functional integration.

## 8. Integration Dynamics Framework (IDF)

IDF consists of four operational stages:

1. Specify the task, architecture, seeds, measurement partition, and activation locations.
2. Calculate within-block Gaussian TC using explicitly defined measurement settings.
3. Report signed endpoint changes, seed-level dispersion, and secondary trajectory summaries.
4. Compare experimental configurations and perform measurement sensitivity audits.

IDF is a descriptive reporting protocol.

It does not constitute a causal theory of learning or an estimator-independent measure of information integration.

## 9. Repository Structure

The planned repository organization is:

```text
Beyond-Decorrelation-IDF/
├── README.md
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── src/
├── configs/
├── results/
├── figures/
├── reproduce/
└── docs/
```

The final file inventory and execution instructions will be documented after the original experimental artifacts have been organized and verified.

## 10. Recorded Computational Environment

The corrected-pipeline reproducibility audit used:

| Component | Version |
|---|---|
| Operating system | Windows 11 |
| Python | 3.14.0 |
| PyTorch | 2.12.1+cpu |
| NumPy | 2.3.4 |
| SciPy | 1.16.2 |
| scikit-learn | 1.7.2 |

These versions describe the recorded audit environment.

Cross-platform numerical identity has not been established.

## 11. Reproducibility

The reproducibility archive is being prepared to include:

- Original experimental source code.
- Experiment configurations.
- Seed-level numerical results.
- Measurement diagnostic outputs.
- Architectural-control results.
- Leakage-free validation results.
- Figure-generation scripts.
- Exact execution instructions.

Historical and corrected experimental outputs will be maintained separately.

Execution commands will be documented after verification of the archived scripts and their dependencies.

## 12. Scientific Limitations

The present study is limited to:

- Three synthetic classification tasks.
- Compact neural network architectures.
- Five independent seeds per setting.
- A fixed 40-epoch training horizon.
- Incomplete architectural parameter matching.
- Estimator-dependent statistical measurements.
- Different available baseline epochs across experimental protocols.

Training to convergence and generalization to real-world benchmarks such as MNIST have not been established in the present study.

## 13. Publication

**Title:** Beyond Decorrelation: An Integration Dynamics Framework (IDF) for Neural Network Learning

**Conference:** IEEE-ICCA 2026

**Status:** Accepted for presentation; final publication pending.

The official publication DOI will be added when available.

## 14. Citation

If you use this research or its associated experimental artifacts, please cite the corresponding paper.

```bibtex
@inproceedings{hussein2026beyond,
  title={Beyond Decorrelation: An Integration Dynamics Framework (IDF) for Neural Network Learning},
  author={Hussein, Mohamed Ahmed and Mohammed, ElSayed A.},
  booktitle={IEEE-ICCA},
  year={2026},
  note={Accepted for presentation; publication pending}
}
```

## 15. Authors

**Mohamed Ahmed Hussein**

**ElSayed A. Mohammed**

Higher Institute of Computer and Information Technology  
El Shorouk Academy, Cairo, Egypt

## 16. License

The software license will be specified following author approval.

## 17. Research Integrity

This repository is intended to preserve the original experimental records and distinguish historical results from corrected validation experiments.

The reported findings are conditional on the evaluated experimental settings and measurement procedures.

No claim of causal neural integration or universal representation dynamics is made.
