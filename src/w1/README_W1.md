# W1 Gaussian TC validation — independent rerun

Copy `w1_validate.py` into the existing repository `src/` folder (alongside the existing `train.py`, `models.py`, `metrics.py`, `datasets.py`). **Do not overwrite the original files.**

Run from the repository root:

```powershell
python src/w1_validate.py --datasets xor --architectures mlp --seeds 0 --epochs 2 --shuffles 5 --output results/w1_smoke
```

Then run all normal-training task/architecture/seed combinations:

```powershell
python src/w1_validate.py --datasets xor moons spiral --architectures mlp rnn --seeds 0 1 2 3 4 --epochs 40 --shuffles 20 --output results/w1_full
```

Outputs: initial/final hidden activations (`.npz`), `w1_diagnostics.csv`, and `environment.json`.

Diagnostics include per-block Gaussian TC under ridges 1e-6, 1e-4, 1e-2; independently column-shuffled null distributions; eigenvalues of **unregularized sample covariance of z-scored activations**, effective rank, participation ratio, and saturation fraction.

**Interpretation cautions:** This is a fresh rerun, not extraction of original CSV activations. It runs *normal* training only. CPU is used deliberately; it may not reproduce GPU training bit-for-bit. The current TC implementation uses `zscore` with a `1e-6` denominator offset, so the unregularized covariance diagonal may be slightly below one. Null values are finite-sample baselines, not proof of a calibrated statistical test. Eigenvalues and effective rank are not independent validation of TC; compare their trajectories with TC. Non-Gaussian estimators and matched-architecture controls remain separate work.
