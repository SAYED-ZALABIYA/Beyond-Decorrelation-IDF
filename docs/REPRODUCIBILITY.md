# Reproduction instructions

Recorded environment: Windows 11, Python 3.14.0, PyTorch 2.12.1+cpu. Exact recorded dependencies are in `configs/w9_pip_freeze.txt` (UTF-16). From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python reproduce/generate_idf_figures.py --data-dir results --output reproduced/figures
```

Historical training (optional, not leakage-free):

```powershell
python src/historical/run_experiments.py --output reproduced/historical/pilot_expanded_results.csv
```

Corrected W9 training: from `src/w9`, run `python w9_d2.py --output ../../reproduced/w9`. See its original README for D1 and D2 details. W1/W2 and other audit scripts are preserved; their imports and working-directory assumptions must be checked before rerunning. No end-to-end training validation has been performed for this release candidate. No cross-platform numerical identity is promised.
