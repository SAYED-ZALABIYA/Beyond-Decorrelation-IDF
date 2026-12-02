"""W1-E1B: synthetic calibration of the EXACT KL entropy-sum estimator used in W1-E1.
Run: python src/w1_e1b_validate.py --output results/w1_e1b
Dependencies: numpy pandas scipy
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import digamma, gammaln
from scipy.spatial import cKDTree


def kl_entropy(x, k):
    n, d = x.shape
    distances = cKDTree(x).query(x, k=k+1, workers=1)[0][:, -1]
    if np.any(distances <= 0):
        return np.nan
    log_volume = d/2 * np.log(np.pi) - gammaln(1+d/2)
    return float(digamma(n)-digamma(k)+log_volume+d*np.log(distances).mean())


def knn_tc(x, k):
    joint = kl_entropy(x, k)
    return float(sum(kl_entropy(x[:, [j]], k) for j in range(x.shape[1])) - joint)


def true_gaussian_tc(cov):
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError('Non-positive-definite covariance')
    return float(0.5*(np.log(np.diag(cov)).sum()-logdet))


def covariance(case, d):
    if case == 'independent':
        return np.eye(d)
    if case == 'equicorr_03':
        return .7*np.eye(d)+.3*np.ones((d,d))
    if case == 'equicorr_07':
        return .3*np.eye(d)+.7*np.ones((d,d))
    if case == 'rank2_noisy':
        # Two-dimensional Gaussian latent factor; unit diagonal, singular before measurement noise.
        angles = np.linspace(0, 2*np.pi, d, endpoint=False)
        loadings = np.column_stack((np.cos(angles), np.sin(angles)))
        return loadings@loadings.T
    raise ValueError(case)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='results/w1_e1b')
    p.add_argument('--sizes', type=int, nargs='+', default=[100,205,500,1000])
    p.add_argument('--noise', type=float, nargs='+', default=[.01,.05,.1,.2,.5])
    p.add_argument('--k', type=int, nargs='+', default=[3,5,10,20])
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--seed', type=int, default=20261114)
    args = p.parse_args()
    if min(args.sizes) <= max(args.k) or min(args.noise) <= 0 or args.repeats < 2:
        p.error('sizes must exceed k; noise must be positive; repeats >=2')
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    cases = ['independent','equicorr_03','equicorr_07','rank2_noisy']
    rows = []
    for d in [2,8]:
        for ci, case in enumerate(cases):
            cov = covariance(case,d)
            eig = np.linalg.eigvalsh(cov)
            # Generate exactly the W1-E1 pipeline: standardize EACH clean snapshot, then add noise.
            # For finite n, sample standardization changes covariance and analytic truth slightly.
            # Report analytic population reference for standardized source + independent measurement noise.
            for n in args.sizes:
                for rep in range(args.repeats):
                    rng = np.random.default_rng(np.random.SeedSequence([args.seed,d,ci,n,rep]))
                    latent = rng.normal(size=(n,d)) @ (np.linalg.eigh(cov)[1] * np.sqrt(np.maximum(eig,0))).T
                    x = (latent-latent.mean(0))/(latent.std(0)+1e-6)
                    for noise in args.noise:
                        noisy = x+rng.normal(0,noise,size=x.shape)
                        truth = true_gaussian_tc(cov+noise**2*np.eye(d))
                        for k in args.k:
                            estimate = knn_tc(noisy,k)
                            rows.append(dict(case=case,dimension=d,n=n,repeat=rep,noise_sd=noise,k=k,
                                             true_tc_nats=truth,estimate_tc_nats=estimate,
                                             error_nats=estimate-truth,
                                             min_population_eigenvalue=float(eig.min())))
                print('DONE',case,'d=',d,'n=',n,flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(out/'w1_e1b_raw.csv',index=False)
    summary = raw.groupby(['case','dimension','n','noise_sd','k'],as_index=False).agg(
        true_tc_nats=('true_tc_nats','first'), mean_estimate=('estimate_tc_nats','mean'),
        sd_estimate=('estimate_tc_nats','std'), bias=('error_nats','mean'),
        mae=('error_nats',lambda s: float(np.abs(s).mean())),
        negative_fraction=('estimate_tc_nats',lambda s: float((s<0).mean())),
        repetitions=('repeat','count'))
    summary['rmse'] = raw.groupby(['case','dimension','n','noise_sd','k'])['error_nats'].apply(lambda s:float(np.sqrt(np.mean(s**2)))).to_numpy()
    summary.to_csv(out/'w1_e1b_summary.csv',index=False)
    # Matched configurations: how large is calibration bias relative to observed W1-E1 delta?
    summary.loc[(summary.dimension==8)&(summary.n==205)].to_csv(out/'w1_e1b_matched_8d_205.csv',index=False)
    (out/'settings.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    (out/'README.md').write_text('''# W1-E1B — synthetic estimator calibration\n\n- This copies the KL kNN entropy-sum formula from W1-E1 without clipping negative TC estimates.\n- Synthetic cases: independent Gaussian (TC=0); equicorrelated Gaussian rho=0.3 and rho=0.7 (known TC); rank-2 Gaussian latent factor plus positive Gaussian measurement noise (known TC after noise).\n- Synthetic samples are standardized **per replicate before noise**, matching W1-E1. Analytical truth uses population-standardized Gaussian covariance plus noise; finite-sample standardization means the truth is approximate for each realized sample.\n- All results in nats. Bias/MAE/RMSE are Monte Carlo diagnostics; repetitions are synthetic replicates, NOT independent neural network training seeds.\n- Evaluate the 8D, n=205 results, especially bias vs known TC, sign, k/noise sensitivity, and convergence with n.\n- Calibration on Gaussian families does NOT validate this estimator on curved, non-Gaussian neural manifolds. Disagreement with Gaussian TC may remain due to estimator bias or different target distributions.\n- No universal numerical threshold defines estimator success. Do not tune noise/k after viewing neural results without documenting the selection.\n''',encoding='utf-8')
    print('Saved',len(raw),'rows to',out)

if __name__ == '__main__':
    main()
