"""W1-E1C: final covariance-matched Gaussian surrogate calibration.
Run: python src/w1_e1c_covariance_surrogates.py --input results/w1_full --output results/w1_e1c
Requires numpy pandas scipy. Does not retrain models or alter E1/E1B.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import digamma, gammaln
PAT = re.compile(r'^moons_rnn_seed(\d+)_epoch(0|40)\.npz$')

def kl_entropy(x, k):
    n, d = x.shape
    distances = cKDTree(x).query(x, k=k+1, workers=1)[0][:, -1]
    if np.any(distances <= 0):
        return float('nan')
    log_vol = (d/2)*np.log(np.pi)-gammaln(1+d/2)
    return float(digamma(n)-digamma(k)+log_vol+d*np.log(distances).mean())

def knn_tc(x, k):
    return float(sum(kl_entropy(x[:, [j]], k) for j in range(x.shape[1]))-kl_entropy(x, k))

def gaussian_tc(cov, ridge=0.0):
    c = cov + np.eye(cov.shape[0])*ridge
    sign, logdet = np.linalg.slogdet(c)
    if sign <= 0 or np.any(np.diag(c) <= 0):
        return float('nan')
    return float(0.5*(np.log(np.diag(c)).sum()-logdet))

def seed_rng(*v):
    return np.random.default_rng(np.random.SeedSequence([int(x) for x in v]))

def prepare_snapshots(folder, epochs=(0,40)):
    out = {}
    for path in sorted(folder.glob('moons_rnn_seed*_epoch*.npz')):
        match = PAT.fullmatch(path.name)
        if not match: continue
        seed, epoch = map(int, match.groups())
        if epoch not in epochs: continue
        with np.load(path, allow_pickle=False) as f:
            blocks = {}
            for name in f.files:
                a = np.asarray(f[name], dtype=np.float64)
                if a.ndim != 2 or not np.isfinite(a).all():
                    raise ValueError(f'Invalid activation {path.name}/{name}')
                block = int(name.rsplit('_', 1)[-1])
                x = (a-a.mean(axis=0))/(a.std(axis=0)+1e-6)  # EXACT E1 convention
                cov = np.cov(x, rowvar=False, ddof=1)
                eig, vec = np.linalg.eigh(cov)
                tol = max(1., float(np.max(np.abs(eig))))*1e-10
                if np.min(eig) < -tol:
                    raise ValueError(f'Non-PSD covariance {path.name}/{name}: {eig.min()}')
                eig_clipped = np.maximum(eig, 0.0)  # roundoff only, no artificial ridge
                cov_psd = (vec*eig_clipped)@vec.T
                factor = vec*np.sqrt(eig_clipped)
                blocks[block] = (x, cov_psd, factor, float(np.min(eig)), int((eig < tol).sum()))
            out[(seed,epoch)] = blocks
    if not out: raise ValueError('No moons_rnn_seed{0..}_epoch{0,40}.npz found')
    seeds = sorted(set(s for s,e in out))
    for seed in seeds:
        if (seed,0) not in out or (seed,40) not in out:
            raise ValueError(f'Missing epoch 0 or 40 for seed {seed}')
        if set(out[seed,0]) != set(out[seed,40]):
            raise ValueError(f'Block mismatch for seed {seed}')
    return out, seeds

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', default='results/w1_full')
    ap.add_argument('--output', default='results/w1_e1c')
    ap.add_argument('--noise', nargs='+', type=float, default=[0.01,0.05,0.10])
    ap.add_argument('--k', nargs='+', type=int, default=[3,5,10])
    ap.add_argument('--repeats', type=int, default=30)
    ap.add_argument('--seed', type=int, default=20261114)
    args = ap.parse_args()
    if args.repeats < 2 or any(x<=0 for x in args.noise) or any(k<1 for k in args.k):
        ap.error('repeats >= 2, positive noise, and k >= 1 are required')
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    snapshots, seeds = prepare_snapshots(Path(args.input))
    rows = []
    for seed in seeds:
        for block in sorted(snapshots[seed,0]):
            for noise_i, noise in enumerate(args.noise):
                for rep in range(args.repeats):
                    for epoch in (0,40):
                        x,cov,factor,min_eig,nzero = snapshots[seed,epoch][block]
                        n,d = x.shape
                        if n <= max(args.k): raise ValueError(f'n={n} too small for k={max(args.k)}')
                        rng = seed_rng(args.seed, seed, block, noise_i, rep, epoch)
                        # Independent measurement noise for real and surrogate, equal distribution.
                        real = x + rng.normal(0,noise,size=x.shape)
                        surrogate = rng.normal(size=x.shape)@factor.T + rng.normal(0,noise,size=x.shape)
                        # Theoretical Gaussian TC of covariance-matched NOISY distribution.
                        cov_noisy = cov + (noise**2)*np.eye(d)
                        truth = gaussian_tc(cov_noisy)
                        for kind, data in [('real',real),('surrogate',surrogate)]:
                            emp_cov = np.cov(data,rowvar=False,ddof=1)
                            for k in args.k:
                                rows.append(dict(dataset='moons',architecture='rnn',seed=seed,block=block,
                                    epoch=epoch,n=n,d=d,noise_sd=noise,k=k,repeat=rep,kind=kind,
                                    knn_tc=knn_tc(data,k),gaussian_tc_empirical=gaussian_tc(emp_cov,1e-6),
                                    gaussian_tc_theoretical=truth,min_cov_eigenvalue=min_eig,
                                    near_zero_eigenvalues=nzero))
            print(f'Completed seed={seed} block={block}',flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(output/'w1_e1c_raw.csv',index=False)
    keys = ['seed','block','noise_sd','k','repeat','kind']
    a = raw.loc[raw.epoch==0,keys+['knn_tc','gaussian_tc_empirical','gaussian_tc_theoretical']]
    b = raw.loc[raw.epoch==40,keys+['knn_tc','gaussian_tc_empirical','gaussian_tc_theoretical']]
    paired = a.merge(b,on=keys,suffixes=('_0','_40'),validate='one_to_one')
    for name in ['knn_tc','gaussian_tc_empirical','gaussian_tc_theoretical']:
        paired['delta_'+name] = paired[name+'_40']-paired[name+'_0']
    paired.to_csv(output/'w1_e1c_block_deltas.csv',index=False)
    # Sum blocks within run for each repeat; paired surrogate draw includes BOTH epochs.
    sums = paired.groupby(['seed','noise_sd','k','repeat','kind'],as_index=False)[
        ['delta_knn_tc','delta_gaussian_tc_empirical','delta_gaussian_tc_theoretical']].sum()
    wide = sums.pivot(index=['seed','noise_sd','k','repeat'],columns='kind',values='delta_knn_tc').reset_index()
    wide['real_minus_surrogate'] = wide['real']-wide['surrogate']
    wide.to_csv(output/'w1_e1c_run_deltas.csv',index=False)
    # Surrogate empirical null for direct real-vs-surrogate contrast, CONDITIONAL on observed covariance.
    # A single real observed dataset gets repeated measurement noise; aggregate real noise draws first.
    seedrows = []
    for (seed,noise,k),g in wide.groupby(['seed','noise_sd','k']):
        real_mean = float(g.real.mean()); sur = g.surrogate.to_numpy()
        seedrows.append(dict(seed=seed,noise_sd=noise,k=k,n_repeats=len(g),
            real_delta_mean=real_mean,surrogate_delta_mean=float(sur.mean()),
            surrogate_delta_sd=float(sur.std(ddof=1)),
            difference=real_mean-float(sur.mean()),
            surrogate_q025=float(np.quantile(sur,.025)),surrogate_q975=float(np.quantile(sur,.975)),
            surrogate_percentile=float(np.mean(sur<=real_mean)),
            surrogate_two_sided_tail=float(min(1.,2*min((1+np.sum(sur<=real_mean))/(len(sur)+1),
                                                        (1+np.sum(sur>=real_mean))/(len(sur)+1))))))
    seed_df = pd.DataFrame(seedrows)
    seed_df.to_csv(output/'w1_e1c_seed_level.csv',index=False)
    summary=[]; boot_rng=np.random.default_rng(args.seed+77)
    for (noise,k),g in seed_df.groupby(['noise_sd','k']):
        vals=g.difference.to_numpy()
        boots=boot_rng.choice(vals,size=(10000,len(vals)),replace=True).mean(axis=1)
        summary.append(dict(noise_sd=noise,k=k,n_seeds=len(vals),
            mean_real_delta=float(g.real_delta_mean.mean()),
            mean_surrogate_delta=float(g.surrogate_delta_mean.mean()),
            mean_real_minus_surrogate=float(vals.mean()),
            difference_ci_low=float(np.quantile(boots,.025)),
            difference_ci_high=float(np.quantile(boots,.975)),
            positive_real_seeds=int((g.real_delta_mean>0).sum()),
            positive_surrogate_mean_seeds=int((g.surrogate_delta_mean>0).sum()),
            mean_surrogate_percentile=float(g.surrogate_percentile.mean())))
    pd.DataFrame(summary).to_csv(output/'w1_e1c_summary.csv',index=False)
    (output/'settings.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    (output/'W1_E1C_README.md').write_text('''# W1-E1C: Final covariance-matched Gaussian surrogate calibration\n\n- Scope: Two Moons/RNN, epoch 0 vs 40, per seed and per hidden block. No retraining.\n- Activations are standardized **separately at each snapshot** using `(x-mean)/(std+1e-6)` exactly as in E1.\n- Each surrogate is a new multivariate Gaussian sample with covariance equal to the corresponding standardized real snapshot's sample covariance; NOT pooled across epochs. Sample size and feature dimension match.\n- Eigenvalues below zero due to roundoff are clipped to zero; materially negative eigenvalues trigger an error. No ridge is used to draw surrogates. Independent Gaussian measurement noise is added to BOTH real and surrogate after standardization.\n- `gaussian_tc_theoretical` is the analytical Gaussian TC of the **noise-regularized** surrogate covariance, `C + noise_sd**2 I`. `gaussian_tc_empirical` is sample plug-in Gaussian TC with ridge 1e-6.\n- KNN estimator is the same Euclidean KL entropy-sum estimator used in E1. The KNN delta can be biased and may be negative.\n- `w1_e1c_run_deltas.csv`: real and surrogate epoch-40 minus epoch-0 KNN TC, summed across blocks, per seed and measurement-noise repeat.\n- `w1_e1c_seed_level.csv`: per-seed direct real-vs-surrogate comparison and Monte Carlo surrogate percentile. Surrogate tails are **descriptive**, not calibrated hypothesis tests: the covariance is estimated from the same real data, and real measurement-noise repeats are not independent training runs.\n- `w1_e1c_summary.csv`: equal-weight average across independent training seeds; bootstrap resamples **seeds only**. With five seeds, intervals are exploratory.\n- The surrogate reproducing a negative KNN delta shows that covariance geometry + estimator bias can generate the sign; it does NOT establish that this is the entire mechanism in real data.\n- A mismatch does NOT automatically establish higher-order/non-Gaussian dependence. Different noise scales define different target distributions.\n- This is the **last W1 estimator calibration** by design. Proceed to E2 and close W1 with explicitly limited claims regardless of sign.\n''',encoding='utf-8')
    print('DONE:',output,'snapshots:',len(snapshots),'raw rows:',len(raw))

if __name__=='__main__': main()
