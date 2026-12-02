"""W1-E1: noise-regularized KNN entropy-sum multivariate TC diagnostic.
Requires numpy, scipy, pandas. Run from project root:
 python src/w1_e1_non_gaussian.py --input results/w1_full --output results/w1_e1
"""
import argparse, re, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import digamma, gammaln
from scipy.spatial import cKDTree

PAT=re.compile(r'^(xor|moons|spiral)_(mlp|rnn)_seed(\d+)_epoch(\d+)\.npz$')

def kl_entropy(x,k):
    # Kozachenko-Leonenko Euclidean kNN differential entropy, natural logs.
    n,d=x.shape
    tree=cKDTree(x)
    dist=tree.query(x,k=k+1,workers=1)[0][:,-1]
    if np.any(dist<=0): return np.nan
    log_volume=(d/2)*np.log(np.pi)-gammaln(1+d/2)
    return float(digamma(n)-digamma(k)+log_volume+d*np.log(dist).mean())

def knn_tc(x,k):
    joint=kl_entropy(x,k)
    if not np.isfinite(joint):return np.nan
    return float(sum(kl_entropy(x[:,[j]],k) for j in range(x.shape[1]))-joint)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',default='results/w1_e1')
    p.add_argument('--noise',type=float,nargs='+',default=[0.01,0.05,0.1,0.2,0.5])
    p.add_argument('--k',type=int,nargs='+',default=[3,5,10,20])
    p.add_argument('--repeats',type=int,default=10);p.add_argument('--seed',type=int,default=20261114)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    files=[(f,PAT.match(f.name)) for f in sorted(Path(args.input).glob('*.npz'))]
    files=[(f,m) for f,m in files if m]
    if not files:raise SystemExit('No matching .npz snapshots')
    rows=[]
    for f,m in files:
        dataset,arch,seed,epoch=m.groups();seed=int(seed);epoch=int(epoch)
        with np.load(f,allow_pickle=False) as z:
            for block_name in sorted(z.files):
                a=np.asarray(z[block_name],float)
                if a.ndim!=2 or a.shape[0]<=max(args.k)+1:raise ValueError(f'Invalid shape {f}: {a.shape}')
                # Standardization is frozen per snapshot; noise SD is in standardized-unit coordinates.
                x=(a-a.mean(0))/(a.std(0)+1e-6)
                block=int(block_name.split('_')[-1])
                for noise in args.noise:
                    for rep in range(args.repeats):
                        rng=np.random.default_rng(np.random.SeedSequence([args.seed,seed,epoch,block,rep,round(noise*1000000),{'xor':1,'moons':2,'spiral':3}[dataset],{'mlp':1,'rnn':2}[arch]]))
                        noisy=x+rng.normal(0,noise,x.shape)
                        for k in args.k:
                            rows.append(dict(dataset=dataset,architecture=arch,seed=seed,epoch=epoch,block=block,n=len(x),units=x.shape[1],noise_sd=noise,k=k,repeat=rep,knn_tc_nats=knn_tc(noisy,k)))
        print('Processed',f.name,flush=True)
    raw=pd.DataFrame(rows);raw.to_csv(out/'w1_e1_estimates.csv',index=False)
    # Pair before/after by seed/block/noise/k/repeat; avoid treating repeated noise as independent runs.
    keys=['dataset','architecture','seed','block','noise_sd','k','repeat']
    start=raw.loc[raw.epoch==0,keys+['knn_tc_nats']].rename(columns={'knn_tc_nats':'initial'})
    final=raw.loc[raw.epoch==raw.epoch.max(),keys+['knn_tc_nats']].rename(columns={'knn_tc_nats':'final'})
    paired=start.merge(final,on=keys,validate='one_to_one');paired['delta']=paired['final']-paired['initial']
    paired.to_csv(out/'w1_e1_paired_changes.csv',index=False)
    # Each seed is one independent unit. Average noise replicates and sum blocks per seed.
    seed_level=paired.groupby(['dataset','architecture','seed','noise_sd','k','block'],as_index=False)['delta'].mean()
    seed_level=seed_level.groupby(['dataset','architecture','seed','noise_sd','k'],as_index=False)['delta'].sum().rename(columns={'delta':'delta_sum_blocks'})
    seed_level.to_csv(out/'w1_e1_seed_level.csv',index=False)
    rng=np.random.default_rng(args.seed)
    summaries=[]
    for (ds,arch,noise,k),g in seed_level.groupby(['dataset','architecture','noise_sd','k']):
        v=g.delta_sum_blocks.to_numpy(); boot=np.mean(rng.choice(v,size=(5000,len(v)),replace=True),axis=1)
        summaries.append(dict(dataset=ds,architecture=arch,noise_sd=noise,k=k,n_seeds=len(v),mean_delta=float(v.mean()),sd_seed=float(v.std(ddof=1)),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),positive_seeds=int((v>0).sum()),negative_seeds=int((v<0).sum())))
    pd.DataFrame(summaries).to_csv(out/'w1_e1_summary.csv',index=False)
    (out/'W1_E1_README.md').write_text('''# W1-E1 interpretation\n\n- `knn_tc_nats` estimates the sum of univariate differential entropies minus joint differential entropy using the Euclidean Kozachenko-Leonenko estimator. Units: nats. This is a multivariate, non-Gaussian, noise-regularized estimator, NOT Gaussian TC.\n- Independent isotropic Gaussian measurement noise is added AFTER featurewise standardization; `noise_sd` is in standardized activation units. Every noise level defines a DIFFERENT target distribution.\n- `w1_e1_seed_level.csv` aggregates paired epoch-40 minus epoch-0 changes, averaging noise draws and summing blocks within each of five training seeds. Bootstrap intervals resample seeds, NOT noise repeats or blocks. Five seeds give imprecise intervals.\n- The KL entropy estimator in dimension 8 with n≈205 is severely affected by curse of dimensionality, manifold structure, and noise choice. The difference of entropy estimates can be biased; it can even be negative despite true TC >=0. Negative estimates are NOT clamped.\n- Agreement of sign across k/noise levels is supportive but does not establish causal or functional integration. Disagreement or estimator instability does not disprove dependence.\n- These snapshots are test-set activations and were not generated independently of model selection. Report as diagnostic, not confirmatory validation.\n''',encoding='utf-8')
    (out/'settings.json').write_text(json.dumps(vars(args),indent=2))
    print('DONE',out,'raw rows',len(raw),'paired rows',len(paired))
if __name__=='__main__':main()
