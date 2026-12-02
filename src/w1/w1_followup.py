"""W1 follow-up: analyze saved activation snapshots without retraining.
Run: python src/w1_followup.py --input results/w1_full --output results/w1_followup
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np

RIDGES=(1e-6,1e-4,1e-2)
PAT=re.compile(r'^(xor|moons|spiral)_(mlp|rnn)_seed(\d+)_epoch(\d+)\.npz$')

def tc(a,ridge):
    a=np.asarray(a,dtype=np.float64)
    z=(a-a.mean(0))/(a.std(0)+1e-6)
    z-=z.mean(0)
    c=z.T@z/max(len(z)-1,1)
    c+=np.eye(c.shape[0])*ridge
    sign,ld=np.linalg.slogdet(c)
    return float(max(0,.5*(np.log(np.diag(c)).sum()-ld))) if sign>0 else np.nan

def metrics(a):
    a=np.asarray(a,dtype=np.float64)
    z=(a-a.mean(0))/(a.std(0)+1e-6)
    eig=np.maximum(np.linalg.eigvalsh(np.cov(z,rowvar=False)),0)
    p=eig[eig>0]/eig.sum() if eig.sum()>0 else np.array([])
    return dict(effective_rank=float(np.exp(-(p*np.log(p)).sum())) if len(p) else 0.,
                participation_ratio=float(eig.sum()**2/(eig@eig)) if eig@eig>0 else 0.,
                saturation=float(np.mean(np.abs(a)>.95)),
                min_eig=float(eig[0]),max_eig=float(eig[-1]),
                eig_below_1e6=int(np.sum(eig<1e-6)))

def dcor(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    dx=np.abs(x[:,None]-x[None,:]);dy=np.abs(y[:,None]-y[None,:])
    A=dx-dx.mean(0)[None,:]-dx.mean(1)[:,None]+dx.mean()
    B=dy-dy.mean(0)[None,:]-dy.mean(1)[:,None]+dy.mean()
    xy=np.mean(A*B);xx=np.mean(A*A);yy=np.mean(B*B)
    return float(np.sqrt(max(0,xy)/np.sqrt(xx*yy))) if xx>0 and yy>0 else 0.

def mean_pair_dcor(a,max_n,rng):
    if len(a)>max_n:a=a[rng.choice(len(a),max_n,replace=False)]
    pairs=[dcor(a[:,i],a[:,j]) for i in range(a.shape[1]) for j in range(i+1,a.shape[1])]
    return float(np.mean(pairs)) if pairs else np.nan

def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',default='results/w1_followup')
    p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--sample-sizes',nargs='+',type=int,default=[50,100,150,200])
    p.add_argument('--dcor-max-n',type=int,default=205)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    files=[(f,PAT.match(f.name)) for f in sorted(Path(args.input).glob('*.npz'))]
    files=[(f,m) for f,m in files if m]
    if not files:raise SystemExit('No matching activation NPZ files. Check --input directory.')
    subs=[];blocks=[];runs={};snapshots={}
    for file,m in files:
        dataset,arch,seed,epoch=m.groups();seed=int(seed);epoch=int(epoch)
        with np.load(file,allow_pickle=False) as z:
            for block_name in sorted(z.files):
                a=np.asarray(z[block_name],dtype=np.float64)
                block=int(block_name.split('_')[-1]);rng=np.random.default_rng(101+seed*100000+epoch*100+block)
                base=dict(dataset=dataset,architecture=arch,seed=seed,epoch=epoch,block=block,n=len(a))
                mm=metrics(a)
                dc=mean_pair_dcor(a,args.dcor_max_n,rng)
                blocks.append(dict(**base,**mm,mean_pair_distance_correlation=dc,**{f'tc_ridge_{r:g}':tc(a,r) for r in RIDGES}))
                snapshots[(dataset,arch,seed,epoch,block)]=dict(tc=tc(a,1e-6),dcor=dc,**mm)
                for n in args.sample_sizes:
                    if n>len(a):continue
                    for rep in range(args.repeats):
                        sub=a[rng.choice(len(a),n,replace=False)]
                        e=metrics(sub)
                        for ridge in RIDGES:
                            subs.append(dict(**base,sample_n=n,repeat=rep,ridge=ridge,tc=tc(sub,ridge),min_eig=e['min_eig'],eig_below_1e6=e['eig_below_1e6']))
        print('Processed',file.name,flush=True)
    changes=[]
    for (dataset,arch,seed,epoch,block),v in snapshots.items():
        if epoch!=0:continue
        others=[(e,w) for (d,a,s,e,b),w in snapshots.items() if (d,a,s,b)==(dataset,arch,seed,block) and e>0]
        if not others:continue
        end_epoch,end=max(others,key=lambda q:q[0]);row=dict(dataset=dataset,architecture=arch,seed=seed,block=block,final_epoch=end_epoch)
        for key in ['tc','dcor','effective_rank','participation_ratio','saturation']:
            row[f'delta_{key}']=end[key]-v[key]
            row[f'initial_{key}']=v[key];row[f'final_{key}']=end[key]
        changes.append(row)
    write_csv(out/'w1_sample_sensitivity.csv',subs)
    write_csv(out/'w1_block_diagnostics.csv',blocks)
    write_csv(out/'w1_block_changes.csv',changes)
    # Summaries: paired block changes, not independent epoch observations.
    summary=[]
    for dataset in ['xor','moons','spiral']:
      for arch in ['mlp','rnn']:
        grp=[r for r in changes if r['dataset']==dataset and r['architecture']==arch]
        if not grp:continue
        seeds=sorted(set(r['seed'] for r in grp))
        seed_means=[]
        for seed in seeds:
            rows=[r for r in grp if r['seed']==seed]
            seed_means.append([sum(r[f'delta_{k}'] for r in rows)/len(rows) for k in ['tc','dcor','effective_rank','participation_ratio','saturation']])
        mat=np.asarray(seed_means)
        summary.append(dict(dataset=dataset,architecture=arch,n_seeds=len(seeds),**{f'mean_seed_delta_{k}':float(mat[:,j].mean()) for j,k in enumerate(['tc','dcor','effective_rank','participation_ratio','saturation'])},**{f'sd_seed_delta_{k}':float(mat[:,j].std(ddof=1)) if len(seeds)>1 else np.nan for j,k in enumerate(['tc','dcor','effective_rank','participation_ratio','saturation'])}))
    write_csv(out/'w1_seed_summary.csv',summary)
    # Diagnostics are descriptive, not evidence of incremental predictive validity.
    (out/'W1_INTERPRETATION.md').write_text('''# W1 follow-up interpretation\n\n- `w1_sample_sensitivity.csv`: repeated subsampling WITHOUT replacement from the original saved test activations. Rows from repeats are NOT independent training runs. Compare median/intervals by sample size and ridge.\n- `w1_block_diagnostics.csv`: per-block Gaussian TC, effective rank, participation ratio, saturation, and mean pairwise distance correlation (a non-Gaussian dependence diagnostic, NOT a multivariate TC estimator).\n- `w1_block_changes.csv`: paired epoch-0 to final-epoch changes within each seed and block.\n- `w1_seed_summary.csv`: per-seed block-averaged changes. Block sums, rather than averages, are the original paper's metric; this summary is for directional diagnostic comparison.\n\n## Important limitations\n\n1. Pairwise distance correlation cannot establish multivariate non-Gaussian TC or detect all higher-order dependence. It is NOT a substitute for the reviewer's request for a non-Gaussian multivariate estimator.\n2. Rank metrics are derived from the same activations and can be mathematically linked to Gaussian TC. Correlation or difference alone does not establish incremental validity. That requires an independent outcome (e.g. held-out accuracy/generalization), matched training runs, and predictive tests with controls.\n3. The original test activations have ~205 observations, so subsampling cannot validate large-sample convergence. Additional held-out samples and/or more seeds may be required.\n4. The eigenspectrum is calculated on z-scored covariance with the same 1e-6 scaling offset as the original metric; ridge is added ONLY for TC.\n5. No retraining or changes to original models occur.\n''',encoding='utf-8')
    print('DONE:',out, 'snapshots=',len(files),'block rows=',len(blocks),'subsamples=',len(subs))
if __name__=='__main__':main()
