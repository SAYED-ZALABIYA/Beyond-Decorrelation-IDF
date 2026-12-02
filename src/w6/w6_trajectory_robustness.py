import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def classify(g, col, stable, mono, window):
    g=g.sort_values('epoch'); x=g[col].to_numpy(dtype=float)
    x=pd.Series(x).rolling(window,center=True,min_periods=1).mean().to_numpy()
    a,b=x[0],x[-1]; delta=b-a
    pct=delta/max(abs(a),1e-12)
    d=np.diff(x); pos=np.mean(d>0); neg=np.mean(d<0)
    if abs(pct)<stable: label='Stable'
    elif pct>0 and pos>=mono: label='Monotonic Growth'
    elif pct<0 and neg>=mono: label='Monotonic Decay'
    else: label='Non-monotonic'
    return label,delta,pct,pos,neg,a,b

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',default='results/w6');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.input);df=df[df.control=='normal'].copy()
    keys=['dataset','architecture','seed']; rows=[]
    for key,g in df.groupby(keys):
        col='tc_block_2' if key[1]=='mlp' else 'tc_block_3'
        for metric in ['tc_sum',col]:
            for stable in [.025,.05,.10]:
                for mono in [.60,.70,.80]:
                    for win in [1,3,5]:
                        label,delta,pct,pos,neg,initial,final=classify(g,metric,stable,mono,win)
                        rows.append(dict(zip(keys,key),metric=metric,stable_threshold=stable,monotonic_fraction=mono,smoothing_window=win,pattern=label,delta_tc=delta,relative_change=pct,positive_fraction=pos,negative_fraction=neg,initial_tc=initial,final_tc=final,first_epoch=int(g.epoch.min()),last_epoch=int(g.epoch.max())))
    res=pd.DataFrame(rows);res.to_csv(out/'w6_sensitivity_grid.csv',index=False)
    base=res[(res.stable_threshold==.05)&(res.monotonic_fraction==.70)&(res.smoothing_window==3)].copy()
    base.to_csv(out/'w6_baseline_patterns.csv',index=False)
    ref=base[keys+['metric','pattern']].rename(columns={'pattern':'baseline_pattern'})
    m=res.merge(ref,on=keys+['metric']);m['agrees_with_baseline']=m.pattern==m.baseline_pattern
    stability=m.groupby(keys+['metric'],as_index=False).agg(agreement_rate=('agrees_with_baseline','mean'),distinct_patterns=('pattern','nunique'))
    stability.to_csv(out/'w6_robustness_by_seed.csv',index=False)
    summ=base.groupby(['dataset','architecture','metric','pattern'],as_index=False).size().rename(columns={'size':'n_seeds'})
    summ.to_csv(out/'w6_pattern_counts.csv',index=False)
    with open(out/'W6_CLOSURE_DRAFT.md','w',encoding='utf-8') as f:
        f.write('# W6 — Trajectory Classification Robustness (draft)\n\n')
        f.write('Original labels follow `pattern_analysis.py`: Stable if absolute smoothed endpoint change is <5%; otherwise monotonic growth/decay if at least 70% of successive smoothed differences have matching sign; otherwise Non-monotonic.\n\n')
        f.write('Sensitivity: stable thresholds 2.5/5/10%; monotonic fractions 60/70/80%; centered smoothing windows 1/3/5. Each run is the unit; grid settings are not independent experiments.\n\n')
        f.write('Data begin at epoch 1 (not epoch 0). Relative change is (last-first)/abs(first), whereas signed change in nats is last-first. These are not interchangeable. Smoothing changes endpoints because the rolling mean is centered.\n\n')
        f.write('`tc_sum` is comparable as a within-run trajectory but not in magnitude across architectures with different block counts; final-block TC is the preferred cross-architecture diagnostic.\n\n')
        f.write('Categories are descriptive and threshold-dependent; avoid calling the 70% rule mathematically monotonic.\n\n')
        f.write('## Baseline pattern counts\n\n```\n'+summ.to_string(index=False)+'\n```\n\n')
        f.write('## Stability\n\nMean fraction of grid configurations agreeing with the baseline by metric:\n\n```\n'+stability.groupby('metric').agreement_rate.agg(['mean','min','max']).to_string()+'\n```\n')
    print('Saved',out,'runs',len(df.groupby(keys)),'grid rows',len(res));print(stability.groupby('metric').agreement_rate.agg(['mean','min','max']))
if __name__=='__main__':main()
