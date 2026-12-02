#!/usr/bin/env python3
"""W4 audit of original epoch-level Gaussian TC and accuracy trajectories.
Usage: python w4_correlation_audit.py --input pilot_expanded_results.csv --output results/w4
No retraining. No epoch-wise pseudo-replicated significance tests.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t

def corr(x,y,method='pearson'):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if len(x)<4 or np.std(x)<1e-12 or np.std(y)<1e-12:return np.nan
    return float((pearsonr if method=='pearson' else spearmanr)(x,y).statistic)

def detrend(x,epoch,degree):
    epoch=np.asarray(epoch,dtype=float); epoch=(epoch-epoch.mean())/(epoch.std()+1e-12)
    design=np.vander(epoch,degree+1,increasing=True)
    return np.asarray(x,dtype=float)-design@np.linalg.lstsq(design,np.asarray(x,dtype=float),rcond=None)[0]

def ci_mean(v):
    v=np.asarray(v,dtype=float);v=v[np.isfinite(v)];n=len(v)
    if n<2:return (float(np.mean(v)) if n else np.nan,np.nan,np.nan)
    mean=float(np.mean(v)); half=float(t.ppf(.975,n-1)*np.std(v,ddof=1)/np.sqrt(n))
    return mean,mean-half,mean+half

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.input)
    req={'dataset','architecture','control','seed','epoch','accuracy','loss','tc_sum','tc_block_2','tc_block_3'}
    assert req.issubset(df.columns),req-set(df.columns)
    normal=df[df.control=='normal'].copy()
    assert not normal.duplicated(['dataset','architecture','seed','epoch']).any()
    rows=[]
    for (ds,arch,seed),g in normal.groupby(['dataset','architecture','seed']):
        g=g.sort_values('epoch'); ep=g.epoch.to_numpy(); acc=g.accuracy.to_numpy(); loss=g.loss.to_numpy()
        for measure,tc in [('tc_sum',g.tc_sum.to_numpy()),('tc_final',g['tc_block_2' if arch=='mlp' else 'tc_block_3'].to_numpy())]:
            if len(g)!=40 or not np.all(np.diff(ep)==1):raise ValueError(f'Expected 40 consecutive epochs: {(ds,arch,seed)}')
            for outcome,yy in [('accuracy',acc),('loss',loss)]:
                for method in ('pearson','spearman'):
                    rows.append(dict(dataset=ds,architecture=arch,seed=seed,tc_measure=measure,outcome=outcome,method=method,
                        raw_r=corr(tc,yy,method),linear_detrended_r=corr(detrend(tc,ep,1),detrend(yy,ep,1),method),
                        quadratic_detrended_r=corr(detrend(tc,ep,2),detrend(yy,ep,2),method),
                        first_difference_r=corr(np.diff(tc),np.diff(yy),method),
                        delta_tc=float(tc[-1]-tc[0]),delta_accuracy=float(acc[-1]-acc[0]),
                        final_accuracy=float(acc[-1]),final_loss=float(loss[-1]),n_epochs=len(ep)))
    runs=pd.DataFrame(rows);runs.to_csv(out/'w4_seed_level_correlations.csv',index=False)
    cols=['raw_r','linear_detrended_r','quadratic_detrended_r','first_difference_r']
    summaries=[]
    for keys,g in runs.groupby(['dataset','architecture','tc_measure','outcome','method']):
        row=dict(zip(['dataset','architecture','tc_measure','outcome','method'],keys));row['n_independent_runs']=len(g)
        for c in cols:
            v=g[c].dropna(); mean,lo,hi=ci_mean(v);row[c+'_mean']=mean;row[c+'_ci_low']=lo;row[c+'_ci_high']=hi
            row[c+'_positive_seeds']=int((v>0).sum());row[c+'_negative_seeds']=int((v<0).sum())
        summaries.append(row)
    summ=pd.DataFrame(summaries);summ.to_csv(out/'w4_group_summary.csv',index=False)
    # Between-run endpoint associations: five independent seeds per task/architecture; descriptive only.
    endpoints=runs[(runs.method=='pearson')&(runs.outcome=='accuracy')].copy()
    between=[]
    for (ds,arch,measure),g in endpoints.groupby(['dataset','architecture','tc_measure']):
        between.append(dict(dataset=ds,architecture=arch,tc_measure=measure,n_seeds=len(g),
            spearman_delta_tc_vs_accuracy_gain=corr(g.delta_tc,g.delta_accuracy,'spearman'),
            spearman_delta_tc_vs_final_accuracy=corr(g.delta_tc,g.final_accuracy,'spearman')))
    pd.DataFrame(between).to_csv(out/'w4_between_seed_endpoints.csv',index=False)
    focus=summ[(summ.tc_measure=='tc_final')&(summ.outcome=='accuracy')&(summ.method=='pearson')]
    lines=['# W4 — Accuracy–TC Correlation Audit','',
        '## Scope','- Original normal-training trajectories: 3 datasets × 2 architectures × 5 seeds × 40 epochs.',
        '- Unit of replication: independent training seed/run (n=5 per dataset–architecture). Epochs are dependent repeated observations.',
        '- TC metrics: original `tc_sum` (not comparable in magnitude across different block counts) and final-block TC.',
        '- Raw, linearly detrended, quadratically detrended, and first-difference correlations; Pearson and Spearman; accuracy and loss.',
        '- Detrending is a sensitivity analysis, not proof of causal or independent association. Differencing can be noisy and autocorrelated.',
        '- 95% t intervals summarize variation across five seeds and are exploratory, not robust confirmatory intervals.',
        '- No epoch-wise p-values; no causal claims; no selection of favorable correlation definitions.','',
        '## Final-block TC versus accuracy: Pearson correlations (mean across 5 seeds)','',
        '| Dataset | Architecture | Raw r | Linear detrended r | Quadratic detrended r | First-difference r |','|---|---|---:|---:|---:|---:|']
    for _,r in focus.sort_values(['dataset','architecture']).iterrows():
        lines.append('| '+ ' | '.join([r.dataset,r.architecture]+[f'{r[c+"_mean"]:+.3f}' for c in cols])+' |')
    lines+=['','## Interpretation protocol',
        '1. Raw correlations alone cannot support a mechanistic accuracy–TC relationship because both series evolve with training time.',
        '2. If detrending/differencing attenuates or reverses correlations, report temporal-trend confounding explicitly.',
        '3. If a correlation persists, call it a within-run association, not evidence that TC causes performance improvements.',
        '4. Between-seed associations have n=5 and must not be treated as precise estimates.',
        '5. W2 has only epochs 0 and 40; it cannot substitute for the 40-epoch W4 time-series analysis.',
        '6. Accuracy/loss and TC are measured on test data in the original pilot; shared evaluation data and ceiling effects remain limitations.',
        '7. This audit uses the original pilot runs, not the W2 architecture-control retraining; label them separately in the paper.',
        '', '## Proposed paper language',
        'Epoch-wise correlations between Gaussian TC and predictive performance were re-examined at the independent-run level using detrended and first-difference sensitivity analyses. Because both variables evolve during optimization, raw temporal correlations were not interpreted as evidence of an independent or causal relationship. The reported correlations are descriptive and sensitive to trajectory specification; no causal contribution of TC to learning performance is established.',
        '', '## Closure', 'W4 can be closed as an audit of association claims once the full CSV summaries are reviewed and the paper figures/text updated.']
    (out/'W4_CLOSURE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Processed {len(normal)} epoch rows, {normal.groupby(["dataset","architecture","seed"]).ngroups} independent runs; output {out}')
    print(focus[['dataset','architecture']+[c+'_mean' for c in cols]].to_string(index=False))
if __name__=='__main__':main()
