#!/usr/bin/env python3
"""Correct W4 correlation summary CIs from the existing seed-level CSV; no retraining.
Fisher-z transform each independent run correlation, construct a t CI on mean z
across runs, and back-transform. This is exploratory with only five runs.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

METRICS=['raw_r','linear_detrended_r','quadratic_detrended_r','first_difference_r']
GROUP=['dataset','architecture','tc_measure','outcome','method']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed-level',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.seed_level)
    needed=set(GROUP+['seed']+METRICS)
    if not needed.issubset(df):raise ValueError(f'Missing columns: {needed-set(df.columns)}')
    if df.duplicated(GROUP+['seed']).any():raise ValueError('Duplicate group/seed rows')
    records=[]
    for keys,g in df.groupby(GROUP,sort=True):
        r=dict(zip(GROUP,keys));r['n_independent_runs']=len(g)
        for c in METRICS:
            v=g[c].to_numpy(dtype=float);v=v[np.isfinite(v)]
            r[c+'_positive_seeds']=int((v>0).sum())
            r[c+'_negative_seeds']=int((v<0).sum())
            r[c+'_n_valid']=len(v)
            if len(v)==0:
                r[c+'_mean']=r[c+'_ci_low']=r[c+'_ci_high']=np.nan
                r[c+'_arithmetic_mean']=np.nan
                continue
            r[c+'_arithmetic_mean']=float(np.mean(v))
            # Clip only to make atanh finite if a computed r is exactly ±1.
            # This is NOT clipping CI endpoints.
            z=np.arctanh(np.clip(v,-1+1e-12,1-1e-12))
            zm=float(np.mean(z));r[c+'_mean']=float(np.tanh(zm))
            if len(z)<2:
                r[c+'_ci_low']=r[c+'_ci_high']=np.nan
            else:
                half=float(t.ppf(.975,len(z)-1)*np.std(z,ddof=1)/np.sqrt(len(z)))
                r[c+'_ci_low']=float(np.tanh(zm-half))
                r[c+'_ci_high']=float(np.tanh(zm+half))
        records.append(r)
    summary=pd.DataFrame(records)
    summary.to_csv(out/'w4_group_summary_corrected.csv',index=False)
    bad=sum(((summary[c+'_ci_low'] < -1)|(summary[c+'_ci_high'] > 1)).sum() for c in METRICS)
    assert bad==0
    focus=summary[(summary.tc_measure=='tc_final')&(summary.outcome=='accuracy')&(summary.method=='pearson')]
    lines=['# W4 — Corrected correlation intervals','',
      '## Scope and correction',
      '- Source: existing seed-level W4 correlations; no model retraining and no recalculation of individual-run correlations.',
      '- Each correlation is transformed with Fisher z = atanh(r); a t interval is formed across independent training runs on the z scale and back-transformed with tanh.',
      '- The `_mean` columns are now Fisher-z aggregated correlations, **not arithmetic means**. The old arithmetic means are retained in `_arithmetic_mean` columns.',
      '- Fisher z is used as a bounded-scale summary, **not** as a guarantee of valid 95% coverage with only five training seeds.',
      '- Runs may share data-generation seeds, and within-run epoch dependence remains. CIs are exploratory.',
      '- First-difference correlations and detrended correlations can be affected by temporal autocorrelation and ceiling effects.',
      '- No significance claims or causal inference are drawn from the corrected intervals.','',
      '## Final-block TC versus accuracy: Pearson, Fisher-z aggregate','',
      '| Task | Architecture | Raw r | Quadratic detrended r | First-difference r | First-difference 95% CI |',
      '|---|---|---:|---:|---:|---|']
    for _,r in focus.sort_values(['dataset','architecture']).iterrows():
        lines.append(f"| {r.dataset} | {r.architecture} | {r.raw_r_mean:+.3f} | {r.quadratic_detrended_r_mean:+.3f} | {r.first_difference_r_mean:+.3f} | [{r.first_difference_r_ci_low:+.3f}, {r.first_difference_r_ci_high:+.3f}] |")
    lines += ['', '## Scientific conclusion',
      'Strong raw accuracy–Gaussian TC correlations were attenuated under detrending and first differences. This sensitivity to shared training-time trends weakens the original association-based interpretation. No independent or causal role of TC in learning performance is established.',
      '', '## Closure',
      'W4 — Addressed with temporal-trend and statistical-reporting limitations. Do not reopen estimator calibration or architecture experiments on this basis.']
    (out/'W4_CLOSURE_CORRECTED.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Rows: {len(summary)}; invalid CI endpoints: {bad}; output: {out}')
    print(focus[['dataset','architecture','raw_r_mean','quadratic_detrended_r_mean','first_difference_r_mean','first_difference_r_ci_low','first_difference_r_ci_high']].to_string(index=False))

if __name__=='__main__':main()
