#!/usr/bin/env python3
"""W5: audit original controls without retraining; no memorization claim."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(a.input)
 keys=['dataset','architecture','control','seed']
 assert not df.duplicated(keys+['epoch']).any(), 'Duplicate run/epoch rows'
 first=df.sort_values('epoch').groupby(keys,as_index=False).first()
 last=df.sort_values('epoch').groupby(keys,as_index=False).last()
 d=last.merge(first[keys+['tc_sum','epoch']].rename(columns={'tc_sum':'tc_start','epoch':'epoch_start'}),on=keys,validate='one_to_one')
 d['tc_delta']=d.tc_sum-d.tc_start
 d['final_tc']=d.tc_sum
 d['final_rep_tc']=np.where(d.architecture.eq('mlp'),d.tc_block_2,d.tc_block_3)
 f=df.sort_values('epoch').groupby(keys,as_index=False).first()
 d=d.merge(f[keys+['tc_block_2','tc_block_3']].rename(columns={'tc_block_2':'initial_block2','tc_block_3':'initial_block3'}),on=keys,validate='one_to_one')
 d['final_rep_delta']=d.final_rep_tc-np.where(d.architecture.eq('mlp'),d.initial_block2,d.initial_block3)
 d.to_csv(out/'w5_control_run_level.csv',index=False)
 summary=d.groupby(['dataset','architecture','control'],as_index=False).agg(n=('seed','size'),test_accuracy_mean=('accuracy','mean'),test_accuracy_sd=('accuracy','std'),test_loss_mean=('loss','mean'),final_tc_mean=('final_tc','mean'),tc_delta_mean=('tc_delta','mean'),final_rep_tc_mean=('final_rep_tc','mean'),final_rep_delta_mean=('final_rep_delta','mean'))
 summary.to_csv(out/'w5_control_summary.csv',index=False)
 records=[]
 for (task,arch),g in d.groupby(['dataset','architecture']):
  base=g[g.control=='normal'].set_index('seed')
  for control in ['frozen_features','random_labels','untrained']:
   ctrl=g[g.control==control].set_index('seed')
   seeds=base.index.intersection(ctrl.index)
   for metric in ['accuracy','final_rep_tc','final_tc']:
    dif=(base.loc[seeds,metric]-ctrl.loc[seeds,metric]).astype(float).dropna()
    n=len(dif);mean=float(dif.mean());sd=float(dif.std(ddof=1)) if n>1 else float('nan')
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else float('nan')
    records.append(dict(dataset=task,architecture=arch,comparison='normal_minus_'+control,metric=metric,n=n,mean_difference=mean,ci95_low=mean-half,ci95_high=mean+half,ci_type='exploratory_paired_t'))
 pd.DataFrame(records).to_csv(out/'w5_paired_control_differences.csv',index=False)
 with open(out/'W5_PRELIMINARY.md','w',encoding='utf8') as h:
  h.write('# W5 preliminary controls audit\n\nOriginal experiment controls; no new training.\n\n')
  h.write('**Critical limitation:** random-label runs report test accuracy against true test labels, not training accuracy against shuffled labels. Memorization cannot be assessed from this CSV.\n\n')
  h.write('**Untrained:** single epoch 0. Frozen features: 40 epochs, feature extractor frozen; TC is computed on test activations. Delta for frozen control uses epoch 1 as start, not untrained epoch 0.\n\n')
  h.write('**Comparisons:** paired by seed ID; shared seed labels are not proof of full experimental pairing. t intervals are descriptive with n=5.\n\n')
  h.write('**TC:** compare final-representation TC within architecture; do not compare summed TC across MLP/RNN.\n\n')
  h.write('**Next:** verify code and existing checkpoints for train accuracy under randomized labels; if unavailable, report limitation rather than claim memorization.\n')
 print('Saved',out,'runs',len(d),'summary rows',len(summary))
if __name__=='__main__':main()
