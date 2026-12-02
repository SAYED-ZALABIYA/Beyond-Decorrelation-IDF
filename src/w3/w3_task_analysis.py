"""W3 descriptive task diagnostics and performance/TC summaries. No network training.
Run from project root with src/datasets.py importable (or --datasets-py path).
"""
import argparse, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import accuracy_score

def ci95(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<2:return (np.nan,np.nan)
    m=x.mean(); e=student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return m-e,m+e

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--w2-final',required=True)
    ap.add_argument('--w2-trajectories',help='Original W2 block trajectories; needed for loss')
    ap.add_argument('--w2-config',help='Original W2 config json; strongly recommended')
    ap.add_argument('--datasets-dir',default='src')
    ap.add_argument('--n-samples',type=int,default=1024)
    ap.add_argument('--data-noise',type=float,default=0.1)
    ap.add_argument('--train-ratio',type=float,default=.8)
    ap.add_argument('--output',default='results/w3')
    args=ap.parse_args(); out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    cfg={}
    if args.w2_config:
        cfg=json.loads(Path(args.w2_config).read_text())
        for k in ('n_samples','data_noise'):
            if k in cfg:setattr(args,k,cfg[k])
    sys.path.insert(0,str(Path(args.datasets_dir).resolve()))
    from datasets import DatasetConfig,load_dataset
    final=pd.read_csv(args.w2_final)
    keys=['dataset','seed','variant']
    assert not final.duplicated(keys).any(),'Duplicate run keys'
    geom=[]
    for dataset in sorted(final.dataset.unique()):
      for seed in sorted(final.loc[final.dataset==dataset,'seed'].unique()):
        xtr,ytr,xte,yte=load_dataset(DatasetConfig(dataset=dataset,n_samples=args.n_samples,noise=args.data_noise,seed=int(seed),train_ratio=args.train_ratio))
        a=xtr.numpy(); b=xte.numpy(); y=ytr.numpy(); yt=yte.numpy()
        # Report centroid distance in input units and normalized by pooled within-class RMS radius.
        means=[a[y==z].mean(axis=0) for z in (0,1)]
        dist=float(np.linalg.norm(means[0]-means[1]))
        pooled=np.sqrt(np.mean([np.mean(np.sum((a[y==z]-means[z])**2,axis=1)) for z in (0,1)]))
        nn=NearestNeighbors(n_neighbors=11).fit(a)
        _,inds=nn.kneighbors(b)
        row={'dataset':dataset,'seed':int(seed),'n_train':len(a),'n_test':len(b),'centroid_distance':dist,'centroid_separation_scaled':dist/max(pooled,1e-12)}
        for k in (5,10):row[f'local_label_agreement_k{k}']=float(np.mean(y[inds[:,:k]]==yt[:,None]))
        linear=LogisticRegression(max_iter=2000,random_state=0).fit(a,y)
        row['linear_probe_train_accuracy']=accuracy_score(y,linear.predict(a))
        row['linear_probe_test_accuracy']=accuracy_score(yt,linear.predict(b))
        for k in (5,10):
            knn=KNeighborsClassifier(n_neighbors=k).fit(a,y)
            row[f'knn_test_accuracy_k{k}']=accuracy_score(yt,knn.predict(b))
        geom.append(row)
    pd.DataFrame(geom).to_csv(out/'w3_task_geometry.csv',index=False)
    if args.w2_trajectories:
        tr=pd.read_csv(args.w2_trajectories)
        required=set(keys+['epoch','is_final','train_loss','test_loss'])
        if not required.issubset(tr):raise ValueError('W2 trajectories missing required columns: '+str(required-set(tr)))
        tr=tr[tr.is_final==1].sort_values('epoch').drop_duplicates(keys,keep='last')
        final=final.merge(tr[keys+['train_loss','test_loss']],on=keys,validate='one_to_one')
    else:
        final['train_loss']=np.nan;final['test_loss']=np.nan
        print('WARNING: W2 trajectories not supplied. Loss values left blank; do not infer from accuracy.')
    perf=final.groupby(['dataset','variant'],as_index=False).agg(n=('seed','size'),parameters=('params','first'),train_accuracy_mean=('train_accuracy','mean'),train_accuracy_sd=('train_accuracy','std'),test_accuracy_mean=('test_accuracy','mean'),test_accuracy_sd=('test_accuracy','std'),train_loss_mean=('train_loss','mean'),train_loss_sd=('train_loss','std'),test_loss_mean=('test_loss','mean'),test_loss_sd=('test_loss','std'))
    perf.to_csv(out/'w3_performance_summary.csv',index=False)
    rows=[]
    for (ds,var),g in final.groupby(['dataset','variant']):
        lo,hi=ci95(g.delta_final_tc)
        row={'dataset':ds,'variant':var,'n_seeds':len(g),'delta_final_tc_mean':g.delta_final_tc.mean(),'delta_final_tc_sd':g.delta_final_tc.std(ddof=1),'delta_final_tc_ci95_low':lo,'delta_final_tc_ci95_high':hi,'positive_seeds':int((g.delta_final_tc>0).sum()),'test_accuracy_mean':g.test_accuracy.mean(),'test_accuracy_sd':g.test_accuracy.std(ddof=1),'train_accuracy_mean':g.train_accuracy.mean(),'test_loss_mean':g.test_loss.mean(),'train_loss_mean':g.train_loss.mean()}
        if g.test_accuracy.nunique()>1:
            row['spearman_delta_tc_test_accuracy_within_cell']=spearmanr(g.delta_final_tc,g.test_accuracy).statistic
        else:row['spearman_delta_tc_test_accuracy_within_cell']=np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'w3_tc_performance_analysis.csv',index=False)
    report=f'''# W3 — Descriptive task structure and performance audit\n\nStatus: exploratory, non-causal. Five training seeds and only three task identities.\n\n## Data provenance\n- W2 final input: `{args.w2_final}`\n- W2 trajectories: `{args.w2_trajectories or 'NOT PROVIDED: losses unavailable'}`\n- W2 config: `{args.w2_config or 'NOT PROVIDED: CLI/default settings used'}`\n- Samples: {args.n_samples}; data noise: {args.data_noise}; train ratio: {args.train_ratio}.\n\n## Measurement definitions\n- Class centroid separation: Euclidean distance between training-class centroids; scaled version divides by pooled within-class RMS radius.\n- Local label agreement: fraction of 5/10 nearest **training** neighbors agreeing with each test label.\n- Linear probe: logistic regression fitted to training features/labels and evaluated on test features/labels.\n- kNN: 5/10-neighbor classifier fitted to training set and evaluated on test set.\n- Gaussian TC: imported final-block epoch-40 minus epoch-0 values from W2; not recalculated.\n- 95% CIs: two-sided Student-t across five seeds, descriptive and not independent-task uncertainty.\n\n## Limitations\n- Task structure is not causally isolated; only three named task families.\n- The original `datasets.py` standardizes the full generated sample before splitting; this transductive input preprocessing should be disclosed.\n- The W2 script's `--data-noise` overrides dataset-specific generator defaults; settings must match the original W2 run.\n- Training seeds are not 75 independent task geometries; nested structure and shared data generation matter.\n- Accuracy is a post-training outcome; regression adjustment is not a causal control.\n- Near-ceiling accuracy can obscure differences in cross-entropy; losses are only available from original trajectories.\n- Correlations within cells have n=5 and are descriptive only.\n\n## Proposed reviewer response\nWe characterized the three synthetic tasks using class-centroid separation, local label agreement, linear-probe accuracy, and kNN classification accuracy. We summarized final-representation Gaussian TC changes by task and architecture, alongside training and test performance. These analyses contextualize task-specific trajectories but do not establish that geometric properties causally determine covariance-based dependence dynamics.\n\n## Closure criterion\nClose W3 after verifying the W2 configuration and supplying original W2 trajectories for loss values (or explicitly reporting their unavailability), checking all output tables, and updating the manuscript's Methodology, Results, and Limitations.\n'''
    (out/'W3_CLOSURE.md').write_text(report,encoding='utf-8')
    print('Wrote W3 outputs to',out.resolve())
if __name__=='__main__':main()
