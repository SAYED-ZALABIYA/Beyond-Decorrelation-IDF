"""W1-E2 exploratory incremental prediction using 30 independent training runs.
Requires numpy pandas scikit-learn. Run:
 python src/w1_e2_incremental.py --diagnostics results/w1_full/w1_diagnostics.csv --output results/w1_e2
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

KEYS=['dataset','architecture','seed']
def prepare(path,ridge):
    d=pd.read_csv(path)
    d=d[np.isclose(d.ridge,ridge)].copy()
    if d.empty:raise ValueError('No rows for ridge')
    initial=d[d.epoch==0].groupby(KEYS).agg(baseline_accuracy=('test_accuracy','first'),baseline_loss=('test_loss','first')).reset_index()
    final=d[d.epoch==d.epoch.max()].groupby(KEYS).agg(
        final_accuracy=('test_accuracy','first'),final_loss=('test_loss','first'),
        tc=('tc','sum'),effective_rank=('effective_rank','mean'),pr=('participation_ratio','mean'),
        saturation=('saturation_fraction','mean')).reset_index()
    merged=initial.merge(final,on=KEYS,validate='one_to_one')
    merged['accuracy_gain']=merged.final_accuracy-merged.baseline_accuracy
    merged['task_arch']=merged.dataset+'__'+merged.architecture
    return merged

def evaluate(data,features,target,group_col,alpha):
    cat=['dataset','architecture']
    numeric=[f for f in features if f not in cat]
    pre=ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),
        ('cat',OneHotEncoder(handle_unknown='ignore'),cat)],remainder='drop')
    model=Pipeline([('pre',pre),('reg',Ridge(alpha=alpha))])
    groups=data[group_col].to_numpy()
    cv=GroupKFold(n_splits=len(np.unique(groups)))
    preds=np.empty(len(data));folds=np.empty(len(data),dtype=int)
    for i,(tr,te) in enumerate(cv.split(data,data[target],groups)):
        model.fit(data.iloc[tr][features],data.iloc[tr][target]);preds[te]=model.predict(data.iloc[te][features]);folds[te]=i
    return preds,folds

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--diagnostics',required=True);p.add_argument('--output',default='results/w1_e2')
    p.add_argument('--ridge',type=float,default=1e-6);p.add_argument('--alpha',type=float,default=10.)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    d=prepare(args.diagnostics,args.ridge)
    if len(d)!=30:print('WARNING expected 30 independent runs; found',len(d))
    d.to_csv(out/'w1_e2_run_features.csv',index=False)
    # Baseline rank/PR and saturation, initial accuracy/loss, dataset, architecture.
    base=['dataset','architecture','baseline_accuracy','baseline_loss','effective_rank','pr','saturation']
    full=base+['tc']
    rows=[];results=[]
    for target in ['final_accuracy','accuracy_gain']:
      for scheme in ['seed','task_arch']:
        pred0,fold0=evaluate(d,base,target,scheme,args.alpha)
        pred1,fold1=evaluate(d,full,target,scheme,args.alpha)
        y=d[target].to_numpy();se0=(y-pred0)**2;se1=(y-pred1)**2
        results.append(dict(target=target,scheme=scheme,n_runs=len(d),rmse_m0=float(np.sqrt(se0.mean())),rmse_m1=float(np.sqrt(se1.mean())),rmse_improvement=float(np.sqrt(se0.mean())-np.sqrt(se1.mean())),mae_m0=float(np.abs(y-pred0).mean()),mae_m1=float(np.abs(y-pred1).mean()),mean_squared_error_improvement=float((se0-se1).mean()),positive_run_improvements=int((se0>se1).sum())))
        for i,r in d.iterrows():
            rows.append(dict(target=target,scheme=scheme,dataset=r.dataset,architecture=r.architecture,seed=int(r.seed),fold=int(fold0[i]),actual=float(y[i]),pred_m0=float(pred0[i]),pred_m1=float(pred1[i]),squared_error_m0=float(se0[i]),squared_error_m1=float(se1[i]),improvement=float(se0[i]-se1[i])))
    pd.DataFrame(rows).to_csv(out/'w1_e2_oof_predictions.csv',index=False)
    pd.DataFrame(results).to_csv(out/'w1_e2_comparison.csv',index=False)
    (out/'W1_E2_README.md').write_text('''# W1-E2 exploratory incremental predictive validity\n\nUnit: a training run (dataset x architecture x seed); 30 runs. Blocks are summarized WITHIN runs. `tc` is the sum of per-block Gaussian TC at the selected ridge. Effective rank, PR and saturation are mean block values, which may mask block-level heterogeneity.\n\nM0: dataset + architecture + baseline test accuracy + baseline test loss + mean effective rank + mean PR + mean saturation.\nM1: M0 + summed Gaussian TC. Both use ridge regression with fixed alpha=10 and preprocessing fitted inside each training fold. No test fold enters feature scaling.\n\nTwo cross-validation stress tests: (1) leave-one-seed-out, holding seed number across all tasks (5 folds); (2) leave-one-dataset-architecture-combination-out (6 folds). The latter evaluates extrapolation to unseen combinations and is not a pure within-task test; one-hot categories can be unseen and results may be poor.\n\nTarget: final test accuracy or gain over baseline accuracy. Both are exploratory and are derived from the SAME test split used to compute the activations and TC; this is not a genuinely independent outcome evaluation. Training loss is not available in the snapshot diagnostics. Baseline test accuracy/loss are controls, but share the test split with the outcome. A confirmatory analysis needs separate validation/measurement and held-out evaluation datasets and new independent training seeds.\n\nFive seed folds and only 30 runs are too small for strong inferential claims. Do not use ordinary iid row bootstrap on block data. Fixed regularization is a prespecified exploratory choice, not a tuned optimal model. Predictive gains do not imply causation, IIT Phi, or functional integration.\n''',encoding='utf-8')
    (out/'settings.json').write_text(json.dumps(vars(args),indent=2))
    print(pd.DataFrame(results).to_string(index=False));print('DONE',out)
if __name__=='__main__':main()
