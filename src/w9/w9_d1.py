import argparse, csv
from pathlib import Path
import numpy as np
from datasets_raw import DatasetConfig, make_xor, make_two_moons, make_spiral
FUNCS={'xor':make_xor,'moons':make_two_moons,'spiral':make_spiral}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results/w9');ap.add_argument('--seeds',default='0,1,2,3,4');ap.add_argument('--n-samples',type=int,default=1024);ap.add_argument('--noise',type=float,default=.1);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for task,fun in FUNCS.items():
      for seed in map(int,a.seeds.split(',')):
        x,y=fun(a.n_samples,a.noise,seed)
        idx=np.arange(len(x));np.random.RandomState(seed).shuffle(idx)
        cut=int(.8*len(x));tr=idx[:cut];te=idx[cut:]
        mu_all=x.mean(axis=0);std_all=x.std(axis=0)
        mu_train=x[tr].mean(axis=0);std_train=x[tr].std(axis=0)
        x_all=((x-mu_all)/(std_all+1e-8)).astype('float32')
        x_train=((x-mu_train)/(std_train+1e-8)).astype('float32')
        delta=x_all-x_train
        r={'dataset':task,'seed':seed,'n_train':len(tr),'n_test':len(te),'delta_mu_l2':float(np.linalg.norm(mu_all-mu_train)),'delta_std_l2':float(np.linalg.norm(std_all-std_train)),'dx_rms_all':float(np.sqrt(np.mean(delta**2))),'dx_rms_train':float(np.sqrt(np.mean(delta[tr]**2))),'dx_rms_test':float(np.sqrt(np.mean(delta[te]**2))),'dx_max_abs':float(np.max(np.abs(delta)))}
        rows.append(r)
    path=out/'w9_d1_leakage_diagnostics.csv'
    with path.open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(f'Wrote {path} ({len(rows)} dataset-seed rows)')
    for task in FUNCS:
      sub=[r for r in rows if r['dataset']==task]
      print(task, 'mean D_X=',round(np.mean([r['dx_rms_all'] for r in sub]),7),'max D_X=',round(max(r['dx_rms_all'] for r in sub),7))
if __name__=='__main__':main()
