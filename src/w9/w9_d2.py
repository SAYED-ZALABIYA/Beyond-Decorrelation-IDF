import argparse,csv,platform,sys,json
from pathlib import Path
import numpy as np,torch,scipy,sklearn
from train import ExperimentConfig,run_experiment

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='results/w9');p.add_argument('--seeds',default='0,1,2,3,4');p.add_argument('--device-note',default='auto');a=p.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 rows=[];summary=[]
 for task in ['xor','moons','spiral']:
  for arch in ['mlp','rnn']:
   for seed in map(int,a.seeds.split(',')):
    cfg=ExperimentConfig(dataset=task,architecture=arch,control='normal',seed=seed)
    logs=run_experiment(cfg);rows.extend(logs)
    first,last=logs[0],logs[-1];key='tc_block_2' if arch=='mlp' else 'tc_block_3'
    summary.append({'dataset':task,'architecture':arch,'seed':seed,'start_epoch':first['epoch'],'end_epoch':last['epoch'],'delta_final_block':last[key]-first[key],'delta_tc_sum':last['tc_sum']-first['tc_sum'],'final_test_accuracy':last['accuracy'],'final_test_loss':last['loss']})
    print('completed',task,arch,seed,flush=True)
 for name,data in [('w9_d2_trajectories.csv',rows),('w9_d2_seed_summary.csv',summary)]:
  with (out/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
 env={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'cuda_available':torch.cuda.is_available(),'cuda_device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'note':'GPU and library versions may change exact results; no bitwise guarantee.'}
 (out/'w9_environment.json').write_text(json.dumps(env,indent=2))
if __name__=='__main__':main()
