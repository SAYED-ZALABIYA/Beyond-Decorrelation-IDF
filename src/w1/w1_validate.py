"""W1: fresh rerun with activation snapshots and Gaussian TC sensitivity diagnostics.
Run from this folder: python w1_validate.py --datasets xor moons spiral --architectures mlp rnn --seeds 0 1 2 3 4
"""
import argparse, csv, json, platform, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datasets import DatasetConfig, load_dataset
from models import build_model
from train import ExperimentConfig, set_seed, collect_activations, evaluate
from metrics import gaussian_total_correlation

RIDGES = [1e-6, 1e-4, 1e-2]

def diagnostics(a, ridge, rng, shuffles):
    a = np.asarray(a, dtype=np.float64)
    z = (a-a.mean(axis=0,keepdims=True))/(a.std(axis=0,keepdims=True)+1e-6)
    cov = np.cov(z,rowvar=False)
    if cov.ndim == 0: cov = cov.reshape(1,1)
    eig = np.linalg.eigvalsh(cov)
    eig = np.maximum(eig,0)
    pr = float(eig.sum()**2/np.sum(eig**2)) if np.sum(eig**2)>0 else 0.0
    er = 0.0
    if eig.sum()>0:
        p=eig[eig>0]/eig.sum()
        er=float(np.exp(-np.sum(p*np.log(p))))
    nulls=[]
    for _ in range(shuffles):
        shuffled=np.column_stack([a[rng.permutation(len(a)),j] for j in range(a.shape[1])])
        nulls.append(gaussian_total_correlation(shuffled,eps=ridge))
    return dict(tc=gaussian_total_correlation(a,eps=ridge),null_mean=float(np.mean(nulls)),null_sd=float(np.std(nulls,ddof=1)) if len(nulls)>1 else 0.0,
                effective_rank=er,participation_ratio=pr,min_eigenvalue=float(eig[0]),max_eigenvalue=float(eig[-1]),
                n_eigenvalues_below_1e_6=int((eig<1e-6).sum()),eigenvalues=json.dumps(eig.tolist()),
                saturation_fraction=float(np.mean(np.abs(a)>0.95)),n_samples=len(a),n_units=a.shape[1])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',default=['xor','moons','spiral'])
    p.add_argument('--architectures',nargs='+',default=['mlp','rnn'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4])
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--n_samples',type=int,default=1024)
    p.add_argument('--shuffles',type=int,default=20)
    p.add_argument('--output',default='w1_outputs')
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'environment.json').write_text(json.dumps(dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),device='cpu',config=vars(args)),indent=2),encoding='utf-8')
    rows=[]; total=len(args.datasets)*len(args.architectures)*len(args.seeds); run=0
    for dataset in args.datasets:
      for arch in args.architectures:
       for seed in args.seeds:
        run+=1;print(f'[{run}/{total}] {dataset} {arch} seed={seed}',flush=True)
        cfg=ExperimentConfig(dataset=dataset,architecture=arch,seed=seed,epochs=args.epochs,n_samples=args.n_samples)
        set_seed(seed);device=torch.device('cpu')
        xtr,ytr,xte,yte=load_dataset(DatasetConfig(dataset=dataset,n_samples=args.n_samples,noise=cfg.noise,seed=seed))
        train_loader=DataLoader(TensorDataset(xtr,ytr),batch_size=cfg.batch_size,shuffle=True)
        test_loader=DataLoader(TensorDataset(xte,yte),batch_size=cfg.batch_size,shuffle=False)
        model=build_model(architecture=arch,seed=seed,widths=cfg.widths,hidden_dim=cfg.hidden_dim,p_connect=cfg.p_connect,residual=cfg.residual).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg.lr)
        def snapshot(epoch):
            acts=collect_activations(model,test_loader,device,arch,cfg.rnn_steps)
            np.savez_compressed(out/f'{dataset}_{arch}_seed{seed}_epoch{epoch}.npz',**{f'block_{i+1}':a for i,a in enumerate(acts)})
            accuracy,loss=evaluate(model,test_loader,device,arch,cfg.rnn_steps)
            for i,a in enumerate(acts):
                for ridge in RIDGES:
                    rng=np.random.default_rng(seed*100000+epoch*1000+i*100+RIDGES.index(ridge))
                    d=diagnostics(a,ridge,rng,args.shuffles)
                    rows.append(dict(dataset=dataset,architecture=arch,seed=seed,epoch=epoch,block=i+1,ridge=ridge,test_accuracy=accuracy,test_loss=loss,**d))
        snapshot(0)
        for epoch in range(1,args.epochs+1):
            model.train()
            for xb,yb in train_loader:
                logits,_=model(xb,steps=cfg.rnn_steps,collect=False) if arch=='rnn' else model(xb,collect=False)
                loss=F.cross_entropy(logits,yb)
                optimizer.zero_grad();loss.backward();optimizer.step()
        snapshot(args.epochs)
        with (out/'w1_diagnostics.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('DONE:',out/'w1_diagnostics.csv',flush=True)
if __name__=='__main__':main()
