"""W2 matched architecture ablation. Place in src/ beside datasets.py/models.py/metrics.py.
Runs new, explicitly labelled experiments; does not modify original results.
"""
import argparse, csv, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import DatasetConfig, load_dataset
from models import TinyMLP, TinyRNN
from metrics import gaussian_total_correlation

VARIANTS = ('original_mlp2', 'original_rnn_double3', 'standard_rnn3',
            'depth_mlp3', 'untied_rnn3')

class UntiedRNN(nn.Module):
    """Three distinct RNNCells, each receives the same x and previous h."""
    def __init__(self, steps=3, width=8):
        super().__init__()
        self.cells = nn.ModuleList([nn.RNNCell(2, width, nonlinearity='tanh') for _ in range(steps)])
        self.classifier = nn.Linear(width, 2)
    def forward(self, x, collect=False):
        h = x.new_zeros((len(x), self.cells[0].hidden_size)); acts=[]
        for cell in self.cells:
            h = cell(x, h)
            if collect: acts.append(h)
        return self.classifier(h), acts

class ModelAdapter(nn.Module):
    def __init__(self, name, width):
        super().__init__(); self.name=name
        if name in ('original_mlp2', 'depth_mlp3'):
            self.net=TinyMLP(widths=(width,)*(2 if name=='original_mlp2' else 3))
        elif name in ('original_rnn_double3', 'standard_rnn3'):
            self.net=TinyRNN(hidden_dim=width)
        else: self.net=UntiedRNN(3,width)
    def forward(self,x,collect=False):
        if self.name in ('original_rnn_double3','standard_rnn3'):
            if self.name=='original_rnn_double3':
                return self.net(x,steps=3,collect=collect)
            h=x.new_zeros((len(x),self.net.hidden_dim)); acts=[]
            for _ in range(3):
                h=self.net.rnn_cell(x,h) # standard RNNCell already applies tanh
                if collect: acts.append(h)
            return self.net.classifier(h),acts
        return self.net(x,collect=collect)

def accuracy_and_loss(model, loader, device):
    model.eval(); total=correct=0; losses=0.
    with torch.no_grad():
        for x,y in loader:
            logits,_=model(x.to(device)); y=y.to(device)
            losses += nn.functional.cross_entropy(logits,y,reduction='sum').item()
            correct += (logits.argmax(1)==y).sum().item(); total+=len(y)
    return correct/total,losses/total

def diagnostics(model, loader, device, ridge):
    model.eval(); blocks=None
    with torch.no_grad():
        for x,_ in loader:
            _,acts=model(x.to(device),collect=True)
            a=[t.cpu().numpy() for t in acts]
            if blocks is None: blocks=[[] for _ in a]
            for i,t in enumerate(a): blocks[i].append(t)
    arrays=[np.concatenate(b) for b in blocks]
    tc=[gaussian_total_correlation(a,eps=ridge) for a in arrays]
    return tc

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    rows=[]
    for dataset in args.datasets:
      for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        xtr,ytr,xte,yte=load_dataset(DatasetConfig(dataset=dataset,n_samples=args.n_samples,noise=args.data_noise,seed=seed))
        eval_train=DataLoader(TensorDataset(xtr,ytr),batch_size=args.batch_size,shuffle=False)
        test=DataLoader(TensorDataset(xte,yte),batch_size=args.batch_size,shuffle=False)
        for variant in args.variants:
          torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
          model=ModelAdapter(variant,args.width).to(device)
          optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
          generator=torch.Generator().manual_seed(seed)
          train=DataLoader(TensorDataset(xtr,ytr),batch_size=args.batch_size,shuffle=True,generator=generator)
          nparams=sum(p.numel() for p in model.parameters())
          print(f'{dataset} seed={seed} {variant} params={nparams}',flush=True)
          for epoch in range(args.epochs+1):
            if epoch in (0,args.epochs) or args.every_epoch:
              train_acc,train_loss=accuracy_and_loss(model,eval_train,device)
              test_acc,test_loss=accuracy_and_loss(model,test,device)
              block_tc=diagnostics(model,test,device,args.ridge)
              for b,tc in enumerate(block_tc,1):
                rows.append(dict(dataset=dataset,seed=seed,variant=variant,epoch=epoch,block=b,
                   tc=tc,is_final=int(b==len(block_tc)),num_blocks=len(block_tc),params=nparams,
                   train_accuracy=train_acc,train_loss=train_loss,test_accuracy=test_acc,test_loss=test_loss,
                   ridge=args.ridge))
            if epoch==args.epochs: break
            model.train()
            for x,y in train:
              x=x.to(device);y=y.to(device)
              optimizer.zero_grad(set_to_none=True)
              logits,_=model(x)
              loss=nn.functional.cross_entropy(logits,y)
              loss.backward();optimizer.step()
          # Write incrementally to preserve work on interruption
          write_csv(out/'w2_block_trajectories.csv',rows)
    import pandas as pd
    df=pd.DataFrame(rows)
    piv=df.pivot_table(index=['dataset','seed','variant','block'],columns='epoch',values='tc')
    if 0 in piv and args.epochs in piv:
      delta=(piv[args.epochs]-piv[0]).rename('delta_tc').reset_index()
      delta.to_csv(out/'w2_block_deltas.csv',index=False)
      finals=df[df.is_final==1]
      finalp=finals.pivot_table(index=['dataset','seed','variant'],columns='epoch',values='tc')
      final_delta=(finalp[args.epochs]-finalp[0]).rename('delta_final_tc').reset_index()
      final_acc=finals[finals.epoch==args.epochs][['dataset','seed','variant','test_accuracy','train_accuracy','params']]
      final_delta=final_delta.merge(final_acc,on=['dataset','seed','variant'])
      final_delta.to_csv(out/'w2_final_representation.csv',index=False)
      summary=final_delta.groupby(['dataset','variant']).agg(n=('seed','count'),mean_delta_tc=('delta_final_tc','mean'),sd_delta_tc=('delta_final_tc','std'),positive_seeds=('delta_final_tc',lambda x:int((x>0).sum())),mean_test_accuracy=('test_accuracy','mean'),mean_train_accuracy=('train_accuracy','mean'),parameters=('params','first')).reset_index()
      summary.to_csv(out/'w2_summary.csv',index=False)
    config=vars(args).copy();config['device_used']=str(device);config['torch_version']=torch.__version__
    (out/'w2_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('DONE:',out.resolve())

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',choices=['xor','moons','spiral'],default=['xor','moons','spiral'])
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--n-samples',type=int,default=1024)
    p.add_argument('--data-noise',type=float,default=0.1)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=0.01)
    p.add_argument('--width',type=int,default=8)
    p.add_argument('--ridge',type=float,default=1e-6)
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--every-epoch',action='store_true')
    p.add_argument('--output',default='results/w2_matched')
    args=p.parse_args()
    if args.epochs<1:p.error('--epochs must be >= 1')
    run(args)
