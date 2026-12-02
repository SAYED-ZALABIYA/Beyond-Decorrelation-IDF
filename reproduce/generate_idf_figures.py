#!/usr/bin/env python3
"""Generate four IEEE figures from recorded IDF CSV results. No training.
Usage: python generate_idf_figures.py --data-dir . --output figures
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TASKS=['xor','moons','spiral']
TASK_LABEL={'xor':'XOR','moons':'Two Moons','spiral':'Spiral'}
ARCH=['mlp','rnn']
COLORS={'mlp':'#2371a5','rnn':'#b85b31'}
VARIANTS=['original_mlp2','depth_mlp3','original_rnn_double3','standard_rnn3','untied_rnn3']
V_LABEL={'original_mlp2':'Original MLP (2)','depth_mlp3':'Depth MLP (3)','original_rnn_double3':'Double-tanh RNN','standard_rnn3':'Standard RNN','untied_rnn3':'Untied RNN'}

def locate(root, stem):
    matches=[p for p in root.rglob('*.csv') if p.stem==stem or p.stem.startswith(stem+'(')]
    if not matches: raise FileNotFoundError(f'Missing {stem}.csv under {root}')
    # Prefer unsuffixed, otherwise highest numbered copy; duplicate copies are not combined.
    matches.sort(key=lambda p:(p.parent==root, p.stem==stem, -len(p.parts)),reverse=True)
    return matches[0]

def read(root,stem,cols):
    path=locate(root,stem); df=pd.read_csv(path)
    missing=set(cols)-set(df.columns)
    if missing: raise ValueError(f'{path}: missing columns {sorted(missing)}')
    print(f'Loaded {path} ({len(df)} rows)')
    return df

def require(cond,msg):
    if not bool(cond): raise ValueError(msg)

def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
      'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
      'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600,'axes.spines.top':False,
      'axes.spines.right':False,'figure.facecolor':'white'})

def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.08)
    fig.savefig(out/(name+'.png'),dpi=600,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def fig1(root,out):
    df=read(root,'pilot_expanded_results',['dataset','architecture','control','seed','epoch','tc_sum'])
    df=df[df.control=='normal'].copy()
    fig,axes=plt.subplots(3,2,figsize=(7.12,7.0),sharex=True)
    for i,task in enumerate(TASKS):
      for j,arch in enumerate(ARCH):
        ax=axes[i,j]; sub=df[(df.dataset==task)&(df.architecture==arch)]
        require(sub.seed.nunique()==5 and sub.groupby('seed').epoch.nunique().eq(40).all(),f'Incomplete trajectories {task}/{arch}')
        z=sub.groupby('epoch').tc_sum.agg(['mean','std']).sort_index()
        x=z.index.to_numpy(dtype=float); mean=z['mean'].to_numpy(); sd=z['std'].to_numpy()
        ax.plot(x,mean,color=COLORS[arch],lw=1.6)
        ax.fill_between(x,mean-sd,mean+sd,color=COLORS[arch],alpha=.19,lw=0)
        ax.set_title(f'{TASK_LABEL[task]} / {arch.upper()}');ax.grid(alpha=.18)
        if j==0: ax.set_ylabel('Summed within-block TC (nats)')
        if i==2: ax.set_xlabel('Training epoch')
        ax.set_xlim(1,40)
    fig.suptitle('Gaussian TC training trajectories (mean ± 1 SD; 5 seeds)',y=.998,fontsize=10)
    fig.tight_layout(rect=(0,0,1,.97))
    save(fig,out,'fig1_trajectories')

def fig2(root,out):
    df=read(root,'w2_final_representation',['dataset','seed','variant','delta_final_tc','params'])
    require(df.groupby(['dataset','variant']).seed.nunique().eq(5).all(),'Incomplete W2 seed coverage')
    fig,axes=plt.subplots(1,3,figsize=(7.15,3.4),sharey=True)
    for i,task in enumerate(TASKS):
      ax=axes[i];sub=df[df.dataset==task];ax.axhline(0,color='black',lw=.8,ls='--')
      for j,v in enumerate(VARIANTS):
        d=sub[sub.variant==v].sort_values('seed'); y=d.delta_final_tc.to_numpy()
        ax.scatter(j+np.linspace(-.12,.12,len(y)),y,s=12,alpha=.65,color='#246a95',zorder=3)
        ax.errorbar(j,y.mean(),yerr=y.std(ddof=1),fmt='D',markersize=4.3,
           color='#b34a34',ecolor='#b34a34',capsize=3,lw=1.1,zorder=4)
      ax.set_title(TASK_LABEL[task]);ax.set_xticks(range(len(VARIANTS)))
      ax.set_xticklabels([V_LABEL[v] for v in VARIANTS],rotation=65,ha='right')
      ax.grid(axis='y',alpha=.17)
      if i==0: ax.set_ylabel('Final-block signed ΔTC (nats)')
    fig.legend(handles=[Line2D([0],[0],marker='o',ls='',color='#246a95',label='Individual seed'),Line2D([0],[0],marker='D',ls='',color='#b34a34',label='Mean ± 1 seed SD')],loc='upper center',ncol=2,bbox_to_anchor=(.5,1.06))
    fig.tight_layout(rect=(0,0,1,.94))
    save(fig,out,'fig2_arch_ablation')
    params=df.groupby('variant').params.unique().to_dict()
    print('Architecture parameter counts:',{k:list(v) for k,v in params.items()})

def fig3(root,out):
    df=read(root,'w1_e1c_seed_level',['seed','noise_sd','k','n_repeats','real_delta_mean','surrogate_delta_mean'])
    require(df.seed.nunique()==5,'Expected five independent activation seeds in W1')
    require(df.n_repeats.eq(30).all(), 'Expected 30 MC repeats per W1 configuration')
    fig,axes=plt.subplots(1,3,figsize=(7.12,2.8),sharey=True)
    for i,noise in enumerate(sorted(df.noise_sd.unique())):
      ax=axes[i];sub=df[df.noise_sd==noise]
      for field,label,color,marker in [('real_delta_mean','Real activations','#2371a5','o'),('surrogate_delta_mean','Gaussian surrogates','#b85b31','s')]:
        z=sub.groupby('k')[field].agg(['mean','std']).sort_index()
        x=z.index.to_numpy(dtype=float);y=z['mean'].to_numpy();sd=z['std'].to_numpy()
        ax.errorbar(x,y,yerr=sd,marker=marker,color=color,lw=1.3,capsize=2.5,ms=4,label=label)
      ax.axhline(0,color='black',ls='--',lw=.75)
      ax.set_xticks(sorted(sub.k.unique()));ax.set_xlabel('k (KNN neighbors)')
      ax.set_title(f'Noise SD = {noise:g}');ax.grid(alpha=.16)
      if i==0:ax.set_ylabel('KNN-estimated signed ΔTC (nats)')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2,bbox_to_anchor=(.5,1.09))
    fig.tight_layout(rect=(0,0,1,.93))
    save(fig,out,'fig3_estimator_surrogates')
    print('Figure 3 whiskers: sample SD (ddof=1) of the five seed-level means, not Monte Carlo SD or CI')

def fig4(root,out):
    corrected=root/'w4_corrected'/'w4_seed_level_correlations.csv'
    if corrected.is_file():
        df=pd.read_csv(corrected)
        print(f'Loaded corrected W4 seed records: {corrected} ({len(df)} rows)')
    else:
        df=read(root,'w4_seed_level_correlations',['dataset','architecture','seed','tc_measure','outcome','method','raw_r','quadratic_detrended_r','first_difference_r'])
    df=df[(df.tc_measure=='tc_final')&(df.outcome=='accuracy')&(df.method=='pearson')].copy()
    require(len(df)==30 and df.groupby(['dataset','architecture']).seed.nunique().eq(5).all(),'Expected 30 W4 seed-level Pearson records')
    cols=['raw_r','quadratic_detrended_r','first_difference_r'];labels=['Raw','Quadratic detrended','First differences']
    fig,axes=plt.subplots(1,3,figsize=(7.12,3.25),sharey=True)
    for i,task in enumerate(TASKS):
      ax=axes[i];sub=df[df.dataset==task]
      for j,arch in enumerate(ARCH):
        s=sub[sub.architecture==arch];means=s[cols].mean().to_numpy(dtype=float)
        sd=s[cols].std(ddof=1).to_numpy(dtype=float)
        x=np.arange(3)+(j-.5)*.13
        ax.errorbar(x,means,yerr=sd,fmt='o-',ms=4,lw=1.1,capsize=2,
          color=COLORS[arch],label=arch.upper())
      ax.axhline(0,color='black',ls='--',lw=.8)
      ax.set_xticks(range(3));ax.set_xticklabels(labels,rotation=30,ha='right')
      ax.set_title(TASK_LABEL[task]);ax.set_ylim(-1.05,1.05);ax.grid(axis='y',alpha=.2)
      if i==0:ax.set_ylabel('Final-block Pearson r (mean ± 1 seed SD)')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2,bbox_to_anchor=(.5,1.07))
    fig.tight_layout(rect=(0,0,1,.93))
    save(fig,out,'fig4_correlation_audit')
    print('Figure 4 whiskers: sample SD (ddof=1) across five independent seeds; tc_final only')

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('figures'));args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);setup()
    fig1(args.data_dir,args.output);fig2(args.data_dir,args.output)
    fig3(args.data_dir,args.output);fig4(args.data_dir,args.output)
    print('Created 4 vector PDFs and 4 PNGs in',args.output.resolve())
if __name__=='__main__':main()
