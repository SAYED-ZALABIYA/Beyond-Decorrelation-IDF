"""Leakage-free variant of original datasets.py; preserves original raw generator RNG and split."""
from datasets_raw import DatasetConfig, make_xor, make_two_moons, make_spiral, randomize_labels
import numpy as np
import torch

def load_dataset(cfg: DatasetConfig):
    fun={'xor':make_xor,'moons':make_two_moons,'spiral':make_spiral}[cfg.dataset]
    x,y=fun(cfg.n_samples,cfg.noise,cfg.seed)
    idx=np.arange(len(x));np.random.RandomState(cfg.seed).shuffle(idx)
    split=int(cfg.train_ratio*len(x));tr=idx[:split];te=idx[split:]
    mean=x[tr].mean(axis=0);std=x[tr].std(axis=0)
    x=((x-mean)/(std+1e-8)).astype(np.float32)
    return torch.from_numpy(x[tr]),torch.from_numpy(y[tr]),torch.from_numpy(x[te]),torch.from_numpy(y[te])
