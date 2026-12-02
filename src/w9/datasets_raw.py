"""
Dataset generation utilities for integration dynamics experiments.
"""

from dataclasses import dataclass
from typing import Tuple
import math
import numpy as np
import torch


@dataclass
class DatasetConfig:
    dataset: str = "xor"
    n_samples: int = 1024
    noise: float = 0.1
    seed: int = 0
    train_ratio: float = 0.8


def standardize(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)).astype(np.float32)


def make_xor(n: int = 1024, noise: float = 0.05, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    x = rng.rand(n, 2)
    y = ((x[:, 0] > 0.5) ^ (x[:, 1] > 0.5)).astype(np.int64)
    x = x + rng.normal(0, noise, x.shape)
    return x.astype(np.float32), y


def make_two_moons(n: int = 1024, noise: float = 0.15, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    half = n // 2

    ang = rng.rand(half) * math.pi
    r = 1.0 + rng.normal(0, noise, half)

    x1 = r * np.cos(ang)
    y1 = r * np.sin(ang)

    x2 = 1.0 - r * np.cos(ang) + 0.5
    y2 = -r * np.sin(ang)

    x = np.vstack([
        np.stack([x1, y1], axis=1),
        np.stack([x2, y2], axis=1),
    ]).astype(np.float32)

    y = np.array([0] * half + [1] * half, dtype=np.int64)
    return x.astype(np.float32), y


def make_spiral(n: int = 1024, noise: float = 0.1, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    half = n // 2

    theta1 = np.sqrt(rng.rand(half)) * 2 * math.pi
    radius1 = theta1 + rng.normal(0, noise, half)
    x1 = radius1 * np.cos(theta1)
    y1 = radius1 * np.sin(theta1)

    theta2 = np.sqrt(rng.rand(half)) * 2 * math.pi
    radius2 = -theta2 + rng.normal(0, noise, half)
    x2 = radius2 * np.cos(theta2)
    y2 = radius2 * np.sin(theta2)

    x = np.vstack([
        np.stack([x1, y1], axis=1),
        np.stack([x2, y2], axis=1),
    ]).astype(np.float32)

    y = np.array([0] * half + [1] * half, dtype=np.int64)
    return x.astype(np.float32), y


def load_dataset(cfg: DatasetConfig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if cfg.dataset == "xor":
        x, y = make_xor(cfg.n_samples, cfg.noise, cfg.seed)
    elif cfg.dataset == "moons":
        x, y = make_two_moons(cfg.n_samples, cfg.noise, cfg.seed)
    elif cfg.dataset == "spiral":
        x, y = make_spiral(cfg.n_samples, cfg.noise, cfg.seed)
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset}")

    rng = np.random.RandomState(cfg.seed)
    idx = np.arange(len(x))
    rng.shuffle(idx)

    split = int(cfg.train_ratio * len(x))
    train_idx = idx[:split]
    test_idx = idx[split:]

    return (
        torch.from_numpy(x[train_idx]),
        torch.from_numpy(y[train_idx]),
        torch.from_numpy(x[test_idx]),
        torch.from_numpy(y[test_idx]),
    )


def randomize_labels(y: torch.Tensor, seed: int) -> torch.Tensor:
    rng = np.random.RandomState(seed)
    y_np = y.cpu().numpy().copy()
    rng.shuffle(y_np)
    return torch.from_numpy(y_np).long()
