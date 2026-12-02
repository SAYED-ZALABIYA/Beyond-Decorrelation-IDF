"""
Training and evaluation loop for Paper 2 experiments.
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any, List
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from datasets import DatasetConfig, load_dataset, randomize_labels
from models import build_model, freeze_feature_extractor
from metrics import compute_tc_for_activations


@dataclass
class ExperimentConfig:
    dataset: str = "xor"
    architecture: str = "mlp"
    control: str = "normal"
    seed: int = 0
    n_samples: int = 1024
    noise: float = 0.1
    epochs: int = 40
    batch_size: int = 128
    lr: float = 1e-2
    widths: Tuple[int, ...] = (8, 8)
    hidden_dim: int = 8
    rnn_steps: int = 3
    p_connect: float = 1.0
    residual: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, architecture: str, rnn_steps: int) -> Tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            if architecture == "rnn":
                logits, _ = model(xb, steps=rnn_steps, collect=False)
            else:
                logits, _ = model(xb, collect=False)

            loss = F.cross_entropy(logits, yb)
            total_loss += loss.item() * yb.numel()
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += yb.numel()

    return correct / max(1, total), total_loss / max(1, total)


def collect_activations(model, loader, device, architecture: str, rnn_steps: int) -> List[np.ndarray]:
    model.eval()
    blocks = None

    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)

            if architecture == "rnn":
                _, acts = model(xb, steps=rnn_steps, collect=True)
            else:
                _, acts = model(xb, collect=True)

            acts_np = [a.detach().cpu().numpy() for a in acts]

            if blocks is None:
                blocks = acts_np
            else:
                for i, a in enumerate(acts_np):
                    blocks[i] = np.vstack([blocks[i], a])

    return blocks or []


def run_experiment(cfg: ExperimentConfig) -> List[Dict[str, Any]]:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dcfg = DatasetConfig(
        dataset=cfg.dataset,
        n_samples=cfg.n_samples,
        noise=cfg.noise,
        seed=cfg.seed,
    )
    x_train, y_train, x_test, y_test = load_dataset(dcfg)

    if cfg.control == "random_labels":
        y_train = randomize_labels(y_train, cfg.seed + 1000)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    model = build_model(
        architecture=cfg.architecture,
        seed=cfg.seed,
        widths=cfg.widths,
        hidden_dim=cfg.hidden_dim,
        p_connect=cfg.p_connect,
        residual=cfg.residual,
    ).to(device)

    if cfg.control == "frozen_features":
        freeze_feature_extractor(model, cfg.architecture)

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
    )

    logs = []

    def log_epoch(epoch: int):
        acc, loss = evaluate(model, test_loader, device, cfg.architecture, cfg.rnn_steps)
        activations = collect_activations(model, test_loader, device, cfg.architecture, cfg.rnn_steps)
        tc = compute_tc_for_activations(activations)

        row = {
            "dataset": cfg.dataset,
            "architecture": cfg.architecture,
            "control": cfg.control,
            "seed": cfg.seed,
            "epoch": epoch,
            "accuracy": acc,
            "loss": loss,
            "tc_sum": tc["tc_sum"],
        }

        for k, v in tc.items():
            if k != "tc_sum":
                row[k] = v

        logs.append(row)

    if cfg.control == "untrained":
        log_epoch(0)
        return logs

    for epoch in range(1, cfg.epochs + 1):
        model.train()

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            if cfg.architecture == "rnn":
                logits, _ = model(xb, steps=cfg.rnn_steps, collect=False)
            else:
                logits, _ = model(xb, collect=False)

            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        log_epoch(epoch)

    return logs
