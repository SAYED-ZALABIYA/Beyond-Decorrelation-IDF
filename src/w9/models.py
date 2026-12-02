"""
Neural network architectures for integration dynamics experiments.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, p_connect: float = 1.0, seed: int = 0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

        generator = torch.Generator().manual_seed(seed)
        mask = (torch.rand(out_features, in_features, generator=generator) < p_connect).float()
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class TinyMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 2,
        widths: Tuple[int, ...] = (8, 8),
        p_connect: float = 1.0,
        residual: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        self.residual = residual
        self.layers = nn.ModuleList()

        dims = [in_dim] + list(widths)
        for i in range(len(widths)):
            self.layers.append(SparseLinear(dims[i], dims[i + 1], p_connect, seed + i))

        self.out = SparseLinear(widths[-1], 2, 1.0, seed + 999)

    def forward(self, x: torch.Tensor, collect: bool = False):
        acts = []
        h = x

        for layer in self.layers:
            z = layer(h)
            if self.residual and z.shape[-1] == h.shape[-1]:
                z = z + h
            h = torch.tanh(z)
            if collect:
                acts.append(h)

        logits = self.out(h)
        return logits, acts


class TinyRNN(nn.Module):
    """
    Minimal recurrent neural network used to analyze
    temporal statistical integration dynamics.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = 8, out_dim: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rnn_cell = nn.RNNCell(in_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, steps: int = 3, collect: bool = False):
        batch_size = x.size(0)
        h = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        acts = []

        for _ in range(steps):
            h = torch.tanh(self.rnn_cell(x, h))
            if collect:
                acts.append(h)

        logits = self.classifier(h)
        return logits, acts


def build_model(
    architecture: str,
    seed: int = 0,
    widths: Tuple[int, ...] = (8, 8),
    hidden_dim: int = 8,
    p_connect: float = 1.0,
    residual: bool = False,
):
    if architecture == "mlp":
        return TinyMLP(widths=widths, p_connect=p_connect, residual=residual, seed=seed)

    if architecture == "rnn":
        return TinyRNN(hidden_dim=hidden_dim)

    raise ValueError(f"Unknown architecture: {architecture}")


def freeze_feature_extractor(model: nn.Module, architecture: str) -> None:
    """
    Freeze hidden feature layers while leaving classifier trainable.
    """
    if architecture == "mlp":
        for layer in model.layers:
            for param in layer.parameters():
                param.requires_grad = False

    elif architecture == "rnn":
        for param in model.rnn_cell.parameters():
            param.requires_grad = False

    else:
        raise ValueError(f"Unknown architecture: {architecture}")
