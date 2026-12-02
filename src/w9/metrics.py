"""
Information-theoretic and statistical metrics.
"""

from typing import List, Dict
import numpy as np


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)


def stable_cov(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_centered = x - x.mean(axis=0, keepdims=True)
    cov = (x_centered.T @ x_centered) / max(1, x.shape[0] - 1)
    return cov + np.eye(cov.shape[0]) * eps


def gaussian_total_correlation(x: np.ndarray, eps: float = 1e-6) -> float:
    """
    Computes Gaussian Total Correlation.

    This is used as a statistical proxy for multivariate dependency
    among hidden representations. It is NOT IIT Phi.
    """
    x = zscore(x)
    cov = stable_cov(x, eps)
    diag_cov = np.diag(np.diag(cov))

    sign_d, logdet_d = np.linalg.slogdet(diag_cov)
    sign_c, logdet_c = np.linalg.slogdet(cov)

    if sign_d <= 0 or sign_c <= 0:
        return 0.0

    return float(max(0.0, 0.5 * (logdet_d - logdet_c)))


def compute_tc_for_activations(activations: List[np.ndarray]) -> Dict[str, float]:
    """
    Computes TC for each activation block and summed TC.
    Works for MLP layers or RNN time steps.
    """
    out = {}
    tc_sum = 0.0

    for i, acts in enumerate(activations):
        tc = gaussian_total_correlation(acts)
        out[f"tc_block_{i + 1}"] = tc
        tc_sum += tc

    out["tc_sum"] = tc_sum
    return out


def tc_drop_percentage(initial_tc: float, final_tc: float) -> float:
    if abs(initial_tc) < 1e-8:
        return 0.0
    return 100.0 * (initial_tc - final_tc) / initial_tc


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])
