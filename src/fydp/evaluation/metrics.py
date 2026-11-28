"""Calibration and selective-prediction metrics: ECE, Brier, AUROC, AURC, confusion, risk-coverage, bootstrap."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = sum((idx == b).sum() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any())
    return float(total / len(p))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error of P(correct)."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve (nan when only one class is present)."""
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def risk_coverage(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and error rate when answering only the most confident 1..n rows."""
    order = np.argsort(-np.asarray(p, float), kind="stable")
    n = np.arange(1, len(order) + 1)
    return n / len(order), np.cumsum(1 - np.asarray(y, float)[order]) / n


def aurc(p: np.ndarray, y: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    return float(risk_coverage(p, y)[1].mean())


def confusion(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict[str, int]:
    """tp/fp/tn/fn of predicting 'correct' when p >= threshold."""
    pred, y = np.asarray(p) >= threshold, np.asarray(y).astype(bool)
    return {"tp": int((pred & y).sum()), "fp": int((pred & ~y).sum()),
            "tn": int((~pred & ~y).sum()), "fn": int((~pred & y).sum())}


def summary(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, float]:
    """ECE, Brier, AUROC, AURC, accuracy (share correct) and n."""
    return {"ece": ece(p, y, bins), "brier": brier(p, y), "auroc": auroc(p, y), "aurc": aurc(p, y),
            "accuracy": float(np.mean(y)), "n": int(len(y))}


def bootstrap_ci(p: np.ndarray, y: np.ndarray, fn: Callable[[np.ndarray, np.ndarray], float], n_boot: int,
                 seed: int, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval of fn(p, y) over resampled rows."""
    p, y = np.asarray(p, float), np.asarray(y)
    rng = np.random.default_rng(seed)
    vals = [fn(p[i], y[i]) for i in (rng.integers(0, len(p), len(p)) for _ in range(n_boot))]
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))
