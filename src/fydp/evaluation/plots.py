"""All figures (PNG): reliability diagram, risk-coverage, ablations, decisions."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fydp.evaluation.metrics import risk_coverage  # noqa: E402


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def reliability_diagram(curves: dict[str, tuple[np.ndarray, np.ndarray]], bins: int, path: Path) -> None:
    """Accuracy vs mean P(correct) per bin, one line per method."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect")
    for label, (p, y) in curves.items():
        p, y = np.asarray(p, float), np.asarray(y, float)
        idx = np.minimum((p * bins).astype(int), bins - 1)
        pts = [(p[idx == b].mean(), y[idx == b].mean()) for b in range(bins) if (idx == b).any()]
        ax.plot(*zip(*pts), "o-", label=label)
    ax.set(xlabel="predicted P(correct)", ylabel="observed accuracy", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    _save(fig, path)


def risk_coverage_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    """Error rate vs coverage when answering the most confident questions first."""
    fig, ax = plt.subplots(figsize=(5, 4))
    for label, (p, y) in curves.items():
        ax.plot(*risk_coverage(p, y), label=label)
    ax.set(xlabel="coverage", ylabel="risk (error rate)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    _save(fig, path)


def ablation_plot(table: pd.DataFrame, path: Path) -> None:
    """AUROC per ablation variant."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(table["variant"], table["auroc"], color="tab:blue")
    ax.set(ylabel="AUROC", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=30)
    _save(fig, path)


def decision_plot(matrix: pd.DataFrame, path: Path) -> None:
    """Correct vs wrong answers behind each controller outcome."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(matrix["label"], matrix["correct"], color="tab:green", label="answer was correct")
    ax.bar(matrix["label"], matrix["wrong"], bottom=matrix["correct"], color="tab:red", label="answer was wrong")
    ax.set(ylabel="questions")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=8)
    _save(fig, path)
