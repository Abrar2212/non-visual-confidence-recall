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


def accuracy_by_type_plot(table: pd.DataFrame, path: Path) -> None:
    """Grouped bar chart of initial accuracy by question type for each answerer."""
    piv = table.pivot(index="type", columns="model", values="accuracy").fillna(0.0)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(len(piv.index))
    w = 0.8 / max(1, len(piv.columns))
    for i, col in enumerate(piv.columns):
        ax.bar(x + (i - (len(piv.columns) - 1) / 2) * w, piv[col].to_numpy(float), width=w, label=str(col))
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index)
    ax.set(ylabel="accuracy", ylim=(0, 1))
    ax.legend(fontsize=8)
    _save(fig, path)


def confusion_matrix_plot(tp: int, fp: int, tn: int, fn: int, title: str, path: Path) -> None:
    """Annotated 2x2 confusion matrix for predicted-correct vs actual-correct."""
    mat = np.array([[tn, fp], [fn, tp]], dtype=int)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1], labels=["pred wrong", "pred right"])
    ax.set_yticks([0, 1], labels=["true wrong", "true right"])
    ax.set_title(title, fontsize=10)
    thresh = mat.max() / 2.0 if mat.max() else 0.0
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(mat[r, c]), ha="center", va="center",
                    color="white" if mat[r, c] > thresh else "black", fontsize=11)
    _save(fig, path)


def router_confusion_plot(y_true: list[str], y_pred: list[str], path: Path) -> None:
    """Annotated confusion matrix of expected vs predicted route labels."""
    labels = sorted(set(y_true) | set(y_pred))
    idx = {lab: i for i, lab in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        mat[idx[t], idx[p]] += 1
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=20)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set(xlabel="predicted route", ylabel="expected route", title="Router confusion")
    thresh = mat.max() / 2.0 if mat.max() else 0.0
    for r in range(len(labels)):
        for c in range(len(labels)):
            ax.text(c, r, str(mat[r, c]), ha="center", va="center",
                    color="white" if mat[r, c] > thresh else "black", fontsize=10)
    _save(fig, path)
