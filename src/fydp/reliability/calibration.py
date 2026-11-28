"""Platt scaling: a 1-D logistic regression from classifier score to P(correct)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def fit_platt(scores: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Fit Platt scaling on held-out scores (needs both correct and wrong examples)."""
    if len(np.unique(y)) < 2:
        raise ValueError("Platt scaling needs both correct and wrong answers in the training fold")
    return LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(scores, dtype=float).reshape(-1, 1), y)


def apply_platt(platt: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    """Calibrated P(correct) for raw scores."""
    return platt.predict_proba(np.asarray(scores, dtype=float).reshape(-1, 1))[:, 1]
