"""Nested GroupKFold by session: inner folds pick hyper-parameters (Brier) and fit Platt; outer folds give OOF P(correct)."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from fydp.reliability.calibration import apply_platt, fit_platt
from fydp.reliability.classifiers import score


def fit_calibrated(model: Pipeline, grid: dict, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   inner: int) -> tuple[Pipeline, LogisticRegression]:
    """Grid-search on inner folds (Brier), refit on all of X, fit Platt on the inner held-out scores only."""
    search = GridSearchCV(clone(model), grid, cv=GroupKFold(inner), scoring="neg_brier_score")
    search.fit(X, y, groups=groups)
    held_out = cross_val_predict(clone(search.best_estimator_), X, y, groups=groups, cv=GroupKFold(inner),
                                 method="predict_proba")[:, 1]
    return search.best_estimator_, fit_platt(held_out, y)


def nested_oof(model: Pipeline, grid: dict, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
               outer: int, inner: int) -> np.ndarray:
    """Out-of-fold calibrated P(correct) for every row; no row's group is ever seen while predicting it."""
    p = np.full(len(y), np.nan)
    for train, test in GroupKFold(outer).split(X, y, groups):
        est, platt = fit_calibrated(model, grid, X[train], y[train], groups[train], inner)
        p[test] = apply_platt(platt, score(est, X[test]))
    return p


def platt_oof(raw: np.ndarray, y: np.ndarray, groups: np.ndarray, outer: int) -> np.ndarray:
    """Baseline: one raw score (self-confidence, retrieval score) Platt-calibrated out of fold."""
    p = np.full(len(y), np.nan)
    for train, test in GroupKFold(outer).split(raw, y, groups):
        p[test] = apply_platt(fit_platt(raw[train], y[train]), raw[test])
    return p
