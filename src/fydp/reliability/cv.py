"""Nested GroupKFold by session: inner folds pick hyper-parameters and fit Platt, outer folds give OOF P(correct)."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from fydp.reliability.calibration import apply_platt, fit_platt
from fydp.reliability.classifiers import score


def _inner_oof_scores(model: Pipeline, X: np.ndarray, y: np.ndarray, groups: np.ndarray, inner: int) -> np.ndarray:
    method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
    s = cross_val_predict(clone(model), X, y, groups=groups, cv=GroupKFold(inner), method=method)
    return s[:, 1] if s.ndim == 2 else s


def fit_calibrated(model: Pipeline, grid: dict, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   inner: int) -> tuple[Pipeline, LogisticRegression]:
    """Grid-search on inner folds, refit on all of X, and fit Platt on the inner out-of-fold scores."""
    search = GridSearchCV(clone(model), grid, cv=GroupKFold(inner), scoring="roc_auc")
    search.fit(X, y, groups=groups)
    platt = fit_platt(_inner_oof_scores(search.best_estimator_, X, y, groups, inner), y)
    return search.best_estimator_, platt


def nested_oof(model: Pipeline, grid: dict, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
               outer: int, inner: int) -> np.ndarray:
    """Out-of-fold calibrated P(correct) for every row; no row's session is ever seen while predicting it."""
    p = np.full(len(y), np.nan)
    for train, test in GroupKFold(outer).split(X, y, groups):
        est, platt = fit_calibrated(model, grid, X[train], y[train], groups[train], inner)
        p[test] = apply_platt(platt, score(est, X[test]))
    return p
