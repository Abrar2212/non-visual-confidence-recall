"""The 5 reliability classifiers (CLAUDE.md section 3) and their hyper-parameter grids."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _pipe(clf) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def make_classifiers(seed: int) -> dict[str, tuple[Pipeline, dict]]:
    """name -> (unfitted pipeline, grid for GridSearchCV)."""
    return {
        "logreg": (_pipe(LogisticRegression(max_iter=2000)), {"clf__C": [0.1, 1.0, 10.0]}),
        "rf": (_pipe(RandomForestClassifier(n_estimators=100, random_state=seed)),
               {"clf__max_depth": [3, 6, None], "clf__min_samples_leaf": [1, 5]}),
        "gb": (_pipe(GradientBoostingClassifier(random_state=seed)),
               {"clf__n_estimators": [50, 150], "clf__max_depth": [2, 3]}),
        "svm": (_pipe(SVC(kernel="rbf", probability=True, random_state=seed)), {"clf__C": [0.5, 2.0, 8.0]}),
        "mlp": (_pipe(MLPClassifier(max_iter=2000, random_state=seed)),
                {"clf__hidden_layer_sizes": [(16,), (32, 16)], "clf__alpha": [1e-3, 1e-2]}),
    }


def score(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Uncalibrated P(correct) from a fitted classifier."""
    return model.predict_proba(X)[:, 1]
