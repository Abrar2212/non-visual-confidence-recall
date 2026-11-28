"""The 5 reliability classifiers and their hyper-parameter grids."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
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
        "svm": (_pipe(SVC(kernel="rbf")), {"clf__C": [0.5, 2.0, 8.0]}),
        "knn": (_pipe(KNeighborsClassifier()), {"clf__n_neighbors": [5, 15, 25]}),
    }


def score(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Uncalibrated score: P(correct) when the model has predict_proba, else the SVM margin."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
