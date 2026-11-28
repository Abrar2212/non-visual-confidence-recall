"""Feature-group ablations: drop one group at a time and redo nested CV with the chosen classifier."""
from __future__ import annotations

import pandas as pd

from fydp.evaluation.metrics import summary
from fydp.reliability.classifiers import make_classifiers
from fydp.reliability.cv import nested_oof
from fydp.reliability.features import FEATURES, GROUPS


def run_ablations(df: pd.DataFrame, classifier: str, cfg: dict) -> pd.DataFrame:
    """One row per variant ('all', '-self', '-consistency', ...) with its OOF metrics."""
    rc = cfg["reliability"]
    model, grid = make_classifiers(cfg["seed"])[classifier]
    y, groups = df["correct"].to_numpy(int), df["session_id"].to_numpy()
    rows = []
    for drop in [None, *GROUPS]:
        cols = [f for f in FEATURES if drop is None or f not in GROUPS[drop]]
        p = nested_oof(model, grid, df[cols].to_numpy(float), y, groups, rc["outer_folds"], rc["inner_folds"])
        rows.append({"variant": "all" if drop is None else f"-{drop}", "n_features": len(cols),
                     **summary(p, y, cfg["evaluation"]["ece_bins"])})
    return pd.DataFrame(rows)
