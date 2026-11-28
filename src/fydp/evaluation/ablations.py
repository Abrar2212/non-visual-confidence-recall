"""Feature-group ablations (RQ3): all features, each group removed, and image-only features."""
from __future__ import annotations

import pandas as pd

from fydp.evaluation.metrics import summary
from fydp.reliability.classifiers import make_classifiers
from fydp.reliability.cv import nested_oof
from fydp.reliability.features import FEATURES, GROUPS


def run_ablations(df: pd.DataFrame, classifier: str, cfg: dict) -> pd.DataFrame:
    """One row per variant with its out-of-fold metrics, using the chosen classifier."""
    rc = cfg["reliability"]
    model, grid = make_classifiers(cfg["seed"])[classifier]
    y, groups = df["correct"].to_numpy(int), df["session_id"].to_numpy()
    variants = {"all": FEATURES, **{f"-{g}": [f for f in FEATURES if f not in cols] for g, cols in GROUPS.items()},
                "image_only": GROUPS["image"]}
    rows = []
    for name, cols in variants.items():
        p = nested_oof(model, grid, df[cols].to_numpy(float), y, groups, rc["outer_folds"], rc["inner_folds"])
        rows.append({"variant": name, "n_features": len(cols), **summary(p, y, cfg["evaluation"]["ece_bins"])})
    return pd.DataFrame(rows)
