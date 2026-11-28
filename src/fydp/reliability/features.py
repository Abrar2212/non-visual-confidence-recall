"""The 10 reliability features, computed from a phase-2 answer record only (never from ground truth)."""
from __future__ import annotations

import math

import pandas as pd

from fydp.models.base import is_unknown, normalize_text

FEATURES = ["self_conf", "reask_agree", "photo_agree", "photo_support", "ret_top", "ret_margin",
            "quality_mean", "recency_log_min", "says_unknown", "answer_len"]

GROUPS = {
    "self": ["self_conf"],
    "consistency": ["reask_agree", "photo_agree", "photo_support"],
    "retrieval": ["ret_top", "ret_margin"],
    "photos": ["quality_mean", "recency_log_min"],
    "answer": ["says_unknown", "answer_len"],
}

_NO_PHOTO_AGE_MIN = 24 * 60.0  # recency when nothing was retrieved


def _mean(values: list[float], empty: float) -> float:
    return sum(values) / len(values) if values else empty


def stage_features(record: dict, stage: str) -> dict[str, float]:
    """Features of the `initial` (top-k photos) or `verify` (all retrieved photos) answer of a record."""
    ans = record[stage]
    n = record["k"] if stage == "initial" else len(record["retrieved"])
    photos, per_photo = record["retrieved"][:n], record["per_photo"][:n]
    a = normalize_text(ans["answer"])
    scores = [p["score"] for p in photos]
    newest = max((p["t"] for p in photos), default=None)
    age_min = _NO_PHOTO_AGE_MIN if newest is None else max(0.0, (record["t"] - newest) / 60.0)
    return {
        "self_conf": float(ans["confidence"]),
        "reask_agree": _mean([float(normalize_text(r) == a) for r in record["reasks"]], 1.0),
        "photo_agree": _mean([float(normalize_text(p) == a) for p in per_photo], 0.0),
        "photo_support": _mean([float(not is_unknown(p)) for p in per_photo], 0.0),
        "ret_top": scores[0] if scores else 0.0,
        "ret_margin": scores[0] - scores[1] if len(scores) > 1 else (scores[0] if scores else 0.0),
        "quality_mean": _mean([p["quality"] for p in photos], 0.0),
        "recency_log_min": math.log1p(age_min),
        "says_unknown": float(is_unknown(ans["answer"])),
        "answer_len": float(len(a.split())),
    }


def build_feature_table(records: list[dict]) -> pd.DataFrame:
    """One row per (question, stage): qid, session_id, stage, answer + FEATURES."""
    rows = [{"qid": r["qid"], "session_id": r["session_id"], "stage": stage, "answer": r[stage]["answer"],
             **stage_features(r, stage)} for r in records for stage in ("initial", "verify")]
    return pd.DataFrame(rows, columns=["qid", "session_id", "stage", "answer", *FEATURES])
