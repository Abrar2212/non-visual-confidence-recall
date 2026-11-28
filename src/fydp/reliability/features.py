"""The 10 reliability features (CLAUDE.md section 3), computed from phase-2 answer records only (never ground truth)."""
from __future__ import annotations

import math

import pandas as pd

from fydp.evaluation.matching import agree, conflict

FEATURES = ["image_quality", "visibility", "directness", "retrieval_score", "retrieval_margin", "freshness",
            "conflict", "consistency", "model_agreement", "is_memory"]

# RQ3: memory-specific features (freshness, conflict, retrieval margin) vs image-only features
GROUPS = {
    "image": ["image_quality", "visibility", "directness"],
    "memory": ["retrieval_margin", "freshness", "conflict"],
    "retrieval": ["retrieval_score"],
    "model": ["consistency", "model_agreement"],
    "route": ["is_memory"],
}
STAGES = ("initial", "verify")


def evidence_photo(stage: dict) -> dict | None:
    """The photo the model named (memory), else the first photo of the stage."""
    photos = stage["photos"]
    named = stage["joint"].get("evidence_photo")
    return next((p for p in photos if p["photo_id"] == named), photos[0] if photos else None)


def stage_features(record: dict, stage: str, other_answers: list[str]) -> dict[str, float]:
    """The 10 features of one stage; `other_answers` = the other VLMs' joint answers to the same stage."""
    s = record[stage]
    memory, joint = s["kind"] == "memory", s["joint"]
    ev = evidence_photo(s)
    scores = sorted((p["score"] for p in s["photos"]), reverse=True) if memory else []
    age_min = max(0.0, (record["query_time"] - ev["t"]) / 60.0) if memory and ev else 0.0
    return {
        "image_quality": ev["image_quality"] if ev else 0.0,
        "visibility": float(joint["visible"]),
        "directness": float(joint["directness"]),
        "retrieval_score": scores[0] if scores else 0.0,
        "retrieval_margin": scores[0] - scores[1] if len(scores) > 1 else (scores[0] if scores else 0.0),
        "freshness": math.log1p(age_min),
        "conflict": float(conflict(joint["answer"], s["per_photo"])) if memory else 0.0,
        "consistency": sum(agree(r, joint["answer"]) for r in s["reasks"]) / len(s["reasks"]) if s["reasks"] else 1.0,
        "model_agreement": (sum(agree(o, joint["answer"]) for o in other_answers) / len(other_answers)
                            if other_answers else 0.0),
        "is_memory": float(record["route"] == "memory"),
    }


def build_feature_table(records_by_model: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per (model, question, stage): ids, answer, self_conf (baseline only) + FEATURES."""
    joint = {(m, r["question_id"], st): r[st]["joint"]["answer"]
             for m, recs in records_by_model.items() for r in recs for st in STAGES if r.get(st)}
    rows = []
    for model, recs in records_by_model.items():
        for r in recs:
            for st in STAGES:
                if not r.get(st):
                    continue
                others = [joint[(m, r["question_id"], st)] for m in records_by_model
                          if m != model and (m, r["question_id"], st) in joint]
                rows.append({"model": model, "question_id": r["question_id"], "source_id": r["source_id"],
                             "session_id": r["session_id"], "stage": st, "answer": r[st]["joint"]["answer"],
                             "self_conf": float(r[st]["joint"]["confidence"]), **stage_features(r, st, others)})
    return pd.DataFrame(rows, columns=["model", "question_id", "source_id", "session_id", "stage", "answer",
                                       "self_conf", *FEATURES])
