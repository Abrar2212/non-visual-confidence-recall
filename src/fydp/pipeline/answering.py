"""Phase 2: per question, retrieve photos, then the initial answer, re-asks, per-photo calls and the verify stage.

Records hold only what the system saw (no ground truth), so phase 3 features cannot leak labels.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fydp.data.ground_truth import Question, load_questions
from fydp.db import store
from fydp.db.store import Photo
from fydp.memory.retrieval import RetrievalParams, load_params, rank
from fydp.models.base import VLMClient, normalize_text
from fydp.models.registry import build_answerers
from fydp.paths import Paths


def retrieve(con: sqlite3.Connection, q: Question, params: RetrievalParams, k_verify: int) -> list[tuple[Photo, float]]:
    """Top `k_verify` photos of the question's session taken at or before it was asked."""
    return rank(store.load_photos(con, q.session_id, before_t=q.t), q.text, q.t, params)[:k_verify]


def initial_stage(client: VLMClient, q: Question, retrieved: list[tuple[Photo, float]], k: int,
                  n_reask: int) -> dict:
    """Answer from the top-k photos, plus re-asks and one call per photo (for consistency features)."""
    photos = [p for p, _ in retrieved[:k]]
    first = client.answer(q.text, photos)
    return {
        "qid": q.qid, "session_id": q.session_id, "t": q.t, "question": q.text, "k": len(photos),
        "retrieved": [{"photo_id": p.photo_id, "t": p.t, "score": s, "quality": p.quality} for p, s in retrieved],
        "initial": {"answer": first.answer, "confidence": first.confidence},
        "reasks": [client.answer(q.text, photos, variant=i + 1).answer for i in range(n_reask)],
        "per_photo": [client.answer(q.text, [p]).answer for p in photos],
    }


def verify_stage(client: VLMClient, q: Question, record: dict, retrieved: list[tuple[Photo, float]]) -> dict:
    """Re-check the initial answer with all retrieved photos (and per-photo calls for the extra ones)."""
    photos = [p for p, _ in retrieved]
    record["per_photo"] += [client.answer(q.text, [p]).answer for p in photos[record["k"]:]]
    v = client.answer(q.text, photos, candidate=record["initial"]["answer"])
    record["verify"] = {"answer": v.answer, "confidence": v.confidence}
    return record


def last_seen_t(record: dict, stage: str) -> float | None:
    """Time of the newest photo whose own answer agrees with the stage's answer."""
    n = record["k"] if stage == "initial" else len(record["retrieved"])
    a = normalize_text(record[stage]["answer"])
    ts = [p["t"] for p, ans in zip(record["retrieved"][:n], record["per_photo"][:n]) if normalize_text(ans) == a]
    return max(ts) if ts else None


def load_answers(path: Path) -> list[dict]:
    """Records from an answers.jsonl."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_models(cfg: dict) -> dict[str, int]:
    """Run every answerer on every ground-truth question; writes results/p2/<model>/answers.jsonl."""
    paths, a = Paths.from_config(cfg), cfg["answering"]
    params = load_params(cfg)
    questions = load_questions(paths.ground_truth)
    con = store.connect(paths.db)
    done = {}
    try:
        for client in build_answerers(cfg):
            out = paths.answers(client.name)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                for i, q in enumerate(questions, 1):
                    retrieved = retrieve(con, q, params, a["k_verify"])
                    record = verify_stage(client, q, initial_stage(client, q, retrieved, params.k, a["n_reask"]),
                                          retrieved)
                    f.write(json.dumps(record) + "\n")
                    print(f"  {client.name}: {i}/{len(questions)}", end="\r", flush=True)
            print()
            done[client.name] = len(questions)
    finally:
        con.close()
    return done
