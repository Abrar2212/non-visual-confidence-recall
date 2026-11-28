"""Phase 2: the initial stage and the VERIFY stage of every question (CLAUDE.md section 3).

Calls per stage: memory = 1 joint answer on the photos + 2 re-asks + 1 per photo (perphoto_cap = 2);
scene = 1 answer + 2 re-asks on the single photo. Records hold only what the system saw (no ground truth).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fydp.data.ground_truth import object_vocabulary, subject_of
from fydp.db import store
from fydp.db.store import Photo, Question
from fydp.memory.retrieval import RetrievalParams, load_params, mentions, rank
from fydp.models.base import VLMClient
from fydp.models.registry import build_answerers
from fydp.paths import Paths
from fydp.pipeline.frame_adjust import prepare_frame
from fydp.pipeline.router import route
from fydp.reliability.features import evidence_photo

Scored = list[tuple[Photo, float]]


def run_calls(client: VLMClient, q: Question, photos: Scored, memory: bool, a: dict) -> dict:
    """One stage: the joint answer, re-asks and (memory only) per-photo answers."""
    imgs, qt = [p for p, _ in photos], (q.query_time if memory else None)
    return {
        "kind": "memory" if memory else "scene",
        "photos": [{"photo_id": p.photo_id, "t": p.t, "score": s, "quality": p.quality,
                    "image_quality": p.image_quality} for p, s in photos],
        "joint": client.answer(q.text, imgs, 0, qt).to_dict(),
        "reasks": [client.answer(q.text, imgs, i + 1, qt).answer for i in range(a["n_reask"])],
        "per_photo": [client.answer(q.text, [p], 0, qt).answer for p in imgs[:a["perphoto_cap"]]] if memory else [],
    }


def memory_ranked(con: sqlite3.Connection, q: Question, params: RetrievalParams) -> Scored:
    """All indexed photos of the session taken at or before the question, best first."""
    return rank(store.load_photos(con, q.session_id, before_t=q.query_time), q.text, q.query_time, params)


def verify_photos(ranked: Scored, stage: dict, k: int, newer_cap: int, subject: str | None) -> Scored:
    """Memory VERIFY evidence: newer photos whose caption names the question's script object, taken after the
    current evidence photo (newest first), + the top-2K photos. No subject -> top-2K only."""
    ev = evidence_photo(stage)
    ev_t = ev["t"] if ev else float("-inf")
    top = ranked[:2 * k]
    in_top = {p.photo_id for p, _ in top}
    newer = sorted(((p, s) for p, s in ranked if p.photo_id not in in_top and p.t > ev_t and mentions(p.caption, subject)),
                   key=lambda ps: (-ps[0].t, ps[0].photo_id))[:newer_cap]
    return newer + top


def scene_frame(paths: Paths, ref: str, q: Question, qc: dict, sorted_blur: list[float]) -> Photo:
    """A scene photo reference ('<group>/<file>[#kind]' or a path) as a measured, exposure-fixed Photo."""
    return prepare_frame(paths.scene_file(ref), f"scene:{ref}", q.session_id, q.query_time, paths.frames, qc, sorted_blur)


def answer_question(client: VLMClient, con: sqlite3.Connection, q: Question, cfg: dict, params: RetrievalParams,
                    sorted_blur: list[float], verify: bool = True, vocab: set[str] = frozenset()) -> dict:
    """Both stages of one question (the verify stage is stored even when the initial p would not need it).

    `vocab` = the session script's object/person names, used to find the question's subject for VERIFY.
    """
    paths, a = Paths.from_config(cfg), cfg["answering"]
    record = {"question_id": q.question_id, "source_id": q.source_id, "session_id": q.session_id,
              "question": q.text, "query_time": q.query_time, "route": route(q.text), "skip_verify": not verify,
              "initial": None, "verify": None}
    if q.scene_photo:  # scene pipeline: the question comes with its photo (and recorded retake)
        frame = scene_frame(paths, q.scene_photo, q, cfg["quality"], sorted_blur)
        record["initial"] = run_calls(client, q, [(frame, 0.0)], False, a)
        if verify and q.retake_photo:
            retake = scene_frame(paths, q.retake_photo, q, cfg["quality"], sorted_blur)
            record["verify"] = run_calls(client, q, [(retake, 0.0)], False, a)
    else:
        ranked = memory_ranked(con, q, params)
        record["initial"] = run_calls(client, q, ranked[:params.k], True, a)
        if verify:
            subject = subject_of(q.text, set(vocab))
            wider = verify_photos(ranked, record["initial"], params.k, a["verify_newer_cap"], subject)
            record["verify"] = run_calls(client, q, wider, True, a)
    return record


def load_answers(path: Path) -> list[dict]:
    """Records from an answers.jsonl (a re-run question keeps its last record)."""
    latest: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                latest[r["question_id"]] = r
    return list(latest.values())


def run_models(cfg: dict, limit: int | None = None, skip_verify: bool = False, fresh: bool = False) -> dict[str, int]:
    """Every answerer on every question -> results/p2/<model>/answers.jsonl. Resumable: done questions are skipped."""
    paths = Paths.from_config(cfg)
    params = load_params(cfg)
    con = store.connect(paths.db)
    done_counts = {}
    try:
        questions = store.load_questions(con)[:limit]
        sorted_blur = store.blur_values(con)
        vocab = {sid: object_vocabulary(paths, sid) for sid in {q.session_id for q in questions}}
        for client in build_answerers(cfg):
            out = paths.answers(client.name)
            out.parent.mkdir(parents=True, exist_ok=True)
            if fresh and out.exists():
                out.unlink()
            done = {r["question_id"] for r in load_answers(out) if skip_verify or not r["skip_verify"]} if out.exists() else set()
            todo = [q for q in questions if q.question_id not in done]
            with open(out, "a", encoding="utf-8") as f:
                for i, q in enumerate(todo, 1):
                    f.write(json.dumps(answer_question(client, con, q, cfg, params, sorted_blur, not skip_verify,
                                                            vocab[q.session_id])) + "\n")
                    f.flush()  # resumable after a Colab disconnect
                    print(f"  {client.name}: {i}/{len(todo)}", end="\r", flush=True)
            print()
            done_counts[client.name] = len(todo)
    finally:
        con.close()
    return done_counts
