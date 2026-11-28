"""One live assistant turn: route -> scene or memory pipeline -> controller -> spoken reply."""
from __future__ import annotations

import json
import sqlite3
import time

import joblib
import pandas as pd

from fydp.data.ground_truth import Question
from fydp.db import store
from fydp.db.store import Photo
from fydp.decision.controller import Thresholds, decide
from fydp.decision.responses import off_topic_reply, retake_message, spoken_reply
from fydp.memory.retrieval import load_params
from fydp.models.base import VLMClient
from fydp.models.registry import build_answerers
from fydp.paths import Paths
from fydp.pipeline.answering import initial_stage, last_seen_t, retrieve, verify_stage
from fydp.pipeline.frame_adjust import check_frame
from fydp.pipeline.router import question_kind, route
from fydp.reliability.calibration import apply_platt
from fydp.reliability.classifiers import score
from fydp.reliability.features import stage_features


def _now(paths: Paths, con: sqlite3.Connection, session_id: str) -> float:
    meta = paths.session_json(session_id)
    if meta.exists():  # live capture session: real elapsed time
        return time.time() - json.loads(meta.read_text(encoding="utf-8"))["start_ts"]
    photos = store.load_photos(con, session_id, indexed_only=False)
    return photos[-1].t if photos else 0.0


def _memory(cfg: dict, paths: Paths, con: sqlite3.Connection, client: VLMClient, q: Question, th: Thresholds) -> str:
    params = load_params(cfg)
    retrieved = retrieve(con, q, params, cfg["answering"]["k_verify"])
    record = initial_stage(client, q, retrieved, params.k, cfg["answering"]["n_reask"])
    saved = joblib.load(paths.p3(client.name) / "final_model.joblib")

    def p_correct(stage: str) -> float:
        x = pd.DataFrame([stage_features(record, stage)])[saved["features"]].to_numpy(float)
        return float(apply_platt(saved["platt"], score(saved["model"], x))[0])

    def run_verify() -> float:
        verify_stage(client, q, record, retrieved)
        return p_correct("verify")

    d = decide(p_correct("initial"), th, run_verify)
    seen = last_seen_t(record, d.stage)
    return spoken_reply(d, record[d.stage]["answer"], question_kind(q.text), None if seen is None else (q.t - seen) / 60)


def _scene(cfg: dict, paths: Paths, con: sqlite3.Connection, client: VLMClient, q: Question, th: Thresholds,
           image: str | None) -> str:
    if image is None:
        frames = store.load_photos(con, q.session_id, before_t=q.t, indexed_only=False)
        if not frames:
            return retake_message("no_frame")
        image = frames[-1].path
    qc = cfg["quality"]
    frame = check_frame(image, paths.live, qc["blur_ref"], qc["min_quality"])
    if not frame.usable:
        return retake_message(frame.reason)
    ans = client.answer(q.text, [Photo("live", q.session_id, q.t, frame.path, quality=frame.quality)])
    return spoken_reply(decide(ans.confidence, th), ans.answer, "scene")


def reply(cfg: dict, text: str, session_id: str | None = None, at: float | None = None, model: str | None = None,
          image: str | None = None) -> str:
    """The spoken reply to one question (memory answers need phases 1-4 to have run for `model`)."""
    kind = route(text)
    if kind == "off-topic":
        return off_topic_reply()
    paths = Paths.from_config(cfg)
    clients = {c.name: c for c in build_answerers(cfg)}
    client = clients[model] if model else next(iter(clients.values()))
    th = Thresholds(**{k: v for k, v in json.loads((paths.p4(client.name) / "thresholds.json").read_text(
        encoding="utf-8")).items() if k in ("answer", "qualify", "verify")})
    con = store.connect(paths.db)
    try:
        session_id = session_id or store.sessions(con)[-1]
        q = Question("live", session_id, _now(paths, con, session_id) if at is None else at, text)
        if kind == "scene":
            return _scene(cfg, paths, con, client, q, th, image)
        return _memory(cfg, paths, con, client, q, th)
    finally:
        con.close()
