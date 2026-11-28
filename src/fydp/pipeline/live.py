"""One live demo turn: route -> scene or memory stage -> calibrated p -> controller (VERIFY once) -> spoken reply."""
from __future__ import annotations

import json
import time
from typing import Callable

import joblib
import numpy as np

from fydp.data.capture import snapshot
from fydp.data.ground_truth import object_vocabulary, subject_of
from fydp.db import store
from fydp.db.store import Question
from fydp.decision.controller import Thresholds, decide
from fydp.decision.responses import (NO_PHOTO, VERIFY_MEMORY, VERIFY_SCENE, off_topic_reply, qualify_reason,
                                     spoken_reply)
from fydp.memory.retrieval import load_params
from fydp.models.registry import build_answerers
from fydp.paths import Paths
from fydp.pipeline.answering import memory_ranked, run_calls, scene_frame, verify_photos
from fydp.pipeline.router import route
from fydp.reliability.calibration import apply_platt
from fydp.reliability.classifiers import score
from fydp.reliability.features import evidence_photo, stage_features


def question_now(cfg: dict, text: str, session_id: str | None = None, at: float | None = None,
                 image: str = "") -> Question:
    """A live question: memory time = --at, else now on the session clock, else the session's last photo."""
    paths = Paths.from_config(cfg)
    con = store.connect(paths.db)
    try:
        session_id = session_id or (store.sessions(con) or ["live"])[-1]
        if at is None:
            meta = paths.session_json(session_id)
            photos = store.load_photos(con, session_id, indexed_only=False)
            at = (time.time() - json.loads(meta.read_text(encoding="utf-8"))["start_ts"] if meta.exists()
                  else photos[-1].t if photos else 0.0)
    finally:
        con.close()
    return Question("live", "live", session_id, float(at), text, image, "")


def question_by_id(cfg: dict, qid: str) -> Question:
    """A stored question (e.g. S03_Q02), including its scene photo and retake."""
    con = store.connect(Paths.from_config(cfg).db)
    try:
        q = next((q for q in store.load_questions(con) if q.question_id == qid), None)
    finally:
        con.close()
    if q is None:
        raise KeyError(f"no question {qid!r} in memory.db (run p1_build_db.py)")
    return q


def answer_live(cfg: dict, q: Question, vlm: str | None = None, agreement: bool = True, ipcam: bool = False,
                say: Callable[[str], None] = print) -> str:
    """The spoken reply; needs phases 1-4 for `vlm` (final_<vlm>.joblib, thresholds.json)."""
    kind = "scene" if q.scene_photo else route(q.text)
    if kind == "off-topic":
        return off_topic_reply()
    paths, a = Paths.from_config(cfg), cfg["answering"]
    clients = {c.name: c for c in build_answerers(cfg)}
    client = clients[vlm] if vlm else next(iter(clients.values()))
    others = [c for c in clients.values() if c is not client] if agreement else []
    saved = joblib.load(paths.final_model(client.name))
    th_json = json.loads((paths.p4(client.name) / "thresholds.json").read_text(encoding="utf-8"))
    th = Thresholds(th_json["tau_A"], th_json["tau_Q"])
    url, timeout = cfg["capture"].get("ipcam_url"), cfg["capture"]["timeout_s"]
    record = {"query_time": q.query_time, "route": route(q.text)}
    feats: dict[str, dict] = {}
    con = store.connect(paths.db)
    try:
        sorted_blur, params, memory = store.blur_values(con), load_params(cfg), kind == "memory"

        def p_of(stage: str, photos) -> float:
            record[stage] = run_calls(client, q, photos, memory, a)
            imgs = [p for p, _ in photos]
            other = [o.answer(q.text, imgs, 0, q.query_time if memory else None).answer for o in others]
            feats[stage] = f = stage_features(record, stage, other)
            if not agreement:  # no other models at demo time: use the training mean
                f["model_agreement"] = saved["means"]["model_agreement"]
            x = np.array([[f[name] for name in saved["features"]]])
            return float(apply_platt(saved["platt"], score(saved["model"], x))[0])

        def shot() -> str:
            dst = paths.live / f"{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            return str(snapshot(url, dst, timeout))

        if memory:
            ranked = memory_ranked(con, q, params)
            p = p_of("initial", ranked[:params.k])

            def verify() -> float:
                say(VERIFY_MEMORY)
                subject = subject_of(q.text, object_vocabulary(paths, q.session_id))
                return p_of("verify", verify_photos(ranked, record["initial"], params.k, a["verify_newer_cap"], subject))
        else:
            ref = q.scene_photo or (shot() if ipcam and url else "")
            if not ref:
                return NO_PHOTO
            p = p_of("initial", [(scene_frame(paths, ref, q, cfg["quality"], sorted_blur), 0.0)])
            retake_ref = q.retake_photo

            def verify() -> float:
                say(VERIFY_SCENE)
                new = shot() if ipcam and url else retake_ref
                return p_of("verify", [(scene_frame(paths, new, q, cfg["quality"], sorted_blur), 0.0)])

        can_verify = memory or (ipcam and url) or bool(q.retake_photo)
        d = decide(p, th, verify if can_verify else None)
    finally:
        con.close()
    stage = record[d.stage]
    ev = evidence_photo(stage)
    minutes = (q.query_time - ev["t"]) / 60.0 if memory and ev else None
    return spoken_reply(d, stage["joint"]["answer"], q.text, memory, minutes, qualify_reason(feats[d.stage]))

