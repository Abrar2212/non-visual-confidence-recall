"""Ground truth from session scripts + questions: latest event before the ask, evidence window, tags."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fydp.paths import Paths

GT_COLUMNS = ["qid", "session_id", "t", "question", "qtype", "object", "gt_answer", "event_t",
              "evidence_ids", "tags"]


@dataclass(frozen=True)
class Question:
    """What the system is allowed to see about a question (no answer, no evidence)."""

    qid: str
    session_id: str
    t: float
    text: str


def latest_event(events: pd.DataFrame, obj: str, ask_t: float) -> pd.Series | None:
    """The last scripted event for `obj` strictly before `ask_t` (a later row wins a time tie)."""
    ev = events[(events["object"] == obj) & (events["t"] < ask_t)]
    return None if ev.empty else ev.sort_values("t", kind="stable").iloc[-1]


def evidence_window(photos: pd.DataFrame, event_t: float, ask_t: float, window_s: float) -> list[str]:
    """Photos from the event until `window_s` later, never after the question."""
    end = min(event_t + window_s, ask_t)
    sel = photos[(photos["t"] >= event_t) & (photos["t"] <= end)]
    return sel.sort_values("t", kind="stable")["photo_id"].astype(str).tolist()


def gt_row(session_id: str, index: int, q: dict, events: pd.DataFrame, photos: pd.DataFrame,
           window_s: float, stale_s: float) -> dict:
    """One ground-truth row for question `q` of a session."""
    obj, ask_t = str(q["object"]).strip(), float(q["t"])
    qtype = str(q.get("qtype") or "where").strip()
    row = {"qid": str(q.get("qid") or f"{session_id}_q{index:03d}"), "session_id": session_id, "t": ask_t,
           "question": q["question"], "qtype": qtype, "object": obj, "gt_answer": "", "event_t": "",
           "evidence_ids": "", "tags": "unanswerable"}
    ev = latest_event(events, obj, ask_t)
    if ev is None:
        return row
    tags = []
    if int(((events["object"] == obj) & (events["t"] < ask_t)).sum()) > 1:
        tags.append("moved")
    if ask_t - float(ev["t"]) > stale_s:
        tags.append("stale")
    evidence = evidence_window(photos, float(ev["t"]), ask_t, window_s)
    if not evidence:
        tags.append("no_evidence")
    loc = str(ev["location"]).strip()
    if qtype == "yesno":
        answer = "yes" if loc == str(q.get("location") or "").strip() else "no"
    else:
        answer = loc
    row.update(gt_answer=answer, event_t=float(ev["t"]), evidence_ids=";".join(evidence), tags=";".join(tags))
    return row


def build_ground_truth(paths: Paths, window_s: float, stale_s: float) -> pd.DataFrame:
    """Ground truth for every session that has a questions.csv."""
    rows = []
    for sid in paths.sessions():
        if not paths.questions_csv(sid).exists():
            continue
        events = pd.read_csv(paths.script_csv(sid))
        photos = pd.read_csv(paths.photos_csv(sid), dtype={"photo_id": str})
        questions = pd.read_csv(paths.questions_csv(sid), keep_default_na=False)
        for i, q in enumerate(questions.to_dict("records")):
            rows.append(gt_row(sid, i, q, events, photos, window_s, stale_s))
    return pd.DataFrame(rows, columns=GT_COLUMNS)


def write_ground_truth(cfg: dict) -> pd.DataFrame:
    """Build data/ground_truth.csv from the session scripts and questions."""
    paths, g = Paths.from_config(cfg), cfg["ground_truth"]
    df = build_ground_truth(paths, g["evidence_window_s"], g["stale_s"])
    if df.empty:
        raise ValueError(f"no questions.csv found under {paths.data / 'sessions'}")
    df.to_csv(paths.ground_truth, index=False)
    return df


def load_ground_truth(path: Path) -> pd.DataFrame:
    """ground_truth.csv with text columns kept as strings ('' not NaN)."""
    return pd.read_csv(path, keep_default_na=False, dtype={c: str for c in GT_COLUMNS if c not in ("t", "event_t")})


def load_questions(path: Path) -> list[Question]:
    """Questions only: reads no answer or evidence columns, so nothing downstream can leak them."""
    df = pd.read_csv(path, usecols=["qid", "session_id", "t", "question"], keep_default_na=False,
                     dtype={"qid": str, "session_id": str, "question": str})
    return [Question(r.qid, r.session_id, float(r.t), r.question) for r in df.itertuples()]
