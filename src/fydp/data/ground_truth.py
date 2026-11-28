"""Ground truth from scripted sessions + scene questions (rules in CLAUDE.md section 5).

Memory: answer = latest event for the question's subject before the ask time; evidence = photos from that
event to +evidence_window_s. Scene: answers come from scene_questions.csv; retake = <id>_retake.jpg.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

from fydp.data.quality import brightness, to_gray
from fydp.db.store import Question
from fydp.paths import Paths

GT_COLUMNS = ["question_id", "session_id", "question", "type", "query_time", "answer", "evidence_photo_ids",
              "difficulty_tags", "scene_photo", "retake_photo"]
EVENTS_FOR = {"location": ("place", "move"), "state": ("state",), "person": ("person_enter",)}
_YESNO_START = {"is", "are", "was", "were", "did", "do", "does", "has", "have"}
_CLOCK = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}:\d{2}(?::\d{2})?)")


def words(text: str) -> list[str]:
    """Lowercase word tokens."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def is_yesno(question: str) -> bool:
    """Questions starting with is/are/was/did/... expect yes or no."""
    w = words(question)
    return bool(w) and w[0] in _YESNO_START


def read_script(path: Path) -> tuple[pd.DataFrame, datetime | None]:
    """Events with t in seconds, plus the clock start from a '# 2026-12-01 10:00' first line (None if absent)."""
    with open(path, encoding="utf-8") as f:
        first = f.readline()
    comment = first.lstrip().startswith("#")
    m = _CLOCK.search(first) if comment else None
    start = None
    if m:
        fmt = "%Y-%m-%d %H:%M:%S" if m.group(2).count(":") == 2 else "%Y-%m-%d %H:%M"
        start = datetime.strptime(f"{m.group(1)} {m.group(2)}", fmt)
    df = pd.read_csv(path, skiprows=1 if comment else 0, keep_default_na=False, dtype=str)
    for col in ("event", "object", "value", "note"):
        df[col] = df[col].str.strip() if col in df else ""
    df["t"] = df["t_min"].astype(float) * 60.0
    return df.sort_values("t", kind="stable").reset_index(drop=True), start


def photo_offset_s(paths: Paths, sid: str, script_start: datetime | None) -> float:
    """Seconds to add to capture times so they line up with script time (0 when either clock is unknown)."""
    meta = paths.session_json(sid)
    if script_start is None or not meta.exists():
        return 0.0
    return json.loads(meta.read_text(encoding="utf-8"))["start_ts"] - script_start.timestamp()


def session_photos(paths: Paths, sid: str) -> pd.DataFrame:
    """photo_id, t (seconds on the script clock), path of a session's captured photos."""
    start = read_script(paths.script_csv(sid))[1] if paths.script_csv(sid).exists() else None
    df = pd.read_csv(paths.photos_csv(sid), dtype={"photo_id": str, "file": str})
    df["t"] = df["t"].astype(float) + photo_offset_s(paths, sid, start)
    df["path"] = [str(paths.photos_dir(sid) / f) for f in df["file"]]
    return df[["photo_id", "t", "path"]]


def subject_of(question: str, names: set[str]) -> str | None:
    """The longest scripted object/person name that appears in the question."""
    padded = f" {' '.join(words(question))} "
    for name in sorted(names, key=lambda n: (-len(n), n)):
        if words(name) and f" {' '.join(words(name))} " in padded:
            return name
    return None


def object_vocabulary(paths: Paths, sid: str) -> set[str]:
    """Object and person names in a session's script (empty when there is no script)."""
    if not paths.script_csv(sid).exists():
        return set()
    return set(read_script(paths.script_csv(sid))[0]["object"]) - {""}


_ANYONE = {"anyone", "anybody", "someone", "somebody"}


def person_event(question: str, events: pd.DataFrame, ask: float) -> pd.Series | None:
    """The person_enter that makes the answer 'yes' (None = 'no').

    Present tense ("Is Rafi here?", "Is anyone with me?"): entered before the ask and no person_leave
    between that enter and the ask. Past tense ("Was/Did Rafi ..."): any person_enter before the ask.
    "anyone"/"someone" = any scripted person.
    """
    people = set(events.loc[events["event"].isin(["person_enter", "person_leave"]), "object"]) - {""}
    who = subject_of(question, people)
    if who is None and not _ANYONE & set(words(question)):
        return None
    mine = events[events["object"].isin(people if who is None else {who}) & (events["t"] < ask)]
    enters = mine[mine["event"] == "person_enter"]
    if words(question)[0] in ("is", "are"):
        leaves = mine[mine["event"] == "person_leave"]
        enters = enters[[not ((leaves["object"] == e.object) & (leaves["t"] > e.t)).any() for e in enters.itertuples()]]
    return None if enters.empty else enters.iloc[-1]


def evidence_window(photos: pd.DataFrame, event_t: float, ask_t: float, window_s: float) -> list[str]:
    """Photos from the event until `window_s` later, never after the question."""
    end = min(event_t + window_s, ask_t)
    sel = photos[(photos["t"] >= event_t) & (photos["t"] <= end)]
    return sel.sort_values("t", kind="stable")["photo_id"].astype(str).tolist()


def _mean_brightness(photos: pd.DataFrame, ids: list[str]) -> float:
    values = []
    for path in photos.set_index("photo_id").loc[ids, "path"]:
        with Image.open(path) as im:
            values.append(brightness(to_gray(im)))
    return sum(values) / len(values)


def memory_row(sid: str, q: dict, events: pd.DataFrame, photos: pd.DataFrame, g: dict, dark: float) -> dict:
    """One ground-truth row for a scripted memory question (location | state | person)."""
    qtype, ask = str(q["type"]).strip(), float(q["ask_t_min"]) * 60.0
    if qtype not in EVENTS_FOR:
        raise ValueError(f"{q['q_id']}: type must be location, state or person, not {qtype!r}")
    row = {"question_id": str(q["q_id"]), "session_id": sid, "question": q["question"], "type": qtype,
           "query_time": ask, "answer": "no" if qtype == "person" else "", "evidence_photo_ids": "",
           "difficulty_tags": "person" if qtype == "person" else "", "scene_photo": "", "retake_photo": ""}
    if qtype == "person":
        ev = person_event(q["question"], events, ask)
        if ev is None:
            return row
        mine, answer = events[events["object"] == ev["object"]], "yes"
    else:
        subj = subject_of(q["question"], set(events["object"]) - {""})
        mine = events[events["object"] == subj]
        hit = mine[mine["event"].isin(EVENTS_FOR[qtype]) & (mine["t"] < ask)]
        if subj is None or hit.empty:
            return row
        ev = hit.iloc[-1]
        yes = set(words(ev["value"])) <= set(words(q["question"]))
        answer = ("yes" if yes else "no") if is_yesno(q["question"]) else ev["value"]
    evidence = evidence_window(photos, float(ev["t"]), ask, g["evidence_window_s"])
    tags = []
    if int(((mine["event"] == "move") & (mine["t"] < ask)).sum()) >= 2:
        tags.append("moved_twice")
    if ask - float(ev["t"]) >= g["long_gap_s"]:
        tags.append("long_gap")
    if mine["note"].str.contains("lookalike", case=False).any():
        tags.append("lookalike")
    if evidence and _mean_brightness(photos, evidence) < dark:
        tags.append("dark")
    if qtype == "person":
        tags.append("person")
    row.update(answer=answer, evidence_photo_ids=";".join(evidence), difficulty_tags=";".join(tags))
    return row


def scene_rows(paths: Paths) -> list[dict]:
    """Ground-truth rows from scene_questions.csv (q_id, group, photo, question, answer)."""
    if not paths.scene_questions.exists():
        return []
    rows = []
    for r in pd.read_csv(paths.scene_questions, keep_default_na=False, dtype=str).itertuples():
        photo = Path(r.photo)
        retake = f"{r.group}/{photo.stem}_retake{photo.suffix}"
        rows.append({"question_id": r.q_id, "session_id": r.group, "question": r.question, "type": "scene",
                     "query_time": 0.0, "answer": r.answer, "evidence_photo_ids": "", "difficulty_tags": "",
                     "scene_photo": f"{r.group}/{r.photo}",
                     "retake_photo": retake if paths.scene_file(retake).exists() else ""})
    return rows


def build_ground_truth(cfg: dict) -> pd.DataFrame:
    """Ground truth for every scripted session plus the scene questions."""
    paths, g = Paths.from_config(cfg), cfg["ground_truth"]
    rows = []
    for sid in paths.script_sessions():
        if not paths.photos_csv(sid).exists():
            raise FileNotFoundError(f"{sid} has a script but no {paths.photos_csv(sid)}")
        events = read_script(paths.script_csv(sid))[0]
        photos = session_photos(paths, sid)
        questions = pd.read_csv(paths.questions_csv(sid), keep_default_na=False, dtype=str)
        rows += [memory_row(sid, q, events, photos, g, cfg["quality"]["dark_brightness"])
                 for q in questions.to_dict("records")]
    return pd.DataFrame(rows + scene_rows(paths), columns=GT_COLUMNS)


def write_ground_truth(cfg: dict) -> pd.DataFrame:
    """Build data/ground_truth.csv."""
    df = build_ground_truth(cfg)
    if df.empty:
        raise ValueError(f"no questions found under {Paths.from_config(cfg).scripts}")
    df.to_csv(Paths.from_config(cfg).ground_truth, index=False)
    return df


def load_ground_truth(path: Path) -> pd.DataFrame:
    """ground_truth.csv with text columns kept as strings ('' not NaN)."""
    return pd.read_csv(path, keep_default_na=False, dtype={c: str for c in GT_COLUMNS if c != "query_time"})


def load_questions(path: Path) -> list[Question]:
    """Questions only: reads no answer, type or evidence columns, so nothing downstream can leak them."""
    df = pd.read_csv(path, usecols=["question_id", "session_id", "query_time", "question", "scene_photo",
                                    "retake_photo"], keep_default_na=False, dtype=str)
    return [Question(r.question_id, r.question_id, r.session_id, float(r.query_time), r.question, r.scene_photo,
                     r.retake_photo) for r in df.itertuples()]
