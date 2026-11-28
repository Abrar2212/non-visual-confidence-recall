"""The single SQLite access point (journal_mode=DELETE so memory.db is safe to copy to/from Drive)."""
from __future__ import annotations

import sqlite3
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from fydp.db.schema import SCHEMA


@dataclass
class Photo:
    """One photo (memory frame or scene photo) and its quality metrics."""

    photo_id: str
    session_id: str
    t: float
    path: str
    blur: float = 0.0
    brightness: float = 0.0
    clipping: float = 0.0
    quality: float = 0.0
    sharpness_pct: float = 0.0
    image_quality: float = 0.0
    phash: str = ""
    usable: int = 1
    dup_of: str | None = None
    caption: str = ""


@dataclass(frozen=True)
class Question:
    """What the system may see about a question (no answer, no evidence)."""

    question_id: str
    source_id: str
    session_id: str
    query_time: float
    text: str
    scene_photo: str = ""
    retake_photo: str = ""


_PHOTO_COLS = [f.name for f in fields(Photo)]
_Q_COLS = ["question_id", "source_id", "session_id", "query_time", "question", "scene_photo", "retake_photo"]


def connect(path: str | Path) -> sqlite3.Connection:
    """Open memory.db (creating file and tables if needed)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA journal_mode=DELETE")
    con.executescript(SCHEMA)
    return con


def reset(con: sqlite3.Connection) -> None:
    """Clear photos, questions and evidence before a rebuild; the caption cache is kept."""
    for table in ("photos", "questions", "evidence"):
        con.execute(f"DELETE FROM {table}")
    con.commit()


def write_photos(con: sqlite3.Connection, photos: list[Photo]) -> None:
    """Insert or replace photo rows."""
    sql = f"INSERT OR REPLACE INTO photos ({','.join(_PHOTO_COLS)}) VALUES ({','.join('?' * len(_PHOTO_COLS))})"
    con.executemany(sql, [astuple(p) for p in photos])
    con.commit()


def load_photos(con: sqlite3.Connection, session_id: str | None = None, before_t: float | None = None,
                indexed_only: bool = True) -> list[Photo]:
    """Photos ordered by session and time; by default only usable, non-duplicate ones."""
    sql, args = f"SELECT {','.join(_PHOTO_COLS)} FROM photos WHERE 1=1", []
    if session_id is not None:
        sql += " AND session_id = ?"
        args.append(session_id)
    if before_t is not None:
        sql += " AND t <= ?"
        args.append(before_t)
    if indexed_only:
        sql += " AND usable = 1 AND dup_of IS NULL"
    return [Photo(*row) for row in con.execute(sql + " ORDER BY session_id, t, photo_id", args)]


def blur_values(con: sqlite3.Connection) -> list[float]:
    """Sorted sharpness of all memory photos (reference for the sharpness percentile)."""
    return [r[0] for r in con.execute("SELECT blur FROM photos ORDER BY blur")]


def sessions(con: sqlite3.Connection) -> list[str]:
    """Memory session ids present in the db, sorted."""
    return [r[0] for r in con.execute("SELECT DISTINCT session_id FROM photos ORDER BY session_id")]


def write_questions(con: sqlite3.Connection, questions: list[Question]) -> None:
    """Replace the questions table."""
    con.execute("DELETE FROM questions")
    con.executemany(f"INSERT INTO questions ({','.join(_Q_COLS)}) VALUES ({','.join('?' * len(_Q_COLS))})",
                    [(q.question_id, q.source_id, q.session_id, q.query_time, q.text, q.scene_photo, q.retake_photo)
                     for q in questions])
    con.commit()


def load_questions(con: sqlite3.Connection) -> list[Question]:
    """All questions (originals and augmented copies), in insertion order."""
    return [Question(*row) for row in con.execute(f"SELECT {','.join(_Q_COLS)} FROM questions ORDER BY rowid")]


def cached_caption(con: sqlite3.Connection, key: str) -> str | None:
    """Caption stored under `key`, or None."""
    row = con.execute("SELECT caption FROM caption_cache WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def cache_caption(con: sqlite3.Connection, key: str, caption: str) -> None:
    """Store a caption so the captioner is never called twice for the same image."""
    con.execute("INSERT OR REPLACE INTO caption_cache (key, caption) VALUES (?, ?)", (key, caption))
    con.commit()


def write_evidence(con: sqlite3.Connection, evidence: dict[str, list[str]]) -> None:
    """Replace the repaired evidence table."""
    con.execute("DELETE FROM evidence")
    con.executemany("INSERT INTO evidence (qid, photo_id) VALUES (?, ?)",
                    [(qid, pid) for qid, ids in evidence.items() for pid in ids])
    con.commit()


def load_evidence(con: sqlite3.Connection) -> dict[str, list[str]]:
    """qid -> evidence photo ids, in insertion order."""
    out: dict[str, list[str]] = {}
    for qid, pid in con.execute("SELECT qid, photo_id FROM evidence ORDER BY rowid"):
        out.setdefault(qid, []).append(pid)
    return out
