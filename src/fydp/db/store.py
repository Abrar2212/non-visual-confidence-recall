"""The single SQLite access point (journal_mode=DELETE so memory.db is safe to copy to/from Drive)."""
from __future__ import annotations

import sqlite3
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from fydp.db.schema import SCHEMA


@dataclass
class Photo:
    """One captured frame and what phase 1 learned about it."""

    photo_id: str
    session_id: str
    t: float
    path: str
    blur: float = 0.0
    brightness: float = 0.0
    quality: float = 0.0
    phash: str = ""
    usable: int = 1
    dup_of: str | None = None
    caption: str = ""


_COLS = [f.name for f in fields(Photo)]


def connect(path: str | Path) -> sqlite3.Connection:
    """Open memory.db (creating file and tables if needed)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA journal_mode=DELETE")
    con.executescript(SCHEMA)
    return con


def reset(con: sqlite3.Connection) -> None:
    """Clear photos and evidence before a rebuild; the caption cache is kept."""
    con.execute("DELETE FROM photos")
    con.execute("DELETE FROM evidence")
    con.commit()


def write_photos(con: sqlite3.Connection, photos: list[Photo]) -> None:
    """Insert or replace photo rows."""
    sql = f"INSERT OR REPLACE INTO photos ({','.join(_COLS)}) VALUES ({','.join('?' * len(_COLS))})"
    con.executemany(sql, [astuple(p) for p in photos])
    con.commit()


def load_photos(con: sqlite3.Connection, session_id: str | None = None, before_t: float | None = None,
                indexed_only: bool = True) -> list[Photo]:
    """Photos ordered by session and time; by default only usable, non-duplicate ones."""
    sql, args = f"SELECT {','.join(_COLS)} FROM photos WHERE 1=1", []
    if session_id is not None:
        sql += " AND session_id = ?"
        args.append(session_id)
    if before_t is not None:
        sql += " AND t <= ?"
        args.append(before_t)
    if indexed_only:
        sql += " AND usable = 1 AND dup_of IS NULL"
    return [Photo(*row) for row in con.execute(sql + " ORDER BY session_id, t, photo_id", args)]


def sessions(con: sqlite3.Connection) -> list[str]:
    """Session ids present in the db, sorted."""
    return [r[0] for r in con.execute("SELECT DISTINCT session_id FROM photos ORDER BY session_id")]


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
