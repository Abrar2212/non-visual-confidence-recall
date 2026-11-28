"""CREATE TABLE statements for memory.db."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    photo_id   TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    t          REAL NOT NULL,      -- seconds since session start
    path       TEXT NOT NULL,
    blur       REAL,
    brightness REAL,
    quality    REAL,
    phash      TEXT,
    usable     INTEGER,            -- 0 = below quality.min_quality, never indexed
    dup_of     TEXT,               -- kept photo this one near-duplicates
    caption    TEXT
);
CREATE INDEX IF NOT EXISTS photos_session_t ON photos (session_id, t);

-- ground-truth evidence after dedup/quality repair (used only to tune and score retrieval)
CREATE TABLE IF NOT EXISTS evidence (
    qid      TEXT NOT NULL,
    photo_id TEXT NOT NULL,
    PRIMARY KEY (qid, photo_id)
);

CREATE TABLE IF NOT EXISTS caption_cache (
    key     TEXT PRIMARY KEY,      -- sha1(model name + image bytes)
    caption TEXT NOT NULL
);
"""
