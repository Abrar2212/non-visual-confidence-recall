"""CREATE TABLE statements for memory.db."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    photo_id      TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL,
    t             REAL NOT NULL,   -- seconds since the session script started
    path          TEXT NOT NULL,
    blur          REAL,            -- Laplacian variance (sharpness)
    brightness    REAL,
    clipping      REAL,            -- share of clipped black/white pixels
    quality       REAL,            -- absolute usability score (sharpness x exposure)
    sharpness_pct REAL,            -- sharpness percentile among all memory photos
    image_quality REAL,            -- reliability feature: sharpness_pct x exposure x (1 - clipping)
    phash         TEXT,
    usable        INTEGER,         -- 0 = below quality.min_quality, never indexed
    dup_of        TEXT,            -- kept photo this one near-duplicates
    caption       TEXT
);
CREATE INDEX IF NOT EXISTS photos_session_t ON photos (session_id, t);

-- what the system may see about each question: no answers, no evidence
CREATE TABLE IF NOT EXISTS questions (
    question_id  TEXT PRIMARY KEY,
    source_id    TEXT NOT NULL,    -- original question (augmented scene copies point to it)
    session_id   TEXT NOT NULL,    -- memory session or scene group (the CV group)
    query_time   REAL NOT NULL,
    question     TEXT NOT NULL,
    scene_photo  TEXT,             -- '' for memory questions
    retake_photo TEXT
);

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
