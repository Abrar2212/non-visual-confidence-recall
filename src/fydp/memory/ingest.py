"""Phase 1: photos -> quality, dedup, captions; questions (+ augmented scene copies); repaired evidence -> memory.db."""
from __future__ import annotations

import pandas as pd
from PIL import Image

from fydp.data.augment import augment_scene
from fydp.data.ground_truth import load_ground_truth, load_questions, session_photos
from fydp.data.quality import hamming, image_quality, measure, percentile
from fydp.db import store
from fydp.db.store import Photo
from fydp.memory.captioning import caption_photos
from fydp.models.registry import build_captioner
from fydp.paths import Paths


def read_session_photos(paths: Paths, sid: str) -> list[Photo]:
    """Photos of a session, with times on the script clock."""
    return [Photo(r.photo_id, sid, float(r.t), r.path) for r in session_photos(paths, sid).itertuples()]


def measure_photo(p: Photo, qc: dict, sorted_blur: list[float]) -> Photo:
    """Fill a photo's quality metrics; the sharpness percentile is taken against `sorted_blur`."""
    with Image.open(p.path) as im:
        m = measure(im.convert("RGB"), qc)
    p.blur, p.brightness, p.clipping, p.quality, p.phash = m["blur"], m["brightness"], m["clipping"], m["quality"], m["phash"]
    p.sharpness_pct = percentile(p.blur, sorted_blur)
    p.image_quality = image_quality(p.sharpness_pct, p.brightness, p.clipping)
    return p


def find_duplicates(photos: list[Photo], max_hamming: int) -> dict[str, str]:
    """Map each near-duplicate to the previous kept photo of its session (consecutive-frame dedup)."""
    dup, last = {}, {}
    for p in sorted(photos, key=lambda p: (p.session_id, p.t, p.photo_id)):
        kept = last.get(p.session_id)
        if kept is not None and hamming(p.phash, kept.phash) <= max_hamming:
            dup[p.photo_id] = kept.photo_id
        else:
            last[p.session_id] = p
    return dup


def repair_evidence(evidence: dict[str, list[str]], dup_of: dict[str, str], dropped: set[str]) -> dict[str, list[str]]:
    """Point evidence at kept photos: duplicates -> their kept photo, unusable photos removed."""
    out = {}
    for qid, ids in evidence.items():
        fixed: list[str] = []
        for pid in ids:
            pid = dup_of.get(pid, pid)
            if pid not in dropped and pid not in fixed:
                fixed.append(pid)
        out[qid] = fixed
    return out


def _write_stats(paths: Paths, photos: list[Photo], gt: pd.DataFrame, n_augmented: int) -> None:
    df = pd.DataFrame([{"session_id": p.session_id, "unusable": 1 - p.usable, "duplicate": int(p.dup_of is not None)}
                       for p in photos])
    per = df.groupby("session_id").agg(photos=("unusable", "size"), unusable=("unusable", "sum"),
                                       duplicates=("duplicate", "sum")).reset_index()
    per["kept"] = per.photos - per.unusable - per.duplicates
    per.to_csv(paths.phase(1) / "sessions_dedup.csv", index=False)
    counts = gt["type"].value_counts().rename_axis("type").reset_index(name="questions")
    counts = pd.concat([counts, pd.DataFrame([{"type": "scene (augmented copies)", "questions": n_augmented}])])
    counts.to_csv(paths.phase(1) / "question_counts.csv", index=False)
    tags = gt["difficulty_tags"].str.split(";").explode()
    tags[tags != ""].value_counts().rename_axis("tag").reset_index(name="questions").to_csv(
        paths.phase(1) / "difficulty_tags.csv", index=False)


def build_db(cfg: dict, augment: bool = False) -> dict[str, int]:
    """Rebuild memory.db from every session and ground_truth.csv; returns counts."""
    paths, qc = Paths.from_config(cfg), cfg["quality"]
    photos = [p for sid in paths.sessions() for p in read_session_photos(paths, sid)]
    if not photos:
        raise ValueError(f"no photos under {paths.data / 'photos'}")
    for p in photos:
        measure_photo(p, qc, [])
    sorted_blur = sorted(p.blur for p in photos)
    for p in photos:
        p.sharpness_pct = percentile(p.blur, sorted_blur)
        p.image_quality = image_quality(p.sharpness_pct, p.brightness, p.clipping)
        p.usable = int(p.quality >= qc["min_quality"])
    dup = find_duplicates([p for p in photos if p.usable], qc["dedup_hamming"])
    for p in photos:
        p.dup_of = dup.get(p.photo_id)
    kept = [p for p in photos if p.usable and p.dup_of is None]

    gt = load_ground_truth(paths.ground_truth)
    questions = load_questions(paths.ground_truth)
    augmented = []
    if augment:
        a = cfg["augment"]
        augmented = augment_scene(questions, paths, a["fraction"], a["kinds"], cfg["seed"])
    evidence = {r.question_id: [x for x in r.evidence_photo_ids.split(";") if x] for r in gt.itertuples()}
    repaired = repair_evidence(evidence, dup, {p.photo_id for p in photos if not p.usable})

    con = store.connect(paths.db)
    try:
        store.reset(con)
        captions = caption_photos(con, build_captioner(cfg), kept)
        for p in kept:
            p.caption = captions[p.photo_id]
        store.write_photos(con, photos)
        store.write_questions(con, questions + augmented)
        store.write_evidence(con, repaired)
    finally:
        con.close()
    _write_stats(paths, photos, gt, len(augmented))
    return {"photos": len(photos), "unusable": sum(1 - p.usable for p in photos), "duplicates": len(dup),
            "indexed": len(kept), "questions": len(questions), "augmented": len(augmented),
            "with_evidence": sum(1 for ids in repaired.values() if ids)}
