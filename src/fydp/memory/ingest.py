"""Phase 1: session photos -> quality, dedup, captions, repaired evidence -> memory.db."""
from __future__ import annotations

import pandas as pd
from PIL import Image

from fydp.data.augment import augment_photos
from fydp.data.ground_truth import load_ground_truth
from fydp.data.quality import hamming, measure
from fydp.db import store
from fydp.db.store import Photo
from fydp.memory.captioning import caption_photos
from fydp.models.registry import build_captioner
from fydp.paths import Paths


def read_session_photos(paths: Paths, sid: str) -> list[Photo]:
    """Photos listed in a session's photos.csv."""
    df = pd.read_csv(paths.photos_csv(sid), dtype={"photo_id": str, "file": str})
    return [Photo(r.photo_id, sid, float(r.t), str(paths.photos_dir(sid) / r.file)) for r in df.itertuples()]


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


def build_db(cfg: dict, augment: bool = False) -> dict[str, int]:
    """Rebuild memory.db from every session; returns counts."""
    paths, qc = Paths.from_config(cfg), cfg["quality"]
    photos = [p for sid in paths.sessions() for p in read_session_photos(paths, sid)]
    if not photos:
        raise ValueError(f"no photos under {paths.data / 'sessions'}")
    if augment:
        a = cfg["augment"]
        photos = augment_photos(photos, paths.augmented, a["fraction"], a["kinds"], cfg["seed"])
    for p in photos:
        with Image.open(p.path) as im:
            m = measure(im.convert("RGB"), qc["blur_ref"])
        p.blur, p.brightness, p.quality, p.phash = m["blur"], m["brightness"], m["quality"], m["phash"]
        p.usable = int(p.quality >= qc["min_quality"])
    dup = find_duplicates([p for p in photos if p.usable], qc["dedup_hamming"])
    for p in photos:
        p.dup_of = dup.get(p.photo_id)
    kept = [p for p in photos if p.usable and p.dup_of is None]

    con = store.connect(paths.db)
    try:
        store.reset(con)
        captions = caption_photos(con, build_captioner(cfg), kept)
        for p in kept:
            p.caption = captions[p.photo_id]
        store.write_photos(con, photos)
        n_evidence = 0
        if paths.ground_truth.exists():
            gt = load_ground_truth(paths.ground_truth)
            evidence = {r.qid: [x for x in r.evidence_ids.split(";") if x] for r in gt.itertuples()}
            repaired = repair_evidence(evidence, dup, {p.photo_id for p in photos if not p.usable})
            store.write_evidence(con, repaired)
            n_evidence = sum(1 for ids in repaired.values() if ids)
    finally:
        con.close()
    return {"photos": len(photos), "unusable": sum(1 - p.usable for p in photos), "duplicates": len(dup),
            "indexed": len(kept), "questions_with_evidence": n_evidence}
