"""Scene-photo augmentation: replace a seeded fraction of photos with degraded copies."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from fydp.data.quality import degrade
from fydp.db.store import Photo


def augment_photos(photos: list[Photo], out_dir: Path, fraction: float, kinds: list[str],
                   seed: int) -> list[Photo]:
    """Return photos where a `fraction` point to a degraded copy saved in `out_dir` (originals untouched)."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for p in photos:
        if rng.random() < fraction:
            kind = kinds[int(rng.integers(len(kinds)))]
            with Image.open(p.path) as im:
                img = degrade(im.convert("RGB"), kind, rng)
            dst = out_dir / f"{p.photo_id}_{kind}.jpg"
            img.save(dst, quality=90)
            p = replace(p, path=str(dst))
        out.append(p)
    return out
