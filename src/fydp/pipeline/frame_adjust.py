"""Scene frame: quality gate (measure) + frame adjustment (exposure fix) before the VLM sees it."""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

from fydp.data.quality import brightness, exposure, fix_exposure, to_gray
from fydp.db.store import Photo
from fydp.memory.ingest import measure_photo


def prepare_frame(path: str | Path, photo_id: str, session_id: str, t: float, out_dir: Path, qc: dict,
                  sorted_blur: list[float]) -> Photo:
    """Measured scene Photo; badly exposed frames are gamma-corrected into `out_dir` first."""
    with Image.open(path) as im:
        img = im.convert("RGB")
    if exposure(brightness(to_gray(img))) < 1.0:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', photo_id)}_adjusted.jpg"
        fix_exposure(img).save(path, quality=92)
    return measure_photo(Photo(photo_id, session_id, t, str(path)), qc, sorted_blur)
