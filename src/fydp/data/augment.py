"""Scene-photo augmentation: degraded copies (blurred / dark / half-framed) whose retake is the clear original."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image

from fydp.data.quality import degrade
from fydp.db.store import Question
from fydp.paths import Paths


def augment_scene(questions: list[Question], paths: Paths, fraction: float, kinds: list[str],
                  seed: int) -> list[Question]:
    """New scene questions on degraded copies of a seeded `fraction` of scene photos (originals untouched)."""
    rng = np.random.default_rng(seed)
    out = []
    for q in questions:
        if not q.scene_photo or rng.random() >= fraction:
            continue
        kind = kinds[int(rng.integers(len(kinds)))]
        ref = f"{q.scene_photo}#{kind}"
        dst = paths.scene_file(ref)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(paths.scene_file(q.scene_photo)) as im:
            degrade(im.convert("RGB"), kind, rng).save(dst, quality=90)
        out.append(replace(q, question_id=f"{q.question_id}_aug_{kind}", scene_photo=ref, retake_photo=q.scene_photo))
    return out
