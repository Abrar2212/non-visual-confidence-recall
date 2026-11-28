"""Caption photos through a cache in memory.db keyed by model name + image bytes."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from fydp.db import store
from fydp.db.store import Photo
from fydp.models.base import VLMClient


def caption_key(model_name: str, path: str) -> str:
    """Cache key: changes when the model or the image content changes."""
    h = hashlib.sha1(model_name.encode())
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def caption_photos(con: sqlite3.Connection, captioner: VLMClient, photos: list[Photo]) -> dict[str, str]:
    """photo_id -> caption, calling the captioner only for images not cached yet."""
    out = {}
    for p in photos:
        key = caption_key(captioner.name, p.path)
        caption = store.cached_caption(con, key)
        if caption is None:
            caption = captioner.caption(p)
            store.cache_caption(con, key, caption)
        out[p.photo_id] = caption
    return out
