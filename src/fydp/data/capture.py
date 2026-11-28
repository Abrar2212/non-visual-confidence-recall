"""IP-camera snapshot loop: save frames and photos.csv into a session folder."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import requests


def capture_loop(url: str, session_dir: Path, interval_s: float, timeout_s: float = 10.0,
                 max_shots: int | None = None) -> int:
    """Poll `url` for JPEG snapshots every `interval_s` seconds; returns frames saved. Resumes a session."""
    photos_dir = session_dir / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    meta = session_dir / "session.json"
    if not meta.exists():
        meta.write_text(json.dumps({"start_ts": time.time()}), encoding="utf-8")
    start = json.loads(meta.read_text(encoding="utf-8"))["start_ts"]
    index = session_dir / "photos.csv"
    new_file = not index.exists()
    saved = 0
    with open(index, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["photo_id", "t", "file"])
        while max_shots is None or saved < max_shots:
            t0 = time.time()
            try:
                r = requests.get(url, timeout=timeout_s)
                r.raise_for_status()
            except requests.RequestException as e:
                print(f"snapshot failed: {e}")
            else:
                if r.content[:2] == b"\xff\xd8":  # JPEG magic; skip error pages
                    t = round(t0 - start, 3)
                    photo_id = f"{session_dir.name}_{int(t * 1000):010d}"
                    (photos_dir / f"{photo_id}.jpg").write_bytes(r.content)
                    writer.writerow([photo_id, t, f"{photo_id}.jpg"])
                    f.flush()
                    saved += 1
                else:
                    print(f"not a JPEG from {url} (content-type {r.headers.get('content-type')})")
            time.sleep(max(0.0, interval_s - (time.time() - t0)))
    return saved
