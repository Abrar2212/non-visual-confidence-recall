"""IP-camera snapshots: one-off (live demo) and the 5-second capture loop that writes photos/<sid>/."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import requests


def snapshot(url: str, dst: Path, timeout_s: float = 10.0) -> Path:
    """Save one JPEG snapshot from the IP camera to `dst`; raises if the camera does not send a JPEG."""
    r = requests.get(url, timeout=timeout_s)
    r.raise_for_status()
    if r.content[:2] != b"\xff\xd8":  # JPEG magic; IP Webcam error pages are HTML
        raise ValueError(f"not a JPEG from {url} (content-type {r.headers.get('content-type')})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(r.content)
    return dst


def capture_loop(url: str, folder: Path, interval_s: float, timeout_s: float = 10.0,
                 max_shots: int | None = None) -> int:
    """Save a snapshot every `interval_s` seconds into `folder` with photos.csv; resumes a session."""
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "session.json"
    if not meta.exists():
        meta.write_text(json.dumps({"start_ts": time.time()}), encoding="utf-8")
    start = json.loads(meta.read_text(encoding="utf-8"))["start_ts"]
    index = folder / "photos.csv"
    new_file = not index.exists()
    saved = 0
    with open(index, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["photo_id", "t", "file"])
        while max_shots is None or saved < max_shots:
            t0 = time.time()
            t = round(t0 - start, 3)
            photo_id = f"{folder.name}_{int(t * 1000):010d}"
            try:
                snapshot(url, folder / f"{photo_id}.jpg", timeout_s)
            except (requests.RequestException, ValueError) as e:
                print(f"snapshot failed: {e}")
            else:
                writer.writerow([photo_id, t, f"{photo_id}.jpg"])
                f.flush()
                saved += 1
            time.sleep(max(0.0, interval_s - (time.time() - t0)))
    return saved
