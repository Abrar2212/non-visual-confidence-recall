"""Synthetic sessions (scripts, photos, questions) for a no-GPU end-to-end run with mock models."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
from PIL import Image

from fydp.data.quality import degrade
from fydp.paths import Paths

LOCATIONS = ["kitchen table", "sofa", "desk", "bed", "kitchen counter", "shelf", "bathroom sink", "chair"]
OBJECTS = ["keys", "wallet", "phone", "glasses", "remote", "mug", "medicine", "charger"]
NEVER_PLACED = ["umbrella", "passport"]  # asked about but never put anywhere -> unanswerable
_PLURAL = {"keys", "glasses"}
_LOC_RGB = [(200, 170, 120), (90, 110, 160), (150, 120, 90), (180, 180, 210),
            (210, 200, 190), (120, 90, 70), (220, 230, 235), (140, 160, 120)]
_OBJ_RGB = [(255, 215, 0), (139, 69, 19), (20, 20, 20), (0, 180, 255),
            (60, 60, 60), (255, 255, 255), (255, 0, 80), (0, 200, 0)]
_W, _H = 128, 96


def render(view: str, objects: list[str], rng: np.random.Generator) -> Image.Image:
    """A flat 'room' colour per location with one coloured block per visible object, plus sensor noise."""
    arr = np.empty((_H, _W, 3))
    arr[:] = _LOC_RGB[LOCATIONS.index(view)]
    arr *= np.linspace(0.8, 1.1, _W)[None, :, None]
    for o in objects:
        j = OBJECTS.index(o)
        x, y = 8 + (j % 4) * 30, 10 + (j // 4) * 45
        arr[y:y + 30, x:x + 22] = _OBJ_RGB[j]
    arr += rng.normal(0.0, 6.0, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _pick(rng: np.random.Generator, items: list[str]) -> str:
    return items[int(rng.integers(len(items)))]


def _session(rng: np.random.Generator, sid: str, s: dict, out_dir) -> tuple[list, list, list, list]:
    duration = s["duration_min"] * 60.0
    placed = [str(o) for o in rng.choice(OBJECTS, size=5, replace=False)]
    events = [(round(float(rng.uniform(0, 90)), 1), o, _pick(rng, LOCATIONS)) for o in placed]
    for _ in range(int(rng.integers(4, 8))):
        events.append((round(float(rng.uniform(120, duration - 60)), 1), _pick(rng, placed), _pick(rng, LOCATIONS)))
    events.sort()

    photos, truth, where, view, forced, ev_i = [], [], {}, LOCATIONS[0], 0, 0
    for k, t in enumerate(np.arange(s["photo_every_s"], duration + 1e-9, s["photo_every_s"])):
        t, moved_to = float(t), []
        while ev_i < len(events) and events[ev_i][0] <= t:
            where[events[ev_i][1]] = events[ev_i][2]
            moved_to.append(events[ev_i][2])
            ev_i += 1
        if moved_to:  # the user just put something down: the camera looks there for a few frames
            view, forced = moved_to[-1], 2
        elif forced:
            forced -= 1
        elif rng.random() > 0.6:
            view = _pick(rng, LOCATIONS)
        visible = [o for o in placed if where.get(o) == view and rng.random() < 0.85]
        img = render(view, visible, rng)
        if rng.random() < s["degrade_fraction"]:
            img = degrade(img, _pick(rng, ["blur", "dark"]), rng)
        photo_id = f"{sid}_p{k:03d}"
        img.save(out_dir / f"{photo_id}.jpg", quality=90)
        photos.append((photo_id, t, f"{photo_id}.jpg"))
        truth.append((photo_id, view, ";".join(visible)))

    questions = []
    for _ in range(s["questions_per_session"]):
        ask_t = round(float(rng.uniform(300, duration)), 1)
        obj = _pick(rng, NEVER_PLACED) if rng.random() < 0.12 else _pick(rng, placed)
        before = [e for e in events if e[1] == obj and e[0] < ask_t]
        current = before[-1][2] if before else None
        verb = "are" if obj in _PLURAL else "is"
        if rng.random() < 0.3:
            loc = current if current and rng.random() < 0.5 else _pick(rng, LOCATIONS)
            questions.append((ask_t, f"{verb.capitalize()} my {obj} on the {loc}?", obj, "yesno", loc))
        else:
            text = _pick(rng, [f"Where did I leave my {obj}?", f"Where {verb} my {obj}?", f"Where did I put my {obj}?"])
            questions.append((ask_t, text, obj, "where", ""))
    return events, photos, truth, sorted(questions)


def make_synthetic(cfg: dict) -> dict[str, int]:
    """Write synthetic sessions into cfg paths.data (refuses to touch a folder with real data)."""
    paths, s = Paths.from_config(cfg), cfg["synthetic"]
    if paths.data.exists() and any(paths.data.iterdir()) and not paths.synthetic_truth.exists():
        raise RuntimeError(f"{paths.data} holds non-synthetic data; refusing to overwrite. Use configs/synthetic.yaml.")
    shutil.rmtree(paths.data / "sessions", ignore_errors=True)
    paths.data.mkdir(parents=True, exist_ok=True)
    paths.synthetic_truth.touch()  # marks the folder as synthetic even if this run is interrupted
    rng = np.random.default_rng(cfg["seed"])
    all_truth, n_photos, n_questions = [], 0, 0
    for i in range(s["n_sessions"]):
        sid = f"s{i + 1:02d}"
        paths.photos_dir(sid).mkdir(parents=True, exist_ok=True)
        events, photos, truth, questions = _session(rng, sid, s, paths.photos_dir(sid))
        pd.DataFrame(events, columns=["t", "object", "location"]).to_csv(paths.script_csv(sid), index=False)
        pd.DataFrame(photos, columns=["photo_id", "t", "file"]).to_csv(paths.photos_csv(sid), index=False)
        pd.DataFrame(questions, columns=["t", "question", "object", "qtype", "location"]).to_csv(
            paths.questions_csv(sid), index=False)
        all_truth += truth
        n_photos, n_questions = n_photos + len(photos), n_questions + len(questions)
    pd.DataFrame(all_truth, columns=["photo_id", "view", "objects"]).to_csv(paths.synthetic_truth, index=False)
    return {"sessions": s["n_sessions"], "photos": n_photos, "questions": n_questions}
