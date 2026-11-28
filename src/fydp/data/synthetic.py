"""SYNTHETIC DEMO DATA in the real formats (CLAUDE.md section 5), for a no-GPU run with mock models.

Writes photos/<sid>/, scripts_sessions/<sid>_script.csv + _questions.csv, scene/<group>/ with
<id>_retake.jpg, scripts_sessions/scene_questions.csv, and synthetic_truth.csv (read only by mock models).
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
from PIL import Image

from fydp.data.quality import degrade
from fydp.paths import Paths

LOCATIONS = ["desk", "kitchen shelf", "bag", "sofa", "kitchen table", "bed", "dark corner"]
OBJECTS = ["keys", "wallet", "phone", "glasses", "remote", "mug"]
STATE_OBJECTS = {"bottle": ("closed", "open"), "lamp": ("off", "on")}   # initial, changed
PEOPLE = ["Rafi", "Nadia"]
SCENE_TARGETS = [("What colour is this?", ["red", "blue", "green", "yellow"]),
                 ("What is this?", ["mug", "phone", "book", "bottle"]),
                 ("Is the light on?", ["yes", "no"]),
                 ("What does the label say?", ["milk", "sugar", "salt", "rice"])]
_RGB = {"desk": (150, 120, 90), "kitchen shelf": (200, 170, 120), "bag": (90, 70, 60), "sofa": (90, 110, 160),
        "kitchen table": (210, 200, 190), "bed": (180, 180, 210), "dark corner": (35, 35, 40)}
_OBJ_RGB = [(255, 215, 0), (139, 69, 19), (20, 20, 20), (0, 180, 255), (60, 60, 60), (255, 255, 255),
            (0, 200, 0), (255, 120, 0)]
_W, _H = 128, 96


def _pick(rng: np.random.Generator, items: list) -> object:
    return items[int(rng.integers(len(items)))]


def render(view: str, objects: dict[str, str], people: list[str], rng: np.random.Generator) -> Image.Image:
    """A flat 'room' colour per place, one block per visible object (brighter when on/open), a bar per person."""
    arr = np.empty((_H, _W, 3))
    arr[:] = _RGB.get(view, (128, 128, 128))
    arr *= np.linspace(0.8, 1.1, _W)[None, :, None]
    names = OBJECTS + list(STATE_OBJECTS)
    for o, state in objects.items():
        j = names.index(o)
        x, y = 6 + (j % 4) * 30, 8 + (j // 4) * 44
        arr[y:y + 28, x:x + 20] = np.array(_OBJ_RGB[j]) * (1.0 if state in ("", "on", "open") else 0.6)
    for k, _ in enumerate(people):
        arr[10:90, 110 - 8 * k:116 - 8 * k] = (230, 180, 150)
    arr += rng.normal(0.0, 6.0, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _script(rng: np.random.Generator, duration_min: float) -> list[tuple]:
    """(t_min, event, object, value, note) rows covering every difficulty in CLAUDE.md section 5."""
    objs = [str(o) for o in rng.choice(OBJECTS, size=4, replace=False)]
    rows = [(round(float(rng.uniform(0, 0.8)), 1), "place", o, _pick(rng, LOCATIONS[:-1]), "") for o in objs]
    rows[0] = rows[0][:4] + ("lookalike",)
    for o, (first, _) in STATE_OBJECTS.items():
        rows += [(0.0, "place", o, _pick(rng, ["desk", "kitchen table"]), ""), (0.1, "state", o, first, "")]
    twice = objs[1]
    rows += [(round(float(rng.uniform(2, 4)), 1), "move", twice, _pick(rng, LOCATIONS), "moved 1st time"),
             (round(float(rng.uniform(8, 10)), 1), "move", twice, _pick(rng, LOCATIONS), "moved 2nd time"),
             (round(float(rng.uniform(4, 7)), 1), "move", objs[2], "dark corner", "dark corner")]
    who = _pick(rng, PEOPLE)
    enter = round(float(rng.uniform(2, 6)), 1)
    rows += [(enter, "person_enter", who, "", "consent given"),
             (round(enter + float(rng.uniform(2, 4)), 1), "person_leave", who, "", "")]
    for o, (_, changed) in STATE_OBJECTS.items():
        rows.append((round(float(rng.uniform(5, 11)), 1), "state", o, changed, ""))
    rows.append((float(duration_min), "end", "", "", ""))
    return sorted(rows, key=lambda r: r[0])


def _photos(rng: np.random.Generator, sid: str, script: list[tuple], s: dict, out_dir) -> tuple[list, list]:
    where, states, present, view, forced, i = {}, {}, set(), LOCATIONS[0], 0, 0
    photos, truth = [], []
    for k, t in enumerate(np.arange(s["photo_every_s"], s["duration_min"] * 60 + 1e-9, s["photo_every_s"])):
        t, looked = float(t), []
        while i < len(script) and script[i][0] * 60 <= t:
            _, event, obj, value, _ = script[i]
            if event in ("place", "move"):
                where[obj] = value
                looked.append(value)
            elif event == "state":
                states[obj] = value
                looked.append(where.get(obj, view))
            elif event == "person_enter":
                present.add(obj)
            elif event == "person_leave":
                present.discard(obj)
            i += 1
        if looked:  # the wearer looks at the object 10-15 s after each event
            view, forced = looked[-1], 2
        elif forced:
            forced -= 1
        elif rng.random() > 0.85:
            view = _pick(rng, LOCATIONS)
        visible = {o: states.get(o, "") for o, loc in where.items() if loc == view and rng.random() < 0.85}
        people = [p for p in sorted(present) if rng.random() < 0.5]
        img = render(view, visible, people, rng)
        if rng.random() < s["degrade_fraction"]:
            img = degrade(img, _pick(rng, ["blur", "dark"]), rng)
        photo_id = f"{sid}_{k:04d}"
        img.save(out_dir / f"{photo_id}.jpg", quality=90)
        photos.append((photo_id, t, f"{photo_id}.jpg"))
        truth.append((photo_id, view, ";".join(f"{o}={v}" if v else o for o, v in sorted(visible.items())),
                      ";".join(people), ""))
    return photos, truth


def _questions(rng: np.random.Generator, sid: str, script: list[tuple], s: dict) -> list[tuple]:
    rows, n = [], s["questions"]
    placed = sorted({r[2] for r in script if r[1] == "place" and r[2] in OBJECTS})
    for _ in range(n["location"]):
        obj, ask = _pick(rng, placed), round(float(rng.uniform(1.5, s["duration_min"])), 1)
        verb = "are" if obj in ("keys", "glasses") else "is"
        if rng.random() < 0.3:
            loc = _pick(rng, LOCATIONS)
            text = f"{verb.capitalize()} my {obj} {'in' if loc in ('bag', 'dark corner') else 'on'} the {loc}?"
        else:
            text = _pick(rng, [f"Where did I leave my {obj}?", f"Where {verb} my {obj}?"])
        rows.append((ask, "location", text))
    for _ in range(n["state"]):
        obj = _pick(rng, sorted(STATE_OBJECTS))
        rows.append((round(float(rng.uniform(1, s["duration_min"])), 1), "state",
                     f"Is the {obj} {_pick(rng, list(STATE_OBJECTS[obj]))}?"))
    for _ in range(n["person"]):
        who = _pick(rng, PEOPLE)
        rows.append((round(float(rng.uniform(1, s["duration_min"])), 1), "person",
                     _pick(rng, [f"Was {who} here?", f"Did {who} come in?",          # past tense
                                 f"Is {who} here?", "Is anyone with me?"])))     # present tense
    rows.sort()
    return [(f"{sid}_Q{i + 1:02d}", t, kind, text) for i, (t, kind, text) in enumerate(rows)]


def _scene_group(rng: np.random.Generator, group: str, s: dict, out_dir) -> tuple[list, list]:
    questions, truth = [], []
    for j in range(s["photos_per_group"]):
        question, answers = _pick(rng, SCENE_TARGETS)
        answer, view = _pick(rng, answers), _pick(rng, LOCATIONS[:-1])
        target = {"mug": "mug", "phone": "phone"}.get(answer, "keys")
        name = f"{group}_{j + 1:02d}.jpg"
        img = render(view, {target: ""}, [], rng)
        if j < s["degraded_per_group"]:
            img = degrade(img, _pick(rng, ["blur", "dark", "half"]), rng)
        img.save(out_dir / name, quality=90)
        render(view, {target: ""}, [], rng).save(out_dir / name.replace(".jpg", "_retake.jpg"), quality=90)
        questions.append((f"{group}_Q{j + 1:02d}", group, name, question, answer))
        truth += [(f"scene:{group}/{name}", "", "", "", answer),
                  (f"scene:{group}/{name.replace('.jpg', '_retake.jpg')}", "", "", "", answer)]
    return questions, truth


def make_synthetic(cfg: dict) -> dict[str, int]:
    """Write SYNTHETIC DEMO DATA into cfg paths.data (refuses to touch a folder with real data)."""
    paths, s = Paths.from_config(cfg), cfg["synthetic"]
    if paths.data.exists() and any(paths.data.iterdir()) and not paths.synthetic_truth.exists():
        raise RuntimeError(f"{paths.data} holds non-synthetic data; refusing to overwrite. Use configs/synthetic.yaml.")
    for sub in ("photos", "scene", "scripts_sessions"):
        shutil.rmtree(paths.data / sub, ignore_errors=True)
    paths.scripts.mkdir(parents=True, exist_ok=True)
    paths.synthetic_truth.touch()  # marks the folder as synthetic even if this run is interrupted
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "SYNTHETIC_DEMO_DATA.txt").write_text("Synthetic data and mock models. Never use in the report.\n")
    rng = np.random.default_rng(cfg["seed"])
    truth, n_photos, n_questions = [], 0, 0
    for i in range(s["n_sessions"]):
        sid = f"S{i + 1:02d}"
        paths.photos_dir(sid).mkdir(parents=True, exist_ok=True)
        script = _script(rng, s["duration_min"])
        with open(paths.script_csv(sid), "w", encoding="utf-8", newline="") as f:
            f.write("# 2026-12-01 10:00:00 SYNTHETIC DEMO DATA\n")
            pd.DataFrame(script, columns=["t_min", "event", "object", "value", "note"]).to_csv(f, index=False)
        photos, t = _photos(rng, sid, script, s, paths.photos_dir(sid))
        pd.DataFrame(photos, columns=["photo_id", "t", "file"]).to_csv(paths.photos_csv(sid), index=False)
        qs = _questions(rng, sid, script, s)
        pd.DataFrame(qs, columns=["q_id", "ask_t_min", "type", "question"]).to_csv(paths.questions_csv(sid), index=False)
        truth, n_photos, n_questions = truth + t, n_photos + len(photos), n_questions + len(qs)
    scene_qs = []
    for g in range(s["scene_groups"]):
        group = f"scene_g{g + 1}"
        (paths.scene / group).mkdir(parents=True, exist_ok=True)
        q, t = _scene_group(rng, group, s, paths.scene / group)
        scene_qs, truth = scene_qs + q, truth + t
    pd.DataFrame(scene_qs, columns=["q_id", "group", "photo", "question", "answer"]).to_csv(paths.scene_questions, index=False)
    pd.DataFrame(truth, columns=["photo_id", "view", "objects", "people", "answer"]).to_csv(paths.synthetic_truth, index=False)
    return {"sessions": s["n_sessions"], "photos": n_photos, "memory_questions": n_questions,
            "scene_questions": len(scene_qs)}
