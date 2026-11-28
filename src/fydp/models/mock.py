"""Mock VLMs for SYNTHETIC DEMO DATA: they 'see' via synthetic_truth.csv, with skill/quality-driven errors.

They return the full JSON contract (answer, visible, directness, confidence, evidence_photo). Every reply is
seeded from a stable hash of its inputs, so runs are identical across processes and machines.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import pandas as pd

from fydp.db.store import Photo
from fydp.models.base import VLMAnswer, VLMClient, normalize_text
from fydp.models.prompts import UNKNOWN_ANSWER

# alternative wordings a real model might use (evaluation/matching.py maps them back)
_LOC_ALT = {"sofa": "couch", "kitchen shelf": "shelf in the kitchen", "kitchen table": "dining table"}
_YESNO_START = {"is", "are", "was", "were", "did", "do", "does", "has", "have"}
_ANYONE = {"anyone", "anybody", "someone", "somebody"}


def _rng(*parts: object) -> random.Random:
    return random.Random(int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def _longest_first(items: set[str]) -> list[str]:
    return sorted(items, key=lambda s: (-len(s), s))


class MockVLM(VLMClient):
    """skill in 0..1 sets how often it notices what is there; overconf is added to its confidence."""

    def __init__(self, name: str, truth_path: Path, skill: float, seed: int, overconf: float = 0.0):
        df = pd.read_csv(truth_path, keep_default_na=False, dtype=str)
        self.memory, self.scene = {}, {}
        for r in df.itertuples():
            if r.photo_id.startswith("scene:"):
                self.scene[r.photo_id] = r.answer
            else:
                objs = dict((o.split("=") + [""])[:2] for o in r.objects.split(";") if o)
                self.memory[r.photo_id] = (r.view, objs, set(filter(None, r.people.split(";"))))
        views = {v for v, _, _ in self.memory.values()}
        self.people = {p for _, _, ps in self.memory.values() for p in ps} | {"Rafi", "Nadia"}
        self.state_objects = {o for _, objs, _ in self.memory.values() for o, s in objs.items() if s}
        self.locations = _longest_first(views)
        self.subjects = _longest_first({o for _, objs, _ in self.memory.values() for o in objs} | self.people)
        self.states = sorted({s for _, objs, _ in self.memory.values() for s in objs.values() if s})
        self.scene_answers = sorted(set(self.scene.values()))
        self.name, self.skill, self.seed, self.overconf = name, skill, seed, overconf

    def chat(self, prompt: str, image_paths: list[str]) -> str:
        """Not used: mock models answer semantically through answer()/caption()."""
        raise NotImplementedError("MockVLM has no chat(); call answer() or caption()")

    @staticmethod
    def _find(text: str, vocab: list[str]) -> str | None:
        padded = f" {normalize_text(text)} "
        return next((v for v in vocab if f" {normalize_text(v)} " in padded), None)

    def _conf(self, base: float) -> float:
        return round(min(0.99, max(0.02, base + self.overconf)), 3)

    def answer(self, question: str, photos: list[Photo], variant: int = 0,
               query_time: float | None = None) -> VLMAnswer:
        """Simulated reply: right when it notices the subject, otherwise 'not visible' or a guess."""
        rng = _rng(self.seed, self.name, question, ",".join(p.photo_id for p in photos), variant)
        if query_time is None:
            return self._scene(photos[0], rng)
        subj = self._find(question, self.subjects)
        anyone = subj is None and bool(_ANYONE & set(normalize_text(question).split()))
        kind = "person" if anyone or subj in self.people else "state" if subj in self.state_objects else "location"
        sightings = []
        for p in photos:
            view, objs, people = self.memory.get(p.photo_id, ("", {}, set()))
            if kind == "person" and (subj in people or (anyone and people)):
                sightings.append((p.t, p, "yes"))
            elif kind != "person" and subj in objs:
                sightings.append((p.t, p, objs[subj] if kind == "state" else view))
        miss = 1.0
        for _, p, _ in sightings:
            miss *= 1.0 - self.skill * p.quality
        if sightings and rng.random() < 1.0 - miss:
            _, photo, value = max(sightings, key=lambda s: (s[0], s[1].photo_id))  # newest sighting
            visible, direct = (1.0 if photo.quality > 0.6 else 0.5), 1.0
            conf = 0.55 + 0.4 * self.skill * photo.quality + rng.gauss(0.0, 0.1)
            evidence = photo.photo_id
        elif rng.random() < 0.45:
            return VLMAnswer(UNKNOWN_ANSWER, self._conf(rng.uniform(0.1, 0.4)), 0.0, 0.0,
                             photos[0].photo_id if photos else None)
        else:  # a guess, often overconfident
            value = {"person": "no", "state": rng.choice(self.states or ["no"])}.get(kind) or rng.choice(self.locations)
            visible, direct = 0.5, 0.0
            conf = rng.uniform(0.15, 0.6) + (1.0 - self.skill) * 0.45
            evidence = photos[0].photo_id if photos else None
        q_words = set(normalize_text(question).split())
        if kind == "person":
            text = value
        elif normalize_text(question).split()[:1] and normalize_text(question).split()[0] in _YESNO_START:
            text = "yes" if set(normalize_text(value).split()) <= q_words else "no"
        else:
            place = _LOC_ALT.get(value, value) if rng.random() < 0.25 else value
            text = f"{'in' if value in ('bag', 'dark corner') else 'on'} the {place}"
        return VLMAnswer(text, self._conf(conf), visible, direct, evidence)

    def _scene(self, photo: Photo, rng: random.Random) -> VLMAnswer:
        truth = self.scene.get(photo.photo_id.split("#")[0])
        if truth and rng.random() < self.skill * (0.3 + 0.7 * photo.quality):
            conf = 0.55 + 0.4 * self.skill * photo.quality + rng.gauss(0.0, 0.1)
            return VLMAnswer(truth, self._conf(conf), 1.0 if photo.quality > 0.6 else 0.5, 1.0)
        if rng.random() < 0.45:
            return VLMAnswer(UNKNOWN_ANSWER, self._conf(rng.uniform(0.1, 0.4)), 0.0, 0.0)
        guess = rng.choice(self.scene_answers or [UNKNOWN_ANSWER])
        return VLMAnswer(guess, self._conf(rng.uniform(0.15, 0.6) + (1.0 - self.skill) * 0.45), 0.5, 0.0)

    def caption(self, photo: Photo) -> str:
        """Simulated caption: drops things more often in poor photos."""
        rng = _rng(self.seed, self.name, "caption", photo.photo_id)
        view, objs, people = self.memory.get(photo.photo_id, ("room", {}, set()))
        drop = (1.0 - photo.quality) * 0.7 + (1.0 - self.skill) * 0.3
        seen = [f"{o} ({s})" if s else o for o, s in sorted(objs.items()) if rng.random() >= drop]
        seen += [p for p in sorted(people) if rng.random() >= drop]
        return f"a photo of the {view}" + (f" with {', '.join(seen)}" if seen else "")
