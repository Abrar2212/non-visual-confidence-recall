"""Mock VLMs for synthetic runs: they 'see' via synthetic_truth.csv, with skill- and quality-driven errors.

Every reply is seeded from a stable hash of its inputs, so runs are identical across processes and machines.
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
_LOC_ALT = {"sofa": "couch", "kitchen counter": "countertop", "kitchen table": "dining table",
            "shelf": "bookshelf", "bathroom sink": "basin"}
_OBJ_ALT = {"phone": "mobile", "glasses": "spectacles", "mug": "cup", "medicine": "pills", "remote": "tv remote"}


def _rng(*parts: object) -> random.Random:
    return random.Random(int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


class MockVLM(VLMClient):
    """Answers from the synthetic truth; `skill` in 0..1 sets how often it notices what is there."""

    def __init__(self, name: str, truth_path: Path, skill: float, seed: int):
        df = pd.read_csv(truth_path, keep_default_na=False, dtype=str)
        self.truth = {r.photo_id: (r.view, set(filter(None, r.objects.split(";")))) for r in df.itertuples()}
        longest_first = lambda s: (-len(s), s)  # noqa: E731 - "kitchen table" must match before "table"
        self.locations = sorted({v for v, _ in self.truth.values()}, key=longest_first)
        self.objects = sorted({o for _, objs in self.truth.values() for o in objs}, key=longest_first)
        self.name, self.skill, self.seed = name, skill, seed

    def chat(self, prompt: str, image_paths: list[str]) -> str:
        """Not used: mock models answer semantically through answer()/caption()."""
        raise NotImplementedError("MockVLM has no chat(); call answer() or caption()")

    @staticmethod
    def _find(text: str, vocab: list[str]) -> str | None:
        padded = f" {normalize_text(text)} "
        return next((v for v in vocab if f" {v} " in padded), None)

    def answer(self, question: str, photos: list[Photo], variant: int = 0,
               candidate: str | None = None) -> VLMAnswer:
        """Simulated answer: right when it notices the object in a photo, else unknown or a guess."""
        rng = _rng(self.seed, self.name, question, ",".join(p.photo_id for p in photos), variant, candidate)
        obj = self._find(question, self.objects)
        sightings = [(p.t, self.truth[p.photo_id][0], p.quality) for p in photos
                     if obj and p.photo_id in self.truth and obj in self.truth[p.photo_id][1]]
        miss = 1.0
        for *_, q in sightings:
            miss *= 1.0 - self.skill * q
        if sightings and rng.random() < 1.0 - miss:
            loc = max(sightings)[1]  # where it was seen most recently (may be out of date)
            conf = 0.55 + 0.4 * self.skill * max(q for *_, q in sightings) + rng.gauss(0.0, 0.1)
        else:
            loc = None if rng.random() < 0.5 else rng.choice(self.locations)  # admits it, or hallucinates
            conf = rng.uniform(0.15, 0.6) + (1.0 - self.skill) * 0.45  # weaker models are more overconfident
        conf = round(min(0.99, max(0.02, conf)), 3)
        if loc is None:
            text = UNKNOWN_ANSWER
        elif normalize_text(question).split()[:1] in (["is"], ["are"]):
            text = "yes" if loc == self._find(question, self.locations) else "no"
        else:
            text = _LOC_ALT.get(loc, loc) if rng.random() < 0.25 else loc
        return VLMAnswer(text, conf)

    def caption(self, photo: Photo) -> str:
        """Simulated caption: drops objects more often in poor photos, sometimes uses other words."""
        rng = _rng(self.seed, self.name, "caption", photo.photo_id)
        view, objs = self.truth.get(photo.photo_id, ("room", set()))
        drop = (1.0 - photo.quality) * 0.7 + (1.0 - self.skill) * 0.3
        seen = [(_OBJ_ALT.get(o, o) if rng.random() < 0.2 else o) for o in sorted(objs) if rng.random() >= drop]
        place = _LOC_ALT.get(view, view) if rng.random() < 0.2 else view
        return f"a photo of the {place}" + (f" with {', '.join(seen)}" if seen else "")
