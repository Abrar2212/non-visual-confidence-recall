"""VLM client interface, the VLMAnswer record, JSON reply parsing and answer normalisation."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, replace

from fydp.db.store import Photo
from fydp.models import prompts

VISIBLE = {"clear": 1.0, "partial": 0.5, "not visible": 0.0}
_ARTICLES = {"a", "an", "the"}
_UNKNOWN_EXACT = {"", "unknown", "none", "nothing", "unanswerable", "no idea", "unsure"}
_UNKNOWN_PHRASES = ("not visible", "dont know", "do not know", "cant see", "cannot see", "can not see",
                    "not sure", "not in photo", "unable to", "cannot tell", "cant tell", "not shown")


@dataclass(frozen=True)
class VLMAnswer:
    """A parsed model reply (visible: 1 clear / 0.5 partial / 0 not visible; directness: 1 read off photo / 0 guessed)."""

    answer: str
    confidence: float
    visible: float = 0.5
    directness: float = 0.5
    evidence_photo: str | None = None
    raw: str = ""

    def to_dict(self) -> dict:
        """Fields stored in answers.jsonl (no raw text)."""
        d = asdict(self)
        d.pop("raw")
        return d


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation/apostrophes and articles, collapse spaces."""
    text = re.sub(r"[^a-z0-9 ]+", " ", str(text).lower().replace("'", "").replace("’", ""))
    return " ".join(w for w in text.split() if w not in _ARTICLES)


def is_unknown(answer: str) -> bool:
    """True when the answer says it cannot tell (such answers are never counted correct)."""
    n = normalize_text(answer)
    return n in _UNKNOWN_EXACT or any(p in n for p in _UNKNOWN_PHRASES)


def _unit(value, mapping: dict | None = None, default: float = 0.5) -> float:
    if isinstance(value, str):
        key = value.strip().lower()
        if mapping and key in mapping:
            return mapping[key]
        if key in ("yes", "true"):
            return 1.0
        if key in ("no", "false"):
            return 0.0
        try:
            value = float(key.rstrip("%"))
        except ValueError:
            return default
    if isinstance(value, (int, float)):
        v = float(value) / 100 if float(value) > 1 else float(value)
        return min(1.0, max(0.0, v))
    return default


def parse_json(text: str) -> VLMAnswer:
    """Read the reply JSON; fall back to the raw text with neutral fields when it is not JSON."""
    match = re.search(r"\{.*?\}", text or "", flags=re.DOTALL)
    try:
        obj = json.loads(match.group(0)) if match else None
        answer = str(obj["answer"]).strip()
    except (TypeError, KeyError, ValueError, json.JSONDecodeError):
        return VLMAnswer((text or "").strip(), 0.5, raw=text or "")
    evidence = obj.get("evidence_photo")
    return VLMAnswer(answer, _unit(obj.get("confidence")), _unit(obj.get("visible"), VISIBLE),
                     _unit(obj.get("directness")), str(evidence).strip() if evidence else None, raw=text)


def _label_to_id(label: str | None, photos: list[Photo]) -> str | None:
    """'P2' -> id of the 2nd photo (an exact photo id is accepted too)."""
    if not label:
        return None
    m = re.fullmatch(r"p\s*(\d+)", label.strip().lower())
    if m and 1 <= int(m.group(1)) <= len(photos):
        return photos[int(m.group(1)) - 1].photo_id
    return next((p.photo_id for p in photos if p.photo_id == label), None)


class VLMClient(ABC):
    """A vision-language model that answers questions about photos and captions them."""

    name: str

    def answer(self, question: str, photos: list[Photo], variant: int = 0,
               query_time: float | None = None) -> VLMAnswer:
        """Scene answer (query_time None) or memory answer over photos labelled with their age."""
        ages = None if query_time is None else [max(0.0, (query_time - p.t) / 60.0) for p in photos]
        reply = parse_json(self.chat(prompts.answer_prompt(question, ages, variant), [p.path for p in photos]))
        return replace(reply, evidence_photo=_label_to_id(reply.evidence_photo, photos))

    def caption(self, photo: Photo) -> str:
        """One-sentence description of a photo."""
        return self.chat(prompts.CAPTION_PROMPT, [photo.path]).strip()

    @abstractmethod
    def chat(self, prompt: str, image_paths: list[str]) -> str:
        """Send one user turn (text + images) and return the reply text."""
