"""VLM client interface, the VLMAnswer record, JSON reply parsing and answer normalisation."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from fydp.db.store import Photo
from fydp.models import prompts

_ARTICLES = {"a", "an", "the"}
_UNKNOWN_EXACT = {"", "unknown", "none", "nothing", "unanswerable", "no idea", "unsure"}
_UNKNOWN_PHRASES = ("not visible", "dont know", "do not know", "cant see", "cannot see", "can not see",
                    "not sure", "not in photo", "unable to", "cannot tell", "cant tell", "not shown")


@dataclass(frozen=True)
class VLMAnswer:
    """A parsed model reply."""

    answer: str
    confidence: float
    raw: str = ""


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation/apostrophes and articles, collapse spaces."""
    text = re.sub(r"[^a-z0-9 ]+", " ", str(text).lower().replace("'", "").replace("’", ""))
    return " ".join(w for w in text.split() if w not in _ARTICLES)


def is_unknown(answer: str) -> bool:
    """True when the answer says it cannot tell (such answers are never counted correct)."""
    n = normalize_text(answer)
    return n in _UNKNOWN_EXACT or any(p in n for p in _UNKNOWN_PHRASES)


def parse_json(text: str) -> VLMAnswer:
    """Read {"answer", "confidence"} from a reply; fall back to the raw text at confidence 0.5."""
    match = re.search(r"\{.*?\}", text or "", flags=re.DOTALL)
    try:
        obj = json.loads(match.group(0)) if match else None
        answer = str(obj["answer"]).strip()
        conf = float(str(obj.get("confidence", 0.5)).strip().rstrip("%"))
    except (TypeError, KeyError, ValueError, json.JSONDecodeError):
        return VLMAnswer((text or "").strip(), 0.5, raw=text or "")
    conf = conf / 100 if conf > 1 else conf
    return VLMAnswer(answer, min(1.0, max(0.0, conf)), raw=text)


class VLMClient(ABC):
    """A vision-language model that answers questions about photos and captions them."""

    name: str

    def answer(self, question: str, photos: list[Photo], variant: int = 0,
               candidate: str | None = None) -> VLMAnswer:
        """Answer `question` from `photos` (prompt variant for re-asks; `candidate` = verify stage)."""
        prompt = prompts.answer_prompt(question, len(photos), variant, candidate)
        return parse_json(self.chat(prompt, [p.path for p in photos]))

    def caption(self, photo: Photo) -> str:
        """One-sentence description of a photo."""
        return self.chat(prompts.CAPTION_PROMPT, [photo.path]).strip()

    @abstractmethod
    def chat(self, prompt: str, image_paths: list[str]) -> str:
        """Send one user turn (text + images) and return the reply text."""
