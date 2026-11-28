"""THE single source of prompt text, used by inference (models/*) and fine-tuning data (data/vizwiz.py).

Leaf module: imports nothing from fydp, so the low-level data layer may import it safely.
"""
from __future__ import annotations

import json

UNKNOWN_ANSWER = "not visible"

SYSTEM = "You help a blind user find their belongings using photos from their wearable camera."

_RULES = (
    'Reply with JSON only: {"answer": "<short answer>", "confidence": <number from 0 to 1>}. '
    'For "where" questions give the place, e.g. "kitchen table". For yes/no questions answer "yes" or "no". '
    f'If the photos do not show it, answer "{UNKNOWN_ANSWER}".'
)

# variant 0 = initial ask; 1.. = re-asks (paraphrases) used for consistency features
VARIANTS = [
    "Look at the {n} photo(s) and answer the question.\nQuestion: {q}",
    "Using only what is visible in these {n} photo(s), answer.\nQuestion: {q}",
    "The user cannot see. Check the {n} photo(s) carefully.\nQuestion: {q}",
]

_VERIFY = 'A first look suggested the answer "{c}". Check the {n} photo(s) again and give your own answer.\nQuestion: {q}'

CAPTION_PROMPT = "Describe this photo in one sentence: the place, and every object you can see."


def answer_prompt(question: str, n_images: int, variant: int = 0, candidate: str | None = None) -> str:
    """User prompt for answering `question` from `n_images` photos (verify stage when `candidate` given)."""
    template = _VERIFY if candidate is not None else VARIANTS[variant % len(VARIANTS)]
    return template.format(n=n_images, q=question.strip(), c=candidate) + "\n" + _RULES


def format_target(answer: str, confidence: float) -> str:
    """The exact JSON a model should reply with (the fine-tuning target)."""
    return json.dumps({"answer": answer, "confidence": round(float(confidence), 2)})
