"""THE single source of prompt text, used by inference (models/*) and fine-tuning data (data/vizwiz.py).

Leaf module: imports nothing from fydp, so the low-level data layer may import it safely.
"""
from __future__ import annotations

import json

UNKNOWN_ANSWER = "not visible"

SYSTEM = "You help a blind user find their things and understand their surroundings, using photos from their phone."

_SCENE_JSON = '{"answer": "...", "visible": "clear|partial|not visible", "directness": 1 or 0, "confidence": 0.0-1.0}'
_MEMORY_JSON = ('{"answer": "...", "visible": "clear|partial|not visible", "directness": 1 or 0, '
                '"evidence_photo": "P1", "confidence": 0.0-1.0}')
_RULES = (
    "answer: short. For where-questions give the place with a preposition, e.g. \"on the kitchen table\". "
    "For yes/no questions start with yes or no. "
    f"Say \"{UNKNOWN_ANSWER}\" if you cannot see it.\n"
    "visible: how well you can see what the answer is about.\n"
    "directness: 1 if you read the answer straight off the photo, 0 if you inferred or guessed it.\n"
    "confidence: how likely your answer is right."
)
_MEMORY_RULE = ("These photos were taken earlier. If they disagree, trust the newest photo that shows it. "
                "evidence_photo: the label of the photo you used.")

# variant 0 = the joint answer; 1.. = re-phrased re-asks (consistency feature)
VARIANTS = [
    "Question: {q}",
    "Answer using only what you can see. Question: {q}",
    "The user is blind and cannot check your answer. Question: {q}",
]

CAPTION_PROMPT = "Describe this photo in one sentence: the place, every object you can see, and any people."


def answer_prompt(question: str, photo_ages_min: list[float] | None = None, variant: int = 0) -> str:
    """Scene prompt (one photo taken now) or memory prompt (labelled photos with their age in minutes)."""
    if photo_ages_min is None:
        head, schema = "You get one photo taken just now.", _SCENE_JSON
    else:
        labels = "\n".join(f"P{i + 1}: taken {age:.0f} min before the question" for i, age in enumerate(photo_ages_min))
        head, schema = f"You get {len(photo_ages_min)} photo(s):\n{labels}\n{_MEMORY_RULE}", _MEMORY_JSON
    question_line = VARIANTS[variant % len(VARIANTS)].format(q=question.strip())
    return f"{head}\n{question_line}\nReply with JSON only: {schema}\n{_RULES}"


def format_target(answer: str, visible: str, directness: int, confidence: float) -> str:
    """The exact JSON a scene/VizWiz reply should be (the fine-tuning target); confidence rounded to 0.1."""
    return json.dumps({"answer": answer, "visible": visible, "directness": int(directness),
                       "confidence": round(float(confidence), 1)})
