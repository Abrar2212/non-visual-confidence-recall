"""Spoken wording (no raw probabilities): answers with "last seen N minutes ago", hedges with a reason,
VERIFY prompts, abstentions and the fixed off-topic reply."""
from __future__ import annotations

import math
import re

from fydp.decision.controller import Decision
from fydp.models.base import is_unknown
from fydp.pipeline.router import question_kind

ABSTAIN_REPLY = "I can't tell reliably. Please ask someone."
OFF_TOPIC_REPLY = "I can only answer about things around you or things you've seen."
VERIFY_SCENE = "Hold the phone steady and move a bit closer."
VERIFY_MEMORY = "Let me check more photos."
NO_PHOTO = "I don't have a photo yet. Please point the phone and ask again."
_PREPOSITION = re.compile(r"^(on|in|at|under|near|by|inside|behind|next to|beside)\b", re.IGNORECASE)


def last_seen_phrase(minutes: float | None) -> str:
    """'just now', '1 minute ago', '12 minutes ago', 'about 2 hours ago' ('' when unknown)."""
    if minutes is None:
        return ""
    if minutes < 1:
        return "just now"
    m = int(round(minutes))
    if m < 60:
        return f"{m} minute{'s' if m != 1 else ''} ago"
    h = int(round(minutes / 60))
    return f"about {h} hour{'s' if h != 1 else ''} ago"


def qualify_reason(f: dict[str, float]) -> str:
    """Plain reason for a hedge, from the weakest-looking features."""
    if f.get("conflict"):
        return "the photos disagree"
    if f.get("image_quality", 1.0) < 0.4:
        return "the photo was blurry or dark"
    if f.get("visibility", 1.0) < 1.0:
        return "I could only partly see it"
    if f.get("directness", 1.0) < 1.0:
        return "I'm guessing from what's nearby"
    if f.get("freshness", 0.0) > math.log1p(10):
        return "the last photo of it is old"
    return "I'm not fully sure"


def _place(answer: str) -> str:
    text = re.sub(r"^(it'?s|it is|they'?re|they are)\s+", "", answer.strip().rstrip("."), flags=re.IGNORECASE)
    return text if _PREPOSITION.match(text) else f"at the {re.sub(r'^the ', '', text, flags=re.IGNORECASE)}"


def spoken_reply(d: Decision, answer: str, question: str, is_memory: bool, last_seen_min: float | None = None,
                 reason: str = "") -> str:
    """What to say for a decision (memory answers include 'last seen N minutes ago')."""
    if d.action == "ABSTAIN" or is_unknown(answer):
        return ABSTAIN_REPLY
    text = answer.strip().rstrip(".")
    no = text.lower().split()[:1] == ["no"]  # nothing was sighted, so there is no "last seen"
    seen = last_seen_phrase(last_seen_min) if is_memory and not no else ""
    seen = f", last seen {seen}" if seen else ""
    if question_kind(question) == "yesno":
        body, check = text.split()[0].strip(",").capitalize(), "Please double-check."
    elif is_memory:
        m = re.search(r"\bmy\s+([a-z]+)", question.lower())
        body = (f"Your {m.group(1)} {'are' if m.group(1).endswith('s') else 'is'} {_place(text)}" if m
                else f"It's {_place(text)}")
        check = "Check by touch."
    else:
        body, check = text[:1].upper() + text[1:], "Please double-check."
    if d.action == "ANSWER":
        return f"{body}{seen}."
    hedge = _place(text) if is_memory and question_kind(question) != "yesno" else body[:1].lower() + body[1:]
    return f"Probably {hedge}, but {reason or qualify_reason({})}. {check}"


def off_topic_reply() -> str:
    """The fixed reply for questions outside the assistant's job."""
    return OFF_TOPIC_REPLY
