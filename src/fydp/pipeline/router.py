"""Route a spoken question: off-topic (checked first), scene (what is in front of me) or memory."""
from __future__ import annotations

import re

_SCENE = ["in front of me", "what is this", "whats this", "what am i holding", "read this", "read the",
          "what colour", "what color", "describe", "what do you see", "what can you see", "look at this",
          "this", "label", "light on", "light off"]
_OFF_TOPIC = ["weather", "time", "date", "news", "tell me about", "who is", "explain"]
# memory = object location, object state, whether a person was (or is) there
_MEMORY = ["where", "wheres", "did i", "have i", "last saw", "last see", "left my", "put my", "leave my", "is my",
           "are my", "find my", "seen my", "was", "were", "did", "come in", "came in",
           "with me", "anyone", "anybody", "someone", "somebody"]
_STATE = re.compile(r"\b(is|are) the \w+( \w+)? (open|closed|on|off|locked|unlocked|empty|full)\b")
_PERSON_HERE = re.compile(r"\b(is|are) \w+ here\b")
_YESNO_START = {"is", "are", "did", "do", "does", "have", "has", "was", "were", "can", "could"}


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower().replace("'", "").replace("’", "")).split())


def _has(text: str, phrases: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text) for p in phrases)


def route(text: str) -> str:
    """'scene', 'memory' or 'off-topic'."""
    t = _clean(text)
    if _has(t, _OFF_TOPIC):
        return "off-topic"
    if _has(t, _SCENE):
        return "scene"
    if _has(t, _MEMORY) or _STATE.search(t) or _PERSON_HERE.search(t):
        return "memory"
    return "off-topic"


def question_kind(text: str) -> str:
    """'yesno' for questions starting with is/are/did/..., else 'where'."""
    words = _clean(text).split()
    return "yesno" if words and words[0] in _YESNO_START else "where"
