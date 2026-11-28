"""The one answer-matching rule (CLAUDE.md section 3), used for grading AND for consistency/conflict/agreement.

yes/no match, or all gold words present (after _SYNONYMS), or fuzzy similarity >= 0.85.
"not visible" is never correct. Leaf module: imports only models.base, so features may use it.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from fydp.models.base import is_unknown, normalize_text

_SYNONYMS = {
    "couch": "sofa", "settee": "sofa",
    "countertop": "kitchen counter", "worktop": "kitchen counter",
    "dining table": "kitchen table",
    "bookshelf": "shelf", "bookcase": "shelf", "shelves": "shelf",
    "basin": "bathroom sink", "washbasin": "bathroom sink",
    "nightstand": "bedside table", "bedside cabinet": "bedside table",
    "mobile": "phone", "mobile phone": "phone", "cell phone": "phone", "cellphone": "phone", "smartphone": "phone",
    "spectacles": "glasses", "specs": "glasses",
    "tv remote": "remote", "remote control": "remote",
    "cup": "mug",
    "pills": "medicine", "tablets": "medicine",
    "backpack": "bag", "handbag": "bag",
    "switched on": "on", "switched off": "off", "turned on": "on", "turned off": "off",
    "yeah": "yes", "yep": "yes", "nope": "no",
}
# canonical forms map to themselves so "kitchen counter" is not re-expanded via a shorter key
_CANON = {**{v: v for v in _SYNONYMS.values()}, **_SYNONYMS}
_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(_CANON, key=len, reverse=True)) + r")\b")


def canonical(text: str) -> str:
    """Normalised text with synonyms replaced by their canonical word (single pass)."""
    return _PATTERN.sub(lambda m: _CANON[m.group(1)], normalize_text(text))


def is_correct(answer: str, gold: str) -> bool:
    """Grade `answer` against `gold`."""
    if is_unknown(answer) or not str(gold).strip():
        return False
    a, g = canonical(answer), canonical(gold)
    if g in ("yes", "no"):
        words = a.split()
        return bool(words) and words[0] == g
    return set(g.split()) <= set(a.split()) or SequenceMatcher(None, a, g).ratio() >= 0.85


def agree(a: str, b: str) -> bool:
    """Two model answers agree: both 'not visible', or either matches the other as gold."""
    if is_unknown(a) or is_unknown(b):
        return is_unknown(a) and is_unknown(b)
    return is_correct(a, b) or is_correct(b, a)


def conflict(joint: str, per_photo: list[str]) -> bool:
    """Per-photo answers disagree with each other or with the joint answer ('not visible' photos are no conflict)."""
    seen = [x for x in [*per_photo, joint] if not is_unknown(x)]
    return any(not agree(x, y) for i, x in enumerate(seen) for y in seen[i + 1:])
