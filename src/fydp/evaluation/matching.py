"""Is an answer correct? Normalise, map synonyms, then exact yes/no or place containment."""
from __future__ import annotations

import re

from fydp.models.base import is_unknown, normalize_text

_SYNONYMS = {
    "couch": "sofa", "settee": "sofa",
    "countertop": "kitchen counter", "worktop": "kitchen counter", "counter": "kitchen counter",
    "dining table": "kitchen table",
    "bookshelf": "shelf", "bookcase": "shelf", "shelves": "shelf",
    "basin": "bathroom sink", "washbasin": "bathroom sink",
    "nightstand": "bedside table", "bedside cabinet": "bedside table",
    "mobile": "phone", "mobile phone": "phone", "cell phone": "phone", "cellphone": "phone", "smartphone": "phone",
    "spectacles": "glasses", "specs": "glasses",
    "tv remote": "remote", "remote control": "remote",
    "cup": "mug",
    "pills": "medicine", "tablets": "medicine",
    "yeah": "yes", "yep": "yes", "nope": "no",
}
# canonical forms map to themselves so "kitchen counter" is not re-expanded via "counter"
_CANON = {**{v: v for v in _SYNONYMS.values()}, **_SYNONYMS}
_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(_CANON, key=len, reverse=True)) + r")\b")


def canonical(text: str) -> str:
    """Normalised text with synonyms replaced by their canonical word (single pass)."""
    return _PATTERN.sub(lambda m: _CANON[m.group(1)], normalize_text(text))


def is_correct(answer: str, gt_answer: str, qtype: str) -> bool:
    """yes/no must match the first word; places must contain the ground-truth place; 'not visible' never counts."""
    if is_unknown(answer) or not str(gt_answer).strip():
        return False
    a, g = canonical(answer), canonical(gt_answer)
    if qtype == "yesno":
        words = a.split()
        return bool(words) and words[0] in ("yes", "no") and words[0] == g
    return f" {g} " in f" {a} "
