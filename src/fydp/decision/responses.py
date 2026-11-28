"""Spoken wording: answers with "last seen N minutes ago", hedges, abstentions, off-topic and retake replies."""
from __future__ import annotations

import re

from fydp.decision.controller import Decision
from fydp.models.base import is_unknown

ABSTAIN_REPLY = "I'm not sure, so I won't guess. Try asking again, or look around with the camera first."
OFF_TOPIC_REPLY = ("Sorry, I can only help with what is in front of you or where you left your things. "
                   "Try asking, for example, where are my keys?")
_RETAKE = {
    "blurry": "The picture is blurry. Please hold the camera still and ask again.",
    "dark": "It's too dark to see. Please turn on a light or move closer to one, then ask again.",
    "bright": "The picture is washed out. Please turn away from the light and ask again.",
    "no_frame": "I don't have a picture yet. Please point the camera and ask again.",
}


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


def _place(answer: str) -> str:
    return re.sub(r"^(it'?s |it is )?((on|in|at|near|by|under) )?(the )?", "", answer.strip().rstrip("."),
                  flags=re.IGNORECASE)


def spoken_reply(d: Decision, answer: str, kind: str, last_seen_min: float | None = None) -> str:
    """What to say for a decision; kind is 'where', 'yesno' or 'scene'."""
    if d.action == "ABSTAIN" or is_unknown(answer):
        return ABSTAIN_REPLY
    sure = d.action == "ANSWER"
    if kind == "yesno":
        yes_no = answer.strip().rstrip(".").capitalize()
        return f"{yes_no}." if sure else f"Probably {yes_no.lower()}, but I'm not certain."
    if kind == "scene":
        return f"{answer.strip().rstrip('.').capitalize()}." if sure else f"I think: {answer.strip()}. I'm not certain."
    seen = last_seen_phrase(last_seen_min)
    place = _place(answer)
    if sure:
        return f"I last saw it at the {place}" + (f", {seen}." if seen else ".")
    return f"I think it's at the {place}, but I'm not certain." + (f" I last saw it there {seen}." if seen else "")


def off_topic_reply() -> str:
    """Reply for questions outside the assistant's job."""
    return OFF_TOPIC_REPLY


def retake_message(reason: str) -> str:
    """Ask the user to fix the frame: reason is 'blurry', 'dark', 'bright' or 'no_frame'."""
    return _RETAKE.get(reason, _RETAKE["blurry"])
