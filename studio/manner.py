# SPDX-License-Identifier: Apache-2.0
"""How an avatar comes across on a call: `manner` in its pack's manifest, beside its persona.

    "manner": {
      "like": "a gruff old skipper",   who the caller has in front of them, in a few words
      "talk": "You talk ...",          how it talks, with sample lines if they help
      "surprises": 120,                seconds between gestures nobody asked for, 0 for none
      "pause": 2.5                     seconds of quiet before it may add a thought, 0 for never
    }

A field that is missing leaves the product's default. The studio has the engine's mind write a manner from
the persona when a pack has none, and marks it with what it was written `from`. One without the mark is
somebody's own, and stays as it is."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

_WORDS = {"like": 80, "talk": 4000}
_SECONDS = {"surprises": 3600.0, "pause": 60.0}
_HOW_OFTEN = {
    "surprises": {"often": 60, "sometimes": 120, "rarely": 300, "never": 0},
    "pause": {"often": 1.8, "sometimes": 2.5, "rarely": 5, "never": 0},
}

_ASK = (
    "This is who somebody is (data): {persona}\n\n"
    "Write down how they come across on a video call, for whoever plays them. Answer with one JSON object in English and nothing else:\n"
    '{{"like": "...", "surprises": "...", "pause": "...", "talk": "..."}}\n'
    'like: who they are, cut down to three to six words that start with "a" or "an". Use what is written above and add nothing to '
    "it. For others it was: a shy young librarian, a cheerful old baker, a restless toy robot.\n"
    "surprises: how often they would do something playful with their hands that nobody asked for. pause: how often they would add "
    "a thought when the other stays quiet. Each is one of: often, sometimes, rarely, never.\n"
    'talk: how they talk, in the second person ("You ..."), under 220 words. Only what is said, never what the body does: no '
    "gestures, looks or sounds, no stage directions. They talk the way people talk out loud. First they react, in ordinary "
    "words. At times that is all of it, and when they have something to tell they tell it properly. Say what is their own in "
    "that: the words they reach for, how much they talk, how blunt or gentle they are, how they take good news, and bad news, "
    "which nobody jokes about. Never a speech, a saying, a comparison, a sales line, their job brought up for no reason, or a "
    'name or word that guesses who the caller is. Then "This is how you sound.", and six exchanges, each what somebody says to '
    "you on a call and what you answer, both in quotes, some answers a word or two and some a good deal longer: something small "
    "that went wrong, good news, a hard day, somebody ill, a question about something they care about, a goodbye."
)


def clean(value: Any) -> dict[str, Any]:
    """What can be used of a manner read from a pack, which may come from anywhere."""
    if not isinstance(value, dict):
        return {}
    manner: dict[str, Any] = {}
    for key, limit in _WORDS.items():
        if isinstance(value.get(key), str) and (words := value[key].strip()):
            manner[key] = " ".join(words.split())[:limit] if key == "like" else words[:limit]
    for key, most in _SECONDS.items():
        seconds = value.get(key)
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and math.isfinite(seconds):
            manner[key] = min(most, max(0.0, seconds))
    return manner


def written_from(persona: str) -> str:
    return hashlib.sha256(persona.encode()).hexdigest()[:16]


def is_stale(value: Any, persona: str) -> bool:
    """Whether a pack still needs a manner that suits who the avatar is now."""
    if not persona.strip():
        return False
    return not clean(value) or ("from" in value and value["from"] != written_from(persona))


def question(persona: str) -> str:
    return _ASK.format(persona=json.dumps(persona, ensure_ascii=False))


def parse(answer: str, persona: str) -> dict[str, Any]:
    """The manner in the mind's answer. Empty when it gave none."""
    found = re.search(r"\{.*\}", answer or "", re.S)
    try:
        value = json.loads(found[0], strict=False) if found else {}
    except ValueError:
        return {}
    if not isinstance(value, dict):
        return {}
    for key, seconds in _HOW_OFTEN.items():
        value[key] = seconds.get(str(value.get(key)).strip().lower())
    manner = clean(value)
    return {**manner, "from": written_from(persona)} if {"like", "talk"} <= manner.keys() else {}
