# SPDX-License-Identifier: Apache-2.0
"""Versioned contract shared by Studio auditions and live speech."""
from __future__ import annotations

import json
from pathlib import Path

from bridge.embodiment import VOICE_REGISTERS

_delivery = json.loads((Path(__file__).resolve().parents[1] / "bridge" / "call-contract.json").read_bytes())["delivery"]
RECIPE = _delivery["recipe"]
SAMPLER = _delivery["sampler"]
MOODS = frozenset(VOICE_REGISTERS) - {"warm"}


class Profile(tuple):
    """The mood references that may be used, and the moods the main one covers with a cue."""

    mood_clips = False  # whether a mood speaks from its own reference on a call, as its bank asks for
    conversational = False  # hear both sides, keep acoustic history, avoid constant stage directions


def profile(file: Path, *, pack_entity: str = "") -> Profile | None:
    """Read once on install. Ignore foreign policies, arbitrary instructions and absent references."""
    try:
        bank = json.loads(file.read_bytes())
        if pack_entity:
            if file.name != "voice_ref.json" or bank["entity"] != pack_entity:
                return None
        elif file.name != f"{bank['entity']}_voice_ref.json":
            return None
        policy = bank["delivery"]
        if policy["recipe"] != RECIPE:
            return None
        refs = bank["registers"]
        def usable(key):
            codes = refs[key]["codes"]
            return (bool(refs[key]["transcript"]) and len(codes) == 10 and len(codes[0]) > 0
                    and all(isinstance(row, list) and len(row) == len(codes[0]) for row in codes))

        if not usable("warm"):
            return None
        registers = frozenset(key for key in MOODS & set(policy["registers"]) if key in refs and usable(key))
        cues = MOODS & set(policy.get("warm_cues", []))
        found = Profile((registers, cues))
        found.mood_clips = policy.get("mood_clips") is True
        found.conversational = policy.get("conversational") is True
        return found if registers or cues or found.conversational else None
    except (KeyError, IndexError, ValueError, TypeError, OSError, AttributeError):
        return None
