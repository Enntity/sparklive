# SPDX-License-Identifier: Apache-2.0
"""Unified Standard Motion Catalog, Automatic Idle/Gesture Forger, and Open-Ended Video Orchestrator.

Powers three clean workflows over Glitter's resident FlashHead + LTX-2.5 + Qwen-Image engine:
  1. Automatic background forging of missing standard idles, emotions & gestures (`MotionForgeManager`).
  2. On-demand SSE generation/regeneration/custom authoring for the Avatar Studio builder UX.
  3. High-level entity video composition:
       - Integrated Avatar Video (`render_avatar_video`): Drama 3 + FlashHead speech + LTX-2.5
         zero-freeze `<speak><gesture><speak>` transitions + optional scene staging.
       - Open-Ended Prompted Video (`compose_open_video`): T2V / I2V / FLF2V / multi-reference
         (Qwen-Image keyframe staging -> LTX-2.5) + optional spoken audio (`script`).
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, AsyncIterator, Callable, Iterator

from . import manner
from .motion_review import LANDING_FRAMES, LARGE_GESTURES, clip_is_natural as clip_is_natural, clip_quality, motion_miss, zoomed
from .source_pack import CLIP_SECTIONS, source_clips
from .builder import (
    IDLE_MOODS,
    LISTENING_NOD,
    _center_crop_rgb512,
    _encode_anchor,
    _portrait_square,
    add_bank_clip,
    add_bank_faces,
    bank_clip_ids,
    bank_gestures,
    bank_matches_pack,
    bank_takes_clips,
    copy_bank_to_pack,
    filmed_clips_dir,
    forget_dreams,
    register_avatar_live,
    remove_avatar,
    remove_bank_clip,
    scene_cache_dir,
    studio_made,
)


# Canonical Standard Motion Catalog (plain-English 1-sentence prompts; aligned with Glitter
# `kStandardMotions` in `src/avatar_server.cpp` and `tools/pack_ltx25.py`).
# An idle is a short forward performance: it starts on the portrait, makes one small excursion (a
# glance, a tilt, a passing smile) and comes back to the portrait, so one clip can follow another
# there. A mood is an excursion from the same face, not a different still. Nothing plays backwards.
PERFORMANCE_FRAMES = 120  # 4.8 s: a free performance, then a bridge back to the portrait
PERFORMANCE_FREE_FRAMES = 73  # the performance itself, filmed with no end frame so it moves freely
# Keep the full model context, but start the return before the subject
# has time to leave the shot. Both passes describe the same performance.
REST_PASS_LATENTS = 14
# Naming a zoom, even to forbid one, makes the video model zoom: say only what the camera does.
_CAMERA = " Static camera, same framing and lighting throughout."
# A thing the words do not bring into the picture is simply there, and one they do not take away fades. Told of both
# hands, a film finds something to do for the second.
_HANDS = ("The person looks into the camera, hands out of sight. Then the hand or hands that do it come up into the picture "
          "from below, with whatever they hold. {name}: {words}. Then the hands, and all that they hold, sink back down out "
          "of the picture." + _CAMERA)

# Takes of one clip, judged by `clip_quality`. Motion and distance are in units of the portrait's
# own contrast; the clips of a hand-made pack come home to about 0.08 and move at 0.012-0.022, and
# an idle filmed here comes home to about 0.06 once it is on the portrait's tones.
MAX_TAKES = 3
OWN_TAKES = 6  # a move in somebody's own words: nobody has tried it on this avatar, or found how it goes best
# The film model rarely gets a hand right from words; the image model nearly always does. So the gesture at its height
# is painted from the portrait first, and the film goes there and home again, in three seconds and one pass. She moves
# on the way to the painting and holds still after it, so it comes late; but with less than 20 frames from there to the
# portrait the hands are gone from one to the next.
CALL_POSES = 2
CALL_FILM = {"frames": 72, "pass_latents": 10, "pose_frame": 40, "home_frame": 64}
# Told of a person's hands, it gives a jellyfish pink ones. Told of the hands, it paints both.
_POSE = ("Keep this exact close-up and this exact figure. The head stays the same size, in the same place. This is the {name} "
         "gesture at its height: {words}. Only the hand or hands that do it are in the picture, close to the face, made of what "
         "the rest of the body is made of. The camera stays this close: the head fills the picture as before, and large things "
         "are only partly seen.")
SCENE_WAIT_S = 2.0  # between tries at a take while a scene is showing
# How many gestures of its own an avatar keeps, besides the standard moves and those it came with.
GESTURES_KEPT = max(1, int(os.environ.get("SPARKLIVE_GESTURES_KEPT") or 24))
# And how many of its dreams, so that one it goes back to is there at once.
DREAMS_KEPT = 24
# Keep the same 87-frame return and full model context. On repeated
# excursions, hand off earlier while the subject is still listening.
REST_FREE_FRAMES = (33, 57, 33, 57)
REST_RETURN_FRAMES = 87
REST_FULL_PASS = 8 * (REST_PASS_LATENTS - 1) + 1
REST_TAKES = len(REST_FREE_FRAMES)


# As a webcam sees it: from "a portrait" the video model pushes its camera in. Of 15 takes of a cartoon, a clay
# figure and a photo, one stayed quiet with that. With the first of these six did.
_REST = "Static webcam shot. The person listens calmly, breathing and blinking."
# Pass two carries nine frames. Settle before the ten-frame blend.
REST_BOOKEND = 84
DIRECTION_MAX = 600  # characters of a direction somebody writes for a clip

_LISTENING_DIRECTIONS = (
    _REST,
    "Static webcam shot. The person listens with a slight smile.",
    "Static webcam shot. The person sits still and listens, lips closed, a slight smile, small movements of the head.",
    "A person listening quietly on a video call. Locked-off camera.",
)


def _listening_direction(takes):
    """The one with the best record on this portrait. What keeps one picture still has another perform, and
    one that has not been tried counts as even."""
    def record(direction):
        good = [not take["missed"] for take in takes if take.get("direction") == direction]
        return (sum(good) + 1) / (len(good) + 2)

    return max(_LISTENING_DIRECTIONS, key=record)


def _listening_plan(takes):
    """Choose a direction and timing from this portrait's reviewed takes."""
    # The fixed return can itself provoke a push-in. If a whole round
    # missed, give the last successful adaptive direction up to four new
    # seeds before trying a fixed return again. Never reuse the footage.
    if sum(bool(t.get("short_bridge") and t["missed"]) for t in takes[-7:]) >= REST_TAKES:
        for t in reversed(takes):
            if not t["missed"]:
                if not t.get("short_bridge") and t.get("direction") in _LISTENING_DIRECTIONS:
                    return t["direction"], False, True
                break
    fixed = (
        sum(t.get("missed") == "held its framing" for t in takes[-4:]) >= 2
        or any(t.get("short_bridge") and not t["missed"] for t in takes)
    )
    return _listening_direction(takes), fixed, False


# How an avatar looks while it speaks in a mood: what the painter is told of its portrait, with what its mouth does, and
# what the engine's eyes must then find in the painting. Named by its features: called "amused" or "pensive",
# a face with the same mouth is judged one way or the other by its eyebrows.
FACES = {
    "soft": ("is sad and worried for a friend: sad eyebrows, slanting up towards the middle, a creased forehead, moist eyes, {}",
             "lips pressed together, not smiling", "Worried or sad, more than on the left"),
    "smile": ("is amused: {}, cheeks lifted, a playful look in the eyes",
              "a warm closed-lip smile", "The lips are closed in a smile"),
    "amped": ("beams with delight: {}, cheeks lifted, eyes bright and slightly narrowed by the smile",
              "a wide open smile showing the upper teeth", "A wide smile with the teeth showing"),
    "curious": ("listens to a friend with pleased interest: eyebrows a little raised, bright eyes, {}",
                "lips just parted with a hint of a smile", "The lips are parted a little, with a hint of a smile"),
    "think": ("considers a hard question: relaxed eyebrows, {}, a serious and gentle look, no smile",
              "lips closed and level", "A level mouth and level eyebrows: calm and serious"),
    "smug": ("gives a sarcastic smirk: {}, one eyebrow raised, heavy eyelids", "one corner of the mouth pulled up",
             "A crooked smirk, with one eyebrow lifted higher than the other"),
    "angry": ("is angry: eyebrows pulled down hard and together, a crease between them, a hard stare, {}",
              "jaw set and lips pressed tight", "Angry: eyebrows pulled down and together over a hard stare"),
    "upset": ("is hurt and about to cry: {}, wet eyes, eyebrows drawn together and up",
              "pouting lips, the corners of the mouth turned down", "Hurt or pouting: the corners of the mouth turned down"),
}
# Two of these that look alike. A painting of one is not held against the other.
_ALIKE = {"smug": "smile", "smile": "smug", "upset": "soft", "soft": "upset"}
# Speech is animated from a portrait, and a mouth that is one drawn line shows nothing to open: it stays a line. Such a
# figure speaks from paintings of itself in the middle of a word. Lips are found and moved without that.
_MID_WORD = ("in the middle of saying a word, the mouth a little open, the upper teeth and the dark inside of the mouth "
             "showing between the lips")
_LIPS = {"instructions": "How is the mouth of this figure drawn?", "criteria": {
    "line": "As a thin line, without lips", "lips": "With lips that have a shape and a colour of their own",
    "other": "It has no mouth, or a snout, a beak or a machine part"}}
TALKING = "talking"  # where a pack keeps them, among its faces
LINE_SURE = 0.7  # less sure than this are a panda's muzzle and a row of lights
_FACE = ("Keep this exact close-up. The same person, hair, face markings, clothes, light and background. The head "
         "stays the same size, in the same place, facing the same way, eyes on the camera. Only the facial "
         "expression changes: the person now {}.")
FACE_TRIES = 8  # a second and a half each
# A crisp portrait alone is filmed as a photograph: the camera creeps in on it and nobody moves. A film that goes
# through a second pose, painted from the portrait in the same framing, is of somebody on camera.
_LEAN = ("Keep this exact close-up and this exact figure: the same face, clothes, background, light and camera. The head "
         "stays the same size. Only the pose changes, as in the next moment of a video call: {}, eyes on the camera. "
         "The figure {}.")
_LEANS = (
    "the head is tilted a little towards the left shoulder",
    "the figure leans back a little with the chin raised",
    "the head is tilted a little towards the right shoulder",
    "the head is turned a little to one side",
)
LEAN_FRAME = 40
LEAN_TRIES = 6  # a second and a half each
# What an avatar rests on in a dream is filmed there, on the way through a pose painted a moment later and back, so that
# one film can follow another. Which directions they have, and the frame that shows the pose. One of them is to spare.
# Each is one short pass: people talk, and a film has only the pauses.
SCENE_RESTS = (("idle-breath", 40), ("idle-shrug", 32), ("idle-fidget", 40),
               ("idle-breath", 32), ("idle-shrug", 40), ("idle-fidget", 32))
SCENE_REST_FILM = {"frames": 96, "pass_latents": 13}
# As `FACE_DRIFT`: less is the portrait again, more is too far to go in a film of a few seconds.
LEAN_DRIFT = (0.4, 2.0)
# A film zooms as far as the painting it goes through.
LEAN_ZOOM = 0.012
# The face an avatar comes home to between its moves. From a laughing photo, which most are, no clip that listens
# with closed lips finds the way back.
_AT_REST = "rests and listens: lips closed, no teeth showing, the start of a smile, a calm friendly look"
_MOUTH = {"instructions": "What is the mouth like?", "criteria": {"closed": "The lips are closed", "open": "The mouth is open, or teeth show"}}
_EYES = {"instructions": "What are the eyes of this figure like?", "criteria": {
    "open": "They are open", "closed": "They are closed", "other": "They are covered, or it has none"}}
# In units of the portrait's own contrast: a repainted face is within 0.32, one whose head moved past 0.55.
FACE_DRIFT = 0.4


def _face_drift(home: bytes, painted: bytes) -> float:
    """How far a painting strays from the portrait where it strays most, which is where the head moved."""
    import numpy as np
    from PIL import Image

    was, now = (np.asarray(_portrait_square(p).resize((64, 64), Image.BOX), dtype=float) for p in (home, painted))
    return float(np.percentile(np.abs(now - was).mean(-1), 95) / max(was.std(), 32.0))


def _idle(
    cid: str, title: str, mood: str, direction: str, aliases: list[str], *, rest: bool = False
) -> dict[str, Any]:
    return {
        "id": cid,
        "title": title,
        "category": "idle",
        "mood": mood,
        "tier": "core",
        "one_shot": False,
        # An avatar rests on its base idles, a few quiet ones in shuffled order. Every other idle is
        # an accent, a move a viewer would know again: it visits now and then, and a mood's own
        # plays as the mood arrives.
        "is_base_idle": rest,
        "decoupled": True,
        "aliases": aliases,
        "prompt": direction if rest else direction + _CAMERA,
        # Rests of a mood start and end on that mood's face, not on the portrait.
        **({"home": mood} if rest and mood != "warm" else {}),
    }


# How an avatar listens in a mood that has a face to rest on.
_RESTS_WITH = {"soft": "quiet concern", "angry": "cold annoyance", "upset": "hurt silence"}


def _resting(direction: str, mood: str) -> str:
    how = _RESTS_WITH[mood]
    return re.sub("listens calmly", f"listens with {how}", direction).replace("a slight smile", how)


STANDARD_MOTION_CATALOG: list[dict[str, Any]] = [
    _idle("idle-warm", "Warm Presence", "warm", _REST, ["idle_warm", "warm", "warm_presence_a"], rest=True),
    _idle("idle-warm-b", "Easy Presence", "warm", _REST, ["idle_warm_b", "warm_presence_b"], rest=True),
    _idle("idle-warm-c", "Calm Presence", "warm", _REST, ["idle_warm_c", "warm_presence_c"], rest=True),
    _idle("idle-warm-d", "Settled Presence", "warm", _REST, ["idle_warm_d", "warm_presence_d"], rest=True),
    # Bad news is not listened to with a smile.
    _idle("idle-soft", "Concerned Presence", "soft", _resting(_REST, "soft"), ["idle_soft"], rest=True),
    _idle("idle-soft-b", "Caring Presence", "soft", _resting(_REST, "soft"), ["idle_soft_b"], rest=True),
    # Nor does anybody get over being cross, or hurt, with the last word.
    _idle("idle-angry", "Cross Presence", "angry", _resting(_REST, "angry"), ["idle_angry"], rest=True),
    _idle("idle-upset", "Hurt Presence", "upset", _resting(_REST, "upset"), ["idle_upset"], rest=True),
    _idle(
        "idle-breath",
        "Deep Breath",
        "warm",
        "The person looks into the camera with soft, attentive eyes. "
        "Slow natural breathing lifts the chest and shoulders, the head shifts a little, and they blink once.",
        ["idle_breath", "idle_breathe", "idle-breathe"],
    ),
    _idle(
        "idle-shrug",
        "Easy Shrug",
        "warm",
        "The person looks at the camera with attentive eyes, glances briefly a little to one side and "
        "back, breathes gently at the shoulders, and blinks once.",
        ["idle_shrug"],
    ),
    _idle(
        "idle-fidget",
        "Natural Shift",
        "warm",
        "The person shifts their weight slightly, eyes glancing briefly to the side and back to the camera, "
        "then blinks.",
        ["idle_fidget", "fidget", "fidget_shift"],
    ),
    _idle(
        "idle-curious",
        "Curious Idle",
        "curious",
        "Static webcam portrait. The person listens with quiet curiosity and steady eye contact. Only subtle natural movement.",
        ["idle_curious", "curious", "curious_a"],
    ),
    _idle(
        "idle-think",
        "Thoughtful Idle",
        "think",
        "Static webcam portrait. The person quietly listens, thoughtful and attentive. Only subtle natural movement.",
        ["idle_think", "think", "think_a", "ponder"],
    ),
    _idle(
        "idle-smug",
        "Playful Idle",
        "smug",
        "Static webcam portrait. The person listens with an amused expression. Only subtle natural movement.",
        ["idle_smug", "smug", "smug_a"],
    ),
    _idle(
        "idle-smile",
        "Smiling Idle",
        "smile",
        "Static webcam shot. The person listens with a gentle, amused smile.",
        ["idle_smile", "happy_idle"],
    ),
    _idle(
        "idle-amped",
        "Excited Idle",
        "amped",
        "Static webcam portrait. The person listens with a delighted smile. Only subtle natural movement.",
        ["idle_amped", "amped", "excited"],
    ),
    {
        "id": "smile",
        "title": "Warm Smile",
        "category": "emotion",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_smile",
        "aliases": ["happy"],
        "prompt": "A genuine warm smile slowly blooming with relaxed eyes.",
        "max_takes": 5,  # its way home misses more often than other moves
    },
    {
        "id": "laugh",
        "title": "Natural Laugh",
        "category": "emotion",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        # Let the laugh finish before the ten-frame blend. Keep the free
        # 57-frame opening, then allow 63 frames to return instead of 39.
        "timing": {"frames": 120, "gesture_frames": 57, "pass_latents": 10, "bookend_frame": 60},
        "max_takes": 6,
        "prompt_key": "std_laugh",
        "aliases": ["chuckle", "giggle", "laughs"],
        "prompt": "A light natural joyful laugh with gentle shoulder movement.",
    },
    {
        "id": "nod",
        "title": "Listening Nod",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "aliases": ["nod_a", "nod-a", "yes", "agree", "confirm", "nods"],
        "prompt": (
            "The person nods yes once in answer to a question. "
            "The chin dips down clearly and lifts back up, eyes on the viewer, lips closed." + _CAMERA
        ),
        "wan_prompt": LISTENING_NOD,
        "max_takes": 5,
        # Cut to the separate return early. With a long free pass this
        # direction often produces a bow. The first pass has no end target.
        "timing": {"frames": 48, "gesture_frames": 17, "bookend_frame": 31},
    },
    {
        "id": "head-shake",
        "title": "Gentle Head Shake",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "aliases": ["head_shake", "no", "nope", "disagree", "headshake"],
        "prompt": "The person shakes their head no in answer to a question, looking at the viewer." + _CAMERA,
        "retry_prompt": "The person shakes their head no in answer to a question.",
    },
    {
        "id": "wave",
        "title": "Friendly Wave",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "hands": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_wave",
        "aliases": ["hi", "hello", "greet", "waves"],
        "prompt": "Give a natural friendly wave to the camera.",
    },
    {
        "id": "thumbs-up",
        "title": "Thumbs Up",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "hands": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_thumbs_up",
        "aliases": ["thumbs_up", "thumbsup", "approve"],
        "prompt": "Give a casual enthusiastic thumbs-up with a warm smile.",
    },
    # What any avatar can do while a job runs (`work`), filmed when its pack has nothing for that (`give_work`).
    *[
        {
            "id": cid, "title": title, "category": "gesture", "mood": "warm",
            "tier": "extended", "one_shot": True, "is_base_idle": False,
            "decoupled": True, "max_takes": 3, "hands": True, "work": work,
            "timing": {"frames": 72, "gesture_frames": 33, "pass_latents": 8, "bookend_frame": 39},
            "prompt": prompt,
        }
        for cid, title, work, prompt in (
            ("lookup-phone", "Check phone", "looks something up on a phone",
             "The person brings a smartphone into view and quietly reads the screen."),
            ("lookup-scroll", "Scroll on phone", "scrolls and reads on a phone",
             "The person brings a smartphone into view, looks down and scrolls quietly through messages."),
        )
    ],
    {
        "id": "peace",
        "title": "Peace Sign",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "hands": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_peace",
        "aliases": ["peace-sign", "peace_sign", "v-sign"],
        "prompt": "Hold up a playful peace sign with a natural smile.",
    },
    {
        "id": "shrug",
        "title": "Casual Shrug",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "hands": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_shrug",
        "aliases": ["shrugs", "dunno"],
        "prompt": "Give a casual natural shrug with relaxed shoulders and an expressive glance.",
    },
    {
        "id": "wink",
        "title": "Playful Wink",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_wink",
        "aliases": ["playful-wink", "winks"],
        "prompt": "Give a playful quick wink with a slight natural smile.",
    },
    {
        "id": "eye-roll",
        "title": "Amused Eye Roll",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_eye_roll",
        "aliases": ["eye_roll", "eyeroll", "oh-you"],
        "prompt": "Give a lighthearted amused eye roll with a subtle smirk.",
    },
]

RETURN_HOME_PROMPT_KEY = "std_return_home"
RETURN_HOME_PROMPT_TEXT = (
    "The person naturally relaxes and settles back into their calm resting pose looking at the camera."
)

ASPECT_RATIO_SIZES: dict[str, tuple[int, int]] = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (512, 512),
}

_CATALOG_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in STANDARD_MOTION_CATALOG}
# Rest clips share a direction. Reserve a distinct run of retry seeds for each variation,
# even if a later request generates just the missing clips in a different order.
_CLIP_IDS = tuple(_CATALOG_BY_ID)
_REST_IDS = tuple(s["id"] for s in STANDARD_MOTION_CATALOG if s.get("is_base_idle"))
_ALIAS_MAP: dict[str, str] = {}
for _spec in STANDARD_MOTION_CATALOG:
    _ALIAS_MAP[_spec["id"]] = _spec["id"]
    for _al in _spec.get("aliases") or []:
        _ALIAS_MAP[re.sub(r"[^a-z0-9]+", "-", _al.lower()).strip("-")] = _spec["id"]


def canon_motion_id(raw: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", str(raw or "").strip().lower()).strip("-")
    return _ALIAS_MAP.get(clean, clean)


def find_standard_motion(raw: str) -> dict[str, Any] | None:
    return _CATALOG_BY_ID.get(canon_motion_id(raw))


def default_direction(clip_id: str) -> str:
    """What a standard clip is filmed from when nobody directs it, as a person would write it: the
    line that holds an idle's camera still is the studio's to add. Empty for a move of the user's own."""
    return str((find_standard_motion(clip_id) or {}).get("prompt") or "").removesuffix(_CAMERA)


def directed(spec: dict[str, Any], direction: Any) -> dict[str, Any]:
    """A clip's spec, filmed from somebody's own direction. With nothing written, or the standard
    words, a standard clip stays the standard one."""
    text = " ".join(str(direction or "").split())[:DIRECTION_MAX]
    if not text or text == default_direction(spec["id"]):
        return spec
    rest = {key: value for key, value in spec.items() if key != "prompt_key"}  # a key is the standard words
    return {**rest, "prompt": text + (_CAMERA if spec.get("category") == "idle" else ""), "direction": text}


def _shares_home(spec: dict[str, Any]) -> bool:
    """Whether a clip is one to rest on where the avatar's own rests are."""
    return spec.get("one_shot") is False and not spec.get("home")


class SceneShowing(RuntimeError):
    """The video model is drawing the scene a call is in, so nothing can be filmed until it closes."""


def _forge(url: str, request: dict[str, Any], begun: Callable[[], None] | None = None) -> dict[str, Any]:
    """Film one take, once no scene is showing. `begun` is called when a streamed one is on screen."""
    until = time.monotonic() + 1800
    while True:
        try:
            return _http_json(url, request, timeout=300.0, begun=begun)
        except SceneShowing:
            if time.monotonic() > until:
                raise
            time.sleep(SCENE_WAIT_S)


def _ask(url: str, request: dict[str, Any], wait_s: float = 2.0, headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Ask the engine's eyes, or its mind in the background. Both give way to speech. Again, then, for as
    long as a caller would wait."""
    until = time.monotonic() + wait_s
    while True:
        try:
            return _http_json(url, request, timeout=10.0, headers=headers)
        except RuntimeError as exc:
            if not re.search("busy|INTERACTIVE_PRIORITY", str(exc)) or time.monotonic() > until:
                raise
            time.sleep(0.1)


def ask_mind(base: str, text: str, wait_s: float, **options: Any) -> str:
    """What the engine's mind answers beside the conversation, which it gives way to."""
    answer = _ask(f"{base}/v1/chat/completions", {
        "model": "default", "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": text}], **options,
    }, wait_s, {"x-lloom-request-class": "background", "x-sparklive-bank": "2"})
    return answer["choices"][0]["message"]["content"] or ""


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 120.0,
    headers: dict[str, str] | None = None,
    begun: Callable[[], None] | None = None,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Accept": "application/json"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        url, data=data, headers=hdrs, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not begun:
                return json.loads(resp.read().decode("utf-8"))
            for line in resp:  # that it is on screen, then how it went
                answer = json.loads(line)
                if answer.get("on_screen"):
                    begun()
            if not answer.get("ok"):
                raise RuntimeError(f"{url}: {answer.get('error')}")
            return answer
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        parsed = {}
        try:
            parsed = json.loads(body)
            msg = parsed.get("error") or parsed.get("message") or body
        except Exception:
            msg = body or str(exc)
        kind = SceneShowing if isinstance(parsed, dict) and parsed.get("scene_showing") else RuntimeError
        raise kind(f"HTTP {exc.code} from {url}: {msg}") from exc


def _engine_visible_avatar_path(host_path: Path, host_packs_root: Path | None = None) -> str:
    eng_dir = os.environ.get("SPARKLIVE_ENGINE_AVATARS_DIR", "").strip()
    if not eng_dir or host_packs_root is None:
        return str(host_path)
    try:
        rel = host_path.resolve().relative_to(host_packs_root.resolve())
        return str(Path(eng_dir) / rel)
    except Exception:
        return str(host_path)


def _decode_data_uri_or_b64(value: str) -> bytes | None:
    s = str(value or "").strip()
    if not s:
        return None
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    elif len(s) < 256 and Path(s).is_file():
        return Path(s).read_bytes()
    try:
        return base64.b64decode(s)
    except Exception:
        return None


def _shows_gesture(name: str, words: str) -> dict[str, Any]:
    return {"instructions": f"The person was asked to make this gesture: {name} ({words}). Is it shown here?", "criteria": {
        "yes": f"The gesture is clearly seen: {name}",
        "something_else": "The hands or body do something else",
        "nothing": "The person just sits there and no gesture is seen",
    }}


# Told only to listen, a cartoon scratches its ear, and a clay figure has an animator's hand reach in.
# Beside the picture a film starts from: a figure whose arms are always in view does not have its hands up.
_RESTS = {"instructions": "What is different in the film?", "criteria": {
    "yes": "Only its face and the way it holds its head and body",
    "hands": "A hand comes up, or it holds something",
    "other": "Somebody else, or somebody else's hand, comes into the picture",
}}


# A cartoon left to itself may turn all the way round.
_FACES_US = {"instructions": "Which way does the figure face in these six moments?", "criteria": {
    "yes": "Towards the camera, or nearly, in all of them",
    "away": "In some of them it is turned so far that its face can hardly be seen",
}}


def _moments(film: Path, count: int = 6, first: bool = False) -> bytes:
    """A row of pictures from a film, evenly apart. With `first`, the one it starts from stands by itself on the left."""
    import av
    from PIL import Image

    with av.open(str(film)) as container:
        frames = [frame.to_image() for frame in container.decode(video=0)]
    left = 280 if first else 0
    row = Image.new("RGB", (left + 256 * count, 256), "white")
    if first:
        row.paste(frames[0].resize((256, 256)))
    for i in range(count):
        row.paste(frames[(i + 1) * (len(frames) - 1) // (count + 1)].resize((256, 256)), (left + 256 * i, 0))
    return _png(row)


def _beside(portrait: bytes, painted: bytes) -> bytes:
    """The face of the portrait and a painting of it, side by side to be compared."""
    from PIL import Image

    pair = Image.new("RGB", (784, 384), "white")
    for x, picture in ((0, portrait), (400, painted)):
        pair.paste(_portrait_square(picture).resize((512, 512)).crop((64, 0, 448, 384)), (x, 0))
    return _png(pair)


def _png(picture: Any) -> bytes:
    from io import BytesIO

    picture.save(out := BytesIO(), "PNG")
    return out.getvalue()


def _encode_data_uri(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _read_image_data_uri(path_or_data: str) -> str:
    s = str(path_or_data or "").strip()
    if s.startswith("data:"):
        return s
    p = Path(s)
    if p.is_file():
        ext = p.suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        return _encode_data_uri(p.read_bytes(), mime)
    return s


def ensure_ltx_prompt(
    glitter_url: str,
    prompt_text_or_key: str,
    *,
    prompt_key_hint: str = "",
    now: bool = False,
) -> str | None:
    """Resolve or hot-encode a prompt for Glitter's resident LTX-2.5.

    Returns a prompt key that exists in Glitter's `prompts_` map, or `None` when the engine
    has no text encoder for a free-text prompt.
    """
    base = glitter_url.rstrip("/")
    try:
        listing = _http_json(f"{base}/v1/live/ltx_prompts", timeout=10.0)
    except Exception:
        return prompt_key_hint or None
    loaded = set(listing.get("prompts") or [])
    if prompt_key_hint and prompt_key_hint in loaded:
        return prompt_key_hint
    raw = str(prompt_text_or_key or "").strip()
    if raw and raw in loaded:
        return raw
    if not raw:
        return str(listing.get("active_prompt") or "") or None

    # Anything else the engine's own text encoder turns into a prompt, keyed by its text.
    try:
        return str(_http_json(f"{base}/v1/live/encode_prompt", {"prompt": raw, "now": now}, timeout=60.0).get("name") or "") or None
    except Exception:
        return None


_FILMING = threading.RLock()


def _validate_adaptive_cut(
    result: dict[str, Any], accent: bool, decoded_frames: int, *, compact: bool = False, clean: bool = False,
) -> None:
    """Check the completed take before it can replace a clip in the bank."""
    performance = 105 if compact else (185 if accent else 249)
    minimum = 41 if accent else (33 if compact else 65)
    # The engine indexes the target inside the return, including nine carried frames.
    keep = result.get("gesture_frames")
    bridge = result.get("return_frames")
    if not (
        result.get("performance_frames") == performance
        and type(keep) is int and keep in range(minimum, performance - 7, 8)
        and bridge in ((47, 55, 63) if accent else (71, 79, 87))
        and result.get("bookend_frame") == bridge + (8 if clean else -3)
        and result.get("return_attempts") in (1, 2)
        and result.get("total_frames") == keep + bridge == decoded_frames
        and decoded_frames % 24 == 0
    ):
        raise RuntimeError("Studio could not verify the chosen cut, carry and return lengths.")


def _another_turn(specs: list[dict[str, Any]], idx: int, planned: int) -> bool:
    """In a batch, a clip whose every take missed is filmed once more after the others, with new
    takes, so that an avatar is finished without anyone asking."""
    again = 1 < planned > idx
    if again:
        specs.append(specs[idx])
    return again


@dataclass
class MotionForgeManager:
    """Coordinates automatic missing-motion backfill and on-demand Avatar Studio clip forging."""

    engine_url: str
    packs_root: Path
    banks_dir: Path
    is_live_active: Callable[[], bool] | None = None
    standby_poll_s: float = 0.5
    auto_forge_enabled: bool = field(
        default_factory=lambda: os.environ.get("SPARKLIVE_AUTO_FORGE_MOTIONS", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    auto_forge_tier: str = field(
        default_factory=lambda: os.environ.get("SPARKLIVE_AUTO_FORGE_TIER", "core").strip().lower()
        or "core"
    )
    # Only a browser calibration lives on the shared avatar mount. Offline
    # CLI jobs use absolute scratch paths on the engine host.
    source_mount: Path | None = None
    registry: Any = None  # the registered avatars, which stay as approved but for the gestures they learn
    _tasks: dict[str, asyncio.Task[Any]] = field(default_factory=dict, init=False, repr=False)
    _clip_state: dict[str, dict[str, str]] = field(default_factory=dict, init=False, repr=False)
    # One clip is filmed at a time on this box, whichever manager asks: they write the same banks.
    _filming: Any = field(default_factory=lambda: _FILMING, init=False, repr=False)
    _resting: Any = field(default_factory=threading.Lock, init=False, repr=False)  # one dream at a time is filmed
    _filmed: dict[tuple[str, str], tuple[float, dict[str, Any]]] = field(default_factory=dict, init=False, repr=False)
    _clip_meta: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict, init=False, repr=False)
    _rests: dict[str, list[dict[str, Any]]] = field(default_factory=dict, init=False, repr=False)  # every take of an avatar at rest
    # Clips deleted here, and films that did not show their gesture. The engine has no way to forget a
    # clip it kept as filmed: it plays one until the avatar next comes on stage, and the studio stops
    # listing it at once.
    _deleted: dict[str, set[str]] = field(default_factory=dict, init=False, repr=False)

    def _base(self) -> str:
        return self.engine_url.rstrip("/")

    def locked(self, slug: str) -> bool:
        return self.registry is not None and slug in self.registry.bound

    def _changing(self, slug: str) -> Any:
        return self.registry.changing(slug, self._pack_dir(slug)) if self.registry else nullcontext()

    def _pack_dir(self, slug: str) -> Path:
        return (self.packs_root / f"{slug}-avatar").resolve()

    def _clips_dir(self, slug: str) -> Path:
        return self._pack_dir(slug) / "clips"

    def _update_pack_manifest_clip(self, slug: str, clip_id: str, spec: dict[str, Any] | None) -> None:
        """Write a clip into the avatar folder's own list of clips, or with no spec take it out."""
        man_path = self._pack_dir(slug) / "manifest.json"
        try:
            meta = json.loads(man_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        cid = canon_motion_id(clip_id)
        # Remove the previous take from every layout, so a legacy copy cannot
        # resurface on recompile after Studio replaces or deletes a clip.
        changed = False
        for section in CLIP_SECTIONS:
            listed = meta.get(section)
            if isinstance(listed, list):
                kept = [
                    c for c in listed
                    if not isinstance(c, dict) or canon_motion_id(str(c.get("id") or "")) != cid
                ]
                if len(kept) != len(listed):
                    meta[section] = kept
                    changed = True
        if spec is None and not changed:
            return
        if spec is not None:
            if not isinstance(meta.get("clips"), list):
                meta["clips"] = []
            clips = meta["clips"]
            one_shot = bool(spec.get("one_shot", spec.get("category") != "idle"))
            base = bool(spec.get("is_base_idle", cid == "idle-warm"))
            style = spec.get("playback_style", "" if one_shot or base else "performance")
            clips.append(
                {
                    "id": cid,
                    "title": str(spec.get("title") or cid),
                    "category": str(spec.get("category") or "gesture"),
                    "mood": str(spec.get("mood") or "warm"),
                    "one_shot": one_shot,
                    "is_base_idle": base,
                    **({"playback_style": style} if style else {}),
                    "video": f"clips/{cid}.mp4",
                    "bookended": True,
                    **({"anchor_mood": spec["home"]} if spec.get("home") else {}),
                    "prompt": str(spec.get("prompt") or ""),
                    **({"direction": str(spec["direction"])} if spec.get("direction") else {}),
                    **({"work": str(spec["work"])} if spec.get("work") else {}),
                    **({"review": spec["review"]} if spec.get("review") else {}),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            if meta.get("pack_tier") == "minimal":
                meta["pack_tier"] = "core"
        man_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def _directions(self, slug: str) -> dict[str, str]:
        """The words somebody wrote for a clip of this avatar, as it was last filmed. A move of the
        user's own has no others; a standard clip is listed only when it was directed."""
        try:
            clips = list(source_clips(self._manifest(slug)))
        except (ValueError, AttributeError):
            return {}
        written: dict[str, str] = {}
        for clip in clips:
            cid = canon_motion_id(str(clip.get("id") or ""))
            own = clip.get("direction") or ("" if cid in _CATALOG_BY_ID else clip.get("prompt"))
            if cid and own:
                written[cid] = str(own).removesuffix(_CAMERA)
        return written

    def _clip_files(self, slug: str, cid: str) -> list[Path]:
        """Where a clip of an avatar the studio made is kept besides the bank: its film, the engine's
        copy when it stayed as filmed, and the copy a starter avatar arrived with, which would be
        adopted again. A hand-made pack's files are not the studio's: for one, nothing."""
        if not (studio_made(self._pack_dir(slug), self.banks_dir, slug) or cid in bank_clip_ids(self.banks_dir, slug)):
            return []
        engine_kept = filmed_clips_dir(slug)
        kept = [
            self._clips_dir(slug) / f"{cid}.mp4",
            self._pack_dir(slug) / "dynamic_pack" / "gestures" / f"{cid}.glitclip",
            *([engine_kept / "gestures" / f"{cid}.glitclip"] if engine_kept else []),
        ]
        return [path for path in kept if path.is_file()]

    def making(self, slug: str) -> bool:
        """Whether a clip of this avatar is being made, or waits its turn."""
        task = self._tasks.get(slug)
        return (task is not None and not task.done()) or any(
            state in ("generating", "queued") for state in (self._clip_state.get(slug) or {}).values()
        )

    def remove_avatar(self, slug: str) -> bool:
        """Delete an avatar's files and what is remembered of it, so one built again under the name
        starts clean. False while a clip is being filmed: a filming would write its bank back."""
        if not self._filming.acquire(blocking=False):
            return False
        try:
            remove_avatar(self.packs_root, self.banks_dir, slug)
            for remembered in (self._tasks, self._clip_state, self._clip_meta, self._rests, self._deleted):
                remembered.pop(slug, None)
            for key in [key for key in self._filmed if key[0] == slug]:
                del self._filmed[key]
        finally:
            self._filming.release()
        return True

    def remove_clip(self, slug: str, clip_id: str) -> dict[str, Any]:
        """Delete one clip of an avatar: out of its bank, its folder and the engine's own store. A
        standard clip can be made again; a move of the user's own is gone. `status` is the answer's."""
        cid = canon_motion_id(clip_id)
        spec = _CATALOG_BY_ID.get(cid) or {}
        title = str(spec.get("title") or cid.replace("-", " ").title())
        if spec.get("is_base_idle"):
            return {"ok": False, "status": 409, "error": f"{title} is a clip the avatar rests on, so it stays."}
        if self.locked(slug) and cid not in bank_clip_ids(self.banks_dir, slug, locked=True):
            return {"ok": False, "status": 409, "error": f"{title} came with this avatar, so it stays."}
        if not self._filming.acquire(blocking=False):  # a filming writes the same bank
            return {"ok": False, "status": 409, "error": "A clip is being made. Delete this one when it is done."}
        try:
            files = self._clip_files(slug, cid)
            if not (files or cid in bank_clip_ids(self.banks_dir, slug)):
                return {"ok": False, "status": 404, "error": f"{title} is not a clip the studio can delete."}
            with self._changing(slug):
                in_bank = self._take_out(slug, cid)
        finally:
            self._filming.release()
        self._show_new_bank(slug, [{"compiled": in_bank}])
        return {"ok": True, "status": 200, "deleted": cid}

    def _take_out(self, slug: str, cid: str) -> bool:
        """Remove a clip and everything remembered of it. True when it was in the bank."""
        for path in self._clip_files(slug, cid):
            path.unlink(missing_ok=True)
        if in_bank := remove_bank_clip(self.banks_dir, slug, cid):
            copy_bank_to_pack(self._pack_dir(slug), self.banks_dir, slug)
        self._update_pack_manifest_clip(slug, cid, None)
        self._deleted.setdefault(slug, set()).add(cid)
        for remembered in (self._clip_state, self._clip_meta):
            remembered.get(slug, {}).pop(cid, None)
        return in_bank

    def _forget_oldest(self, slug: str) -> None:
        """Keep the gestures an avatar learned to a number, dropping those played longest ago. The
        standard moves, what it works with and the clips an avatar came with are not counted."""
        def played(cid: str) -> float:
            film = self._clips_dir(slug) / f"{cid}.mp4"
            return film.stat().st_mtime if film.is_file() else 0.0

        learned = [cid for cid, added in bank_gestures(self.banks_dir, slug).items() if added and cid not in _CATALOG_BY_ID.keys() | self._work(slug).keys()]
        for cid in sorted(learned, key=played, reverse=True)[GESTURES_KEPT:]:
            self._take_out(slug, cid)

    def played(self, slug: str, cid: str) -> None:
        """Keep when a gesture was last played, on its film, for `_forget_oldest`."""
        film = self._clips_dir(slug) / f"{cid}.mp4"
        if film.is_file():
            os.utime(film)

    def _learns(self, slug: str) -> bool:
        return (self._pack_dir(slug) / "identity" / "home.png").is_file() and bank_takes_clips(self.banks_dir, slug)

    def _manifest(self, slug: str) -> dict[str, Any]:
        try:
            manifest = json.loads((self._pack_dir(slug) / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return manifest if isinstance(manifest, dict) else {}

    def find_manner(self, slug: str, persona: str, own: Any = None) -> dict[str, Any]:
        """How an avatar comes across on a call, which its pack says. The engine's mind writes it there from
        who the avatar is, once, and again when that changes. What somebody wrote themselves, which is `own`
        when they do, stays until they send an empty one."""
        def lacks(manifest: dict[str, Any]) -> bool:
            return bool(manifest) and (own is not None or manner.is_stale(manifest.get("manner"), persona))

        manifest = self._manifest(slug)
        if lacks(manifest):
            with self._filming:  # which writes the same file, and takes the engine from the mind
                manifest = self._manifest(slug)
                written = manner.clean(own)
                if not written and persona.strip() and lacks(manifest):
                    written = manner.parse(ask_mind(self._base(), manner.question(persona), 30.0, temperature=0.4, max_tokens=700), persona)
                    if not written:
                        raise ValueError("the mind's answer holds no manner")
                if written and manifest:
                    manifest["manner"] = written
                    with self._changing(slug):
                        (self._pack_dir(slug) / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manner.clean(manifest.get("manner"))

    def learn(self, slug: str, name: str, words: str, show: Callable[[str], None] | None, scene: str = "") -> bool:
        """Make a gesture somebody on a call asked this avatar for, played by `show`. One it does not
        have is filmed now, in seconds, and once it has been seen it is kept in the avatar's pack for the
        next time. A film of something else is not kept. In a dream (`scene`) the avatar looks different,
        so every gesture is filmed there and stays there. Without `show` one it has only counts as played."""
        cid = canon_motion_id(name[:60])
        if cid in ("", "none") or cid.startswith("idle-"):
            return False
        if scene:
            if (there := f"{scene}-{cid}") not in self._engine_films() - self._deleted.get(slug, set()):
                return self._film_for_call(slug, cid, words, show, scene)
            show(there)
            return True
        if cid in bank_gestures(self.banks_dir, slug):
            self.played(slug, cid)
        elif cid not in IDLE_MOODS:
            has = self.inspect_entity_motions(slug)
            if has["learns"] and cid not in {c["id"] for c in [*has["standard"], *has["custom"]] if c["status"] == "ready"}:
                return self._film_for_call(slug, cid, words, show)
        if show:
            show(cid)
        return True

    def forget(self, slug: str, name: str) -> bool:
        """Lose a gesture that an avatar learned and says is not like it, also as filmed in its dreams. True when it
        no longer has it: one it came with stays."""
        cid = canon_motion_id(name[:60])
        with self._filming:  # which may be of this one
            dreamt = {film for film in self._engine_films() if re.fullmatch(rf"dream-[0-9a-f]+-{re.escape(cid)}", film)}
            if learned := bool(bank_gestures(self.banks_dir, slug).get(cid)) and cid not in self._work(slug):
                with self._changing(slug):
                    self._take_out(slug, cid)
            self._deleted.setdefault(slug, set()).update(dreamt)
        self._show_new_bank(slug, [{"compiled": learned}])
        return cid not in bank_gestures(self.banks_dir, slug)

    def _engine_films(self) -> set[str]:
        """The films the engine holds besides the avatars' banks."""
        held = _http_json(f"{self._base()}/v1/live/motion_clips", timeout=8.0).get("dynamic") or {}
        return {str(clip.get("id")) for clip in held.get("clips") or []}

    def _work(self, slug: str) -> dict[str, str]:
        """What this avatar has to do while a job runs, by clip."""
        clips = self._manifest(slug).get("clips") or []
        return {c["id"]: c["work"] for c in clips if isinstance(c, dict) and c.get("id") and c.get("work")}

    def give_work(self, slug: str) -> list[str]:
        """Film what an avatar does with its hands while a job runs: the standard clips for that, unless its pack has
        some of its own. It does without them if that cannot be done."""
        if not self._lacks_work(slug):
            return []
        try:
            return [cid for cid, spec in _CATALOG_BY_ID.items()
                    if spec.get("work") and self._film_for_call(slug, cid, "", None, work=spec["work"])]
        except Exception as exc:
            print(f"[studio] {slug}: nothing to do while a job runs: {exc}", flush=True)
            return []

    def _lacks_work(self, slug: str) -> bool:
        return self._learns(slug) and not self._work(slug)

    def _film_for_call(self, slug: str, cid: str, words: str, show: Callable[[str], None] | None, scene: str = "",
                       work: str = "") -> bool:
        words = words.strip() or str(_CATALOG_BY_ID.get(cid, {}).get("prompt") or cid.replace("-", " "))
        spec = self._select_specs(slug, custom_clips=[{"id": cid, "prompt": words}])[0]
        if work:
            spec["work"] = work
        states = {} if scene else self._clip_state.setdefault(slug, {})
        states[cid] = "generating"
        made = f"{scene}-{cid}" if scene else cid
        clips = self._clips_dir(slug)
        clips.mkdir(parents=True, exist_ok=True)
        flaw = "was seen"
        try:
            with self._filming, tempfile.TemporaryDirectory(prefix=".take-", dir=clips) as tmp:
                if not scene and cid in bank_gestures(self.banks_dir, slug):  # filmed while this one waited
                    if show:
                        show(cid)
                    states[cid] = "ready"
                    return True
                flaw = self._film_through_pose(slug, spec, made, Path(tmp), show, scene)
                if not flaw and not scene:
                    self._show_new_bank(slug, [self.forge_single_motion_sync(slug, {**spec, "live_take": True})])
                states[cid] = "missing" if flaw else "ready"
        except Exception:
            states[cid] = "missing"
            raise
        finally:  # the engine holds the film either way, and would play one that is not it the next time
            rejected = self._deleted.setdefault(slug, set())
            (rejected.discard if states[cid] == "ready" else rejected.add)(made)
        return not flaw

    def _film_through_pose(self, slug: str, spec: dict[str, Any], made: str, folder: Path,
                           show: Callable[[str], None] | None = None, scene: str = "") -> str:
        """Paint a gesture at its height and film it through that. The engine holds the film, as `made`. Returns what
        the film never did, or nothing when it is good."""
        from PIL import Image

        began = time.monotonic()
        name = spec["id"].replace("-", " ")
        # Whoever works is not smiling into the camera.
        words = spec["prompt"].rstrip(".") + (", absorbed, lips closed" if spec.get("work") else "")
        asked = _shows_gesture(name, words)
        shows = lambda png, waited_for=False: self._shows(png, "One moment", name, asked, waited_for)
        # In a dream the engine works from the picture it is living in.
        home = {} if scene else {"image_path": _engine_visible_avatar_path(self._pack_dir(slug) / "identity" / "home.png", self.packs_root)}
        # Without its name, a gesture described by the hands alone is filmed as just that.
        prompt = _HANDS.format(name=name.capitalize(), words=words)
        prompt = ensure_ltx_prompt(self._base(), prompt, now=bool(show)) or prompt
        read = time.monotonic()
        pose = folder / "pose.png"
        self._paint_pose({**(home or {"on_stage": True}), "now": bool(show)}, name, words, pose, lambda png: shows(png, bool(show)))
        painted = time.monotonic()
        shown = 0.0

        def on_screen() -> None:
            nonlocal shown
            shown = time.monotonic()
            show(made)

        take = _forge(f"{self._base()}/v1/live/forge_gesture", {
            "id": made, "entity": slug, "prompt": prompt, "mood": spec["mood"], "one_shot": True, **home,
            **CALL_FILM, "decoupled_return": False, "bookend_home": True,
            "bookend_settle": False, "match_portrait_tone": True, "stream": bool(show), "now": bool(show),
            "seed": random.SystemRandom().randint(1, 2_147_483_646), "live_take": True, "force": True,
            **({"pose_path": _engine_visible_avatar_path(pose, self.packs_root)} if pose.exists() else {}),
        }, on_screen if show else None)
        if show and not shown:  # by an engine that cannot show it any sooner
            on_screen()
        # Whoever asked for it has it. It is kept when the film shows it too, at its height at least, and
        # nobody waits to hear that.
        strip = Image.frombytes("RGB", tuple(take["preview_size"]), base64.b64decode(take["preview_rgb_b64"]))
        side = strip.height
        seen = lambda x: shows(_png(strip.crop((x, 0, x + side, side))))
        flaw = "stayed in one shot" if take.get("cuts") else "" if any(map(seen, (side, 0, *range(2 * side, strip.width, side)))) else "showed the gesture"
        now = shown or time.monotonic()
        print(f"[studio] {slug} '{name}': ready in {now - began:.1f} s (read {read - began:.1f}, "
              f"painted {painted - read:.1f}, filmed {now - painted:.1f}), {f'not kept: it never {flaw}' if flaw else 'kept'}", flush=True)
        return flaw

    def _film_hands(self, slug: str, spec: dict[str, Any], trial: Path, on_take: Callable[[int, int, str], None] | None) -> dict[str, Any]:
        """Film a gesture for an avatar's pack in the way one is filmed that somebody on a call asks for."""
        made = "new-take"  # not by its name: whoever is on the stage meanwhile might play it
        flaw = ""
        for take in range(MAX_TAKES):
            if on_take:
                on_take(take + 1, MAX_TAKES, flaw)
            flaw = self._film_through_pose(slug, spec, made, trial.parent)
            if not flaw:
                return self._save_take(slug, spec, trial=trial, made=made)
        raise RuntimeError(f"no take of '{spec.get('title') or spec['id']}' {flaw}")

    def _paint_pose(self, home: dict[str, Any], name: str, words: str, pose: Path, shows: Callable[[bytes], bool]) -> None:
        """Paint the gesture at its height, for a film to go through. The last try will do, whatever it shows."""
        for _ in range(CALL_POSES):
            try:
                res = _http_json(f"{self._base()}/v1/images/edits", {
                    "prompt": _POSE.format(name=name, words=words.rstrip(".")), "width": 512, "height": 512,
                    **home, "steps": 4, "same_size": True,  # a pose to film through, not a picture to keep
                    "seed": random.SystemRandom().randint(1, 2_147_483_646), "response_format": "b64_json"}, timeout=60.0)
                paintings = [base64.b64decode(painted["b64_json"]) for painted in res["data"]]
            except Exception as exc:
                print(f"[studio] no painting of '{name}' to film: {exc}", flush=True)
                return
            # From a painting further away the film cannot come home smoothly. It will do for what only fits there.
            for painting in reversed(paintings):
                pose.write_bytes(painting)
                if shows(painting):
                    return

    def _shows(self, png: bytes, what: str, name: str, asked: dict[str, Any], waited_for: bool) -> bool:
        """Whether a picture shows what it was made for, to the engine's own eyes. Without any, it does.
        When nobody waits for it, there is time until they are free, and it is not taken unseen."""
        try:
            return self._look(png, f"{what} of a person on a video call.", asked, 2.0 if waited_for else 20.0)["choice"] == "yes"
        except Exception as exc:
            print(f"[studio] could not look at '{name}': {exc}", flush=True)
            return waited_for or "busy" not in str(exc)

    def _look(self, png: bytes, what: str, asked: dict[str, Any], seconds: float = 20.0) -> dict[str, Any]:
        return _ask(f"{self._base()}/v1/systemone", {
            "images": [_encode_data_uri(png, "image/png")], "state": what, "remember": False,
            "questions": {"shows": {"type": "choice", **asked}},
        }, seconds)["answers"]["shows"]

    def _strays(self, film: Path, spec: dict[str, Any]) -> str:
        """What the numbers of a take cannot tell. An engine without eyes sees nothing wrong."""
        try:
            seen = self._look(_moments(film, first=True), "On the left, apart, a figure as it usually is. Then six moments of one "
                              "short film of it.", _RESTS)["choice"]
            if seen == "other":
                return "stayed alone in the picture"
            if seen == "hands" and not spec.get("one_shot"):
                return "kept its hands down"
            moments = _moments(film)
            if self._look(moments, "Six moments of one short film for a video call.", _FACES_US)["choice"] == "away":
                return "kept facing the camera"
        except Exception as exc:
            print(f"[studio] could not look at '{film.stem}': {exc}", flush=True)
            return ""
        if not spec.get("one_shot") or film.stem not in LARGE_GESTURES and not spec.get("work"):
            return ""
        name = film.stem.replace("-", " ")
        asked = _shows_gesture(name, spec.get("work") or spec["title"])
        return "" if self._shows(moments, "Six moments of one short film", name, asked, waited_for=False) else "showed the gesture"

    def _save_take(self, slug: str, spec: dict[str, Any], *, trial: Path, made: str = "") -> dict[str, Any]:
        """Put the take that was just seen, which the engine still holds, as `made`, into the avatar's bank."""
        res = _http_json(f"{self._base()}/v1/live/forge_gesture", {
            "id": made or spec["id"], "keep_take": True, "export_mp4_path": _engine_visible_avatar_path(trial, self.packs_root),
            # In the bank it needs its own way home.
            "bookend_settle": True, "image_path": _engine_visible_avatar_path(self._pack_dir(slug) / "identity" / "home.png", self.packs_root),
        }, timeout=60.0)
        if not trial.is_file() and res.get("b64_mp4"):
            trial.write_bytes(base64.b64decode(res["b64_mp4"]))
        add_bank_clip(self.banks_dir, slug, {**spec, "added": spec.get("added") or self.locked(slug)}, str(res["latent_dtype"]),
                      list(res["latent_shape"]), base64.b64decode(res["latent_b64"]))
        return {"ok": True, "id": spec["id"], "compiled": True, "engine": "ltx25", "duration_s": res["total_frames"] / 25,
                "url": f"/v1/studio/clip/{slug}/{trial.name}", "bytes": trial.stat().st_size}

    def inspect_entity_motions(self, slug: str) -> dict[str, Any]:
        """Return unified Ready / Generating / Missing inventory across Glitter + local Studio clips."""
        glitter_inv: dict[str, Any] = {}
        health: dict[str, Any] = {}
        try:
            health = _http_json(f"{self._base()}/health", timeout=6.0)
        except Exception:
            health = {}
        try:
            glitter_inv = _http_json(f"{self._base()}/v1/live/motion_clips", timeout=8.0)
        except Exception:
            glitter_inv = {}
        # The engine lists the clips of whoever is on its stage: they count only when that is this avatar.
        if glitter_inv.get("entity") != slug:
            glitter_inv = {}

        caps = health.get("capabilities") or {}
        has_ltx_forge = bool(caps.get("motion_forge") or caps.get("ltx_video"))
        has_wan = bool(caps.get("video_gen")) and not has_ltx_forge

        deleted = self._deleted.get(slug) or set()
        ready_glitter: dict[str, dict[str, Any]] = {}
        for item in glitter_inv.get("standard") or []:
            cid = canon_motion_id(str(item.get("id") or ""))
            if item.get("status") == "ready" and cid not in deleted:
                ready_glitter[cid] = item
        dyn_by_id: dict[str, dict[str, Any]] = {}
        in_bank = bank_clip_ids(self.banks_dir, slug)
        for c in (glitter_inv.get("dynamic") or {}).get("clips") or []:
            cid = canon_motion_id(str(c.get("id") or ""))
            # The engine still holds what was filmed on a call, on no disk. It is the avatar's if it was kept.
            if cid and cid not in deleted and (cid in in_bank or c.get("disk_path") != ""):
                dyn_by_id[cid] = c
        written, work = self._directions(slug), self._work(slug)
        # a clip the studio can delete: one it holds, other than the clips the avatar rests on
        removable = lambda cid, rest=False: not rest and (cid in in_bank or bool(self._clip_files(slug, cid)))

        clips_dir = self._clips_dir(slug)
        live_states = dict(self._clip_state.get(slug) or {})  # a copy: a stream may add a clip while this is read
        live_meta = self._clip_meta.get(slug) or {}

        standard_out: list[dict[str, Any]] = []
        missing_all: list[str] = []
        missing_core: list[str] = []
        seen_std: set[str] = set()

        for spec in STANDARD_MOTION_CATALOG:
            cid = spec["id"]
            seen_std.add(cid)
            mp4_file = clips_dir / f"{cid}.mp4"
            has_mp4 = mp4_file.is_file() and mp4_file.stat().st_size > 1024
            g_item = ready_glitter.get(cid)
            d_item = dyn_by_id.get(cid)
            cur_state = live_states.get(cid)
            if cur_state in ("generating", "queued"):
                status = cur_state
            elif g_item or d_item or has_mp4:
                status = "ready"
            else:
                status = "missing"
                missing_all.append(cid)
                if spec.get("tier") == "core":
                    missing_core.append(cid)

            source = "none"
            if d_item:
                source = "dynamic_pack"
            elif g_item:
                source = str(g_item.get("source") or "wander_bank")
            elif has_mp4:
                source = "studio_clip"

            extra = live_meta.get(cid) or {}
            standard_out.append(
                {
                    "id": cid,
                    "title": spec["title"],
                    "category": spec["category"],
                    "mood": spec["mood"],
                    "tier": spec["tier"],
                    "one_shot": spec["one_shot"],
                    "decoupled": spec["decoupled"],
                    "prompt": spec["prompt"],
                    "prompt_key": spec.get("prompt_key", ""),
                    "work": spec.get("work", ""),
                    # what it is filmed from if made again: somebody's own words, or the standard ones
                    "direction": written.get(cid) or default_direction(cid),
                    "default_direction": default_direction(cid),
                    "status": status,
                    "source": source,
                    "removable": status == "ready" and removable(cid, bool(spec.get("is_base_idle"))),
                    "preview_url": f"/v1/studio/clip/{slug}/{cid}.mp4" if has_mp4 else None,
                    "duration_s": (d_item or {}).get("duration_s") or extra.get("duration_s"),
                    "bookend_psnr_db": extra.get("bookend_psnr_db"),
                }
            )

        # Include any user/entity-authored custom clips not in the standard catalog
        custom_out: list[dict[str, Any]] = []
        # The live forge can compile a gesture without an MP4 sidecar.
        custom_ids = bank_clip_ids(self.banks_dir, slug, gestures_only=True) - seen_std
        for cid, d_item in dyn_by_id.items():
            if cid not in seen_std:
                custom_ids.add(cid)
        for cid, state in live_states.items():  # a new move shows while it is being made
            if cid not in seen_std and state in ("generating", "queued"):
                custom_ids.add(cid)
        if clips_dir.is_dir():
            for mp4 in sorted(clips_dir.glob("*.mp4")):
                cid = canon_motion_id(mp4.stem)
                if cid and cid not in seen_std:
                    custom_ids.add(cid)
        for cid in sorted(custom_ids):
            d_item = dyn_by_id.get(cid)
            mp4_file = clips_dir / f"{cid}.mp4"
            has_mp4 = mp4_file.is_file()
            custom_out.append(
                {
                    "id": cid,
                    "title": cid.replace("-", " ").title(),
                    "category": str((d_item or {}).get("category") or "gesture"),
                    "mood": str((d_item or {}).get("mood") or "warm"),
                    "one_shot": bool((d_item or {}).get("one_shot", True)),
                    "prompt": str((d_item or {}).get("prompt") or ""),
                    "direction": written.get(cid, ""),
                    "default_direction": "",
                    "work": work.get(cid, ""),
                    "status": live_states.get(cid) or "ready",
                    "source": "dynamic_pack" if d_item else ("studio_clip" if has_mp4 else "bank"),
                    "removable": (live_states.get(cid) or "ready") == "ready" and removable(cid),
                    "preview_url": f"/v1/studio/clip/{slug}/{cid}.mp4" if has_mp4 else None,
                    "duration_s": (d_item or {}).get("duration_s"),
                }
            )

        task = self._tasks.get(slug)
        return {
            "ok": True,
            "entity": slug,
            "engine": "ltx25" if has_ltx_forge else ("wan_motion" if has_wan else "none"),
            "motion_forge": has_ltx_forge,
            "learns": has_ltx_forge and self._learns(slug),
            "manner": manner.clean(self._manifest(slug).get("manner")),
            "workingProp": str(self._manifest(slug).get("workingProp") or "").strip()[:300],
            "dreams": [kind for kind, can in (
                ("me", caps.get("scene_compile")), ("scene", caps.get("ltx_video") and caps.get("ltx_prompt_encoder"))) if can],
            "learned": [c for c, added in bank_gestures(self.banks_dir, slug).items() if added],
            "video_gen": bool(caps.get("video_gen")),
            "auto_forge_enabled": self.auto_forge_enabled,
            "auto_forging": bool(task is not None and not task.done()),
            "live_active": bool(self.is_live_active()) if self.is_live_active else False,
            "standard": standard_out,
            "custom": custom_out,
            "missing_ids": missing_all,
            "missing_core_ids": missing_core,
        }

    def forge_single_motion_sync(self, slug: str, spec: dict[str, Any], **how: Any) -> dict[str, Any]:
        """Film one clip, one at a time. The engine films one at a time anyway, and two filmings of a
        clip (a page that gave up on a stream and asked again) would write the same files and the
        same bank. A request that waited while its clip was filmed takes that filming."""
        asked, key = time.monotonic(), (slug, canon_motion_id(str(spec.get("id") or "")))
        with self._filming:
            filmed = self._filmed.get(key)
            if filmed and filmed[0] >= asked:
                return filmed[1]
            res = self._film(slug, spec, **how)
            self._filmed[key] = (time.monotonic(), res)
            if res.get("ok"):
                self._deleted.get(slug, set()).discard(key[1])  # made again: listed again
            return res

    def _film(self, slug: str, spec: dict[str, Any], **how: Any) -> dict[str, Any]:
        # The current take stays playable until the new one passes review.
        clips = self._clips_dir(slug)
        clips.mkdir(parents=True, exist_ok=True)
        cid = canon_motion_id(str(spec.get("id") or ""))
        if not cid:
            raise ValueError("motion clip id is required")
        if self.locked(slug):
            if not bank_takes_clips(self.banks_dir, slug, cid, rest=_shares_home(spec), locked=True) or (
                    (clips / f"{cid}.mp4").is_file() and cid not in bank_clip_ids(self.banks_dir, slug, locked=True)):
                raise ValueError(f"{cid.replace('-', ' ').title()} came with this avatar, so it stays.")
            # What follows approves the pack as it then is, so only the new gesture may be new in it.
            self.registry.approved(slug, self._pack_dir(slug))
            if not bank_matches_pack(self._pack_dir(slug), self.banks_dir, slug):
                raise ValueError("The engine's copy of this avatar is not the approved one.")
        if home := spec.get("home"):
            self._paint_faces(slug, home)
        with tempfile.TemporaryDirectory(prefix=".take-", dir=clips) as tmp:
            trial = Path(tmp) / f"{cid}.mp4"
            res = (self._save_take if spec.get("live_take") else self._film_take)(slug, spec, trial=trial, **how)
            if self.locked(slug) and not res.get("compiled"):
                raise ValueError("A registered avatar only learns gestures its bank can hold.")
            if res.get("ok") and trial.is_file():
                with self._changing(slug):
                    try:
                        saved = trial.replace(clips / trial.name)
                        res["mp4_path"] = str(saved)
                        self._update_pack_manifest_clip(slug, cid, {**spec, "review": res.get("review")})
                        if res.get("compiled"):
                            self._forget_oldest(slug)
                            copy_bank_to_pack(self._pack_dir(slug), self.banks_dir, slug)
                    except OSError:
                        self._take_out(slug, cid)  # not one half in the bank and half in the pack
                        raise
            return res

    def _paint_faces(self, slug: str, needed: str) -> None:
        """Paint the face this avatar has in each mood, those it has none for yet. The engine animates speech from it. A mood
        that no painting shows is spoken with the usual face; without `needed` there is none to film."""
        pack = self._pack_dir(slug)
        portrait, faces = pack / "identity" / "home.png", pack / "identity" / "faces"
        if (faces / f"{needed}.png").is_file():
            return
        speaks = (faces / TALKING).is_dir()  # it has faces to speak with, and only rests on this one
        found: dict[str, bytes] = {}
        for mood in (needed,) if speaks else [m for m in FACES if not (faces / f"{m}.png").is_file()]:
            words, lips, _ = FACES[mood]
            for painted in self._repaint(portrait, words.format(lips)):
                seen = self._look(_beside(portrait.read_bytes(), painted), "The same face twice on a video call. On the left as it usually is.", {
                    "instructions": "Which expression is on the face on the right?",
                    "criteria": {name: looks for name, (_, _, looks) in FACES.items() if name != _ALIKE.get(mood)}})
                if seen["choice"] == mood and seen["confidence"] >= 0.8:
                    found[mood] = painted
                    break
            else:
                print(f"[studio] {slug}: no painting of the '{mood}' face", flush=True)
                if mood == needed:
                    raise RuntimeError(f"no painting showed the '{mood}' face")
        with self._changing(slug):
            if not speaks:
                add_bank_faces(self._base(), self.banks_dir, slug, found)
            faces.mkdir(parents=True, exist_ok=True)
            for mood, painted in found.items():
                (faces / f"{mood}.png").write_bytes(painted)
            copy_bank_to_pack(pack, self.banks_dir, slug)

    def give_speech(self, slug: str) -> bool:
        """Paint the faces a figure with a line for a mouth speaks with, its usual one and one for each mood. A mood
        that no painting shows is spoken with the usual one. False for a figure that needs none."""
        pack = self._pack_dir(slug)
        portrait, talking = pack / "identity" / "home.png", pack / "identity" / "faces" / TALKING
        drawn = self._look(_png(_portrait_square(portrait.read_bytes())), "A portrait for a video call.", _LIPS)
        if drawn["choice"] != "line" or drawn["confidence"] < LINE_SURE:
            return False
        found: dict[str, bytes] = {}
        for mood, words in (("neutral", "is {}"), *((mood, words) for mood, (words, _, _) in FACES.items())):
            for painted in self._repaint(portrait, words.format(_MID_WORD)):
                if self._look(painted, "A portrait for a video call.", _MOUTH)["choice"] == "open":
                    found[mood] = painted
                    break
            else:
                print(f"[studio] {slug}: no painting of the '{mood}' face in the middle of a word", flush=True)
                if mood == "neutral":
                    raise RuntimeError("no painting showed the mouth open")
        with self._changing(slug):
            usual = dict.fromkeys(("neutral", "warm", *FACES, *IDLE_MOODS), found["neutral"])
            add_bank_faces(self._base(), self.banks_dir, slug, {**usual, **found})
            talking.mkdir(parents=True, exist_ok=True)
            for mood, painted in found.items():
                (talking / f"{mood}.png").write_bytes(painted)
            copy_bank_to_pack(pack, self.banks_dir, slug)
        return True

    def _repaint(self, portrait: Path, words: str, side: int = 512, scene: str = "") -> Iterator[bytes]:
        """The portrait with another expression, for as long as there are tries. One whose head moved is left out."""
        for _ in range(FACE_TRIES):
            res = _http_json(f"{self._base()}/v1/images/edits", {
                "prompt": _FACE.format(words), "width": side, "height": side, "steps": 4 if scene else 8,
                **({"scene": scene, "now": True} if scene else {}),  # it is about to speak there
                "image_path": _engine_visible_avatar_path(portrait, self.packs_root),
                "seed": random.SystemRandom().randint(1, 2_147_483_646), "response_format": "b64_json"}, timeout=120.0)
            painted = base64.b64decode(res["data"][0]["b64_json"])
            if _face_drift(portrait.read_bytes(), painted) <= FACE_DRIFT:
                yield painted

    def dreamt(self, slug: str, scene: str) -> None:
        """An avatar is in this dream now. The ones it was in longest ago are forgotten."""
        picture = (scene_cache_dir() or Path()) / f"{slug}_{scene}.png"
        if picture.is_file():
            os.utime(picture)
        forget_dreams(slug, keep=DREAMS_KEPT)

    def read_rests(self) -> None:
        """Have the engine read what `rest_in` films while nobody is on a call. To load what reads it holds one up."""
        for cid, _ in SCENE_RESTS:
            ensure_ltx_prompt(self._base(), _CATALOG_BY_ID[cid]["prompt"])

    def rest_in(self, slug: str, scene: str) -> None:
        """In a dream of itself an avatar rests as it does at home, on films of it there. The engine keeps them with the
        dream. They are made while the call goes on, and shown one after the other from the first on."""
        stage = f"{self._base()}/v1/live/stage"
        clips = self._clips_dir(slug)
        try:
            clips.mkdir(parents=True, exist_ok=True)
            with self._resting, tempfile.TemporaryDirectory(prefix=".rest-", dir=clips) as tmp:
                home, pose = Path(tmp) / "home.png", Path(tmp) / "pose.png"
                home.write_bytes(base64.b64decode(_http_json(stage, timeout=10.0)["image_b64"]))
                seen, painted = (_engine_visible_avatar_path(p, self.packs_root) for p in (home, pose))
                self._speak_in(slug, scene, home, pose)
                for take in range(2 * len(SCENE_RESTS)):
                    kept = int(_http_json(stage, {"scene": scene}, timeout=60.0)["rests"])  # an error, once that is over
                    if kept >= len(SCENE_RESTS):
                        return
                    cid, frame = SCENE_RESTS[kept]
                    try:
                        if self._paint_lean(seen, home, take, "warm", pose, scene):
                            prompt = _CATALOG_BY_ID[cid]["prompt"]
                            _http_json(f"{self._base()}/v1/live/forge_gesture", {
                                "id": f"{scene}-rest", "entity": slug, "scene": scene,
                                "prompt": ensure_ltx_prompt(self._base(), prompt) or prompt, "one_shot": False,
                                **SCENE_REST_FILM, "pose_path": painted, "pose_frame": frame, "decoupled_return": False,
                                "bookend_home": True, "bookend_settle": False, "match_portrait_tone": True, "live_take": True,
                                "now": False, "force": True, "seed": random.SystemRandom().randint(1, 2_147_483_646)}, timeout=300.0)
                    except Exception as exc:  # the engine drops it for anything the avatar is asked for
                        print(f"[studio] {slug} in {scene}, take {take}: {exc}", flush=True)
        except Exception as exc:
            print(f"[studio] {slug} in {scene}, no more films: {exc}", flush=True)

    def _speak_in(self, slug: str, scene: str, home: Path, face: Path) -> None:
        """A figure that has faces to speak with gets one for this dream too, on the picture it is in there."""
        stage = f"{self._base()}/v1/live/stage"
        if not (self._pack_dir(slug) / "identity" / "faces" / TALKING).is_dir():
            return
        if _http_json(stage, {"scene": scene}, timeout=60.0).get("face", True):  # it has one, or the engine takes none
            return
        for _ in range(FACE_TRIES):
            try:
                for painted in self._repaint(home, "is " + _MID_WORD, scene=scene):
                    # Nobody looks whether the mouth is open: on a call that takes seconds, and closed it is no worse.
                    face.write_bytes(painted)
                    _http_json(stage, {"scene": scene, "face_path": _engine_visible_avatar_path(face, self.packs_root)}, timeout=60.0)
                    return
            except Exception as exc:  # the engine drops it for anything the avatar is asked for
                print(f"[studio] {slug} in {scene}, a face to speak with: {exc}", flush=True)

    def _paint_lean(self, image_path: str, home: Path, which: int, mood: str, pose: Path, scene: str = "") -> bool:
        """Paint the portrait a moment later, in this mood, for a film to go through. Not every figure leans every way."""
        face = FACES[mood][0].format(FACES[mood][1]) if mood in FACES else _AT_REST
        for lean in range(which, which + LEAN_TRIES):
            res = _http_json(f"{self._base()}/v1/images/edits", {
                "prompt": _LEAN.format(_LEANS[lean % len(_LEANS)], face), "width": 512, "height": 512, "steps": 4 if scene else 8,
                "image_path": image_path, "seed": random.SystemRandom().randint(1, 2_147_483_646), "scene": scene, "response_format": "b64_json"}, timeout=300.0)
            painted = base64.b64decode(res["data"][0]["b64_json"])
            if LEAN_DRIFT[0] <= _face_drift(home.read_bytes(), painted) <= LEAN_DRIFT[1] and zoomed(home.read_bytes(), painted) <= LEAN_ZOOM:
                pose.write_bytes(painted)
                return True
        print(f"[studio] no painting of {home.name} a moment later", flush=True)
        return False

    def at_rest(self, portrait: Path) -> bytes:
        """A portrait with its lips closed: itself, if they are, or if nothing can be done about it."""
        mouth = lambda png: self._look(png, "A portrait for a video call.", _MOUTH)["choice"]
        was = portrait.read_bytes()
        try:
            if mouth(was) == "open":
                return next((painted for painted in self._repaint(portrait, _AT_REST, 768) if mouth(painted) == "closed"), was)
        except Exception as exc:
            print(f"[studio] could not close the lips of a portrait: {exc}", flush=True)
        return was

    def blinks(self, portrait: bytes, frame: Any) -> bool:
        """Whether a film of an open-eyed portrait was caught with the eyes closed. It would rest like that for good."""
        from PIL import Image

        try:
            eyes = lambda png: self._look(png, "A portrait for a video call.", _EYES)["choice"]
            return eyes(_png(Image.fromarray(frame))) == "closed" != eyes(portrait)
        except Exception as exc:
            print(f"[studio] could not look at the eyes of a home frame: {exc}", flush=True)
            return False

    def film_source_motion(
        self, home: Path, trial: Path, seed: int, *, on_review: Callable[[dict[str, Any]], None] | None = None,
        spare_rest_seeds: list[int] | None = None, audition: bool = False, reference_only: bool = False,
        rest_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Offline Studio take. Never install footage in the running avatar or a bank."""
        if trial.stem not in (*_REST_IDS, "laugh") or trial.exists() or not home.is_file():
            raise ValueError("Expected a portrait and an unused Studio motion path")
        with self._filming:
            return self._film_take(
                "studio-preview", _CATALOG_BY_ID[trial.stem], trial=trial,
                seed=seed, engine="ltx25", source_home=home, on_review=on_review, spare_rest_seeds=spare_rest_seeds,
                audition=audition, reference_only=reference_only, rest_history=rest_history,
            )

    def _film_take(
        self,
        slug: str,
        spec: dict[str, Any],
        *,
        trial: Path,
        source_home: Path | None = None,
        audition: bool = False,
        reference_only: bool = False,
        rest_history: list[dict[str, Any]] | None = None,
        spare_rest_seeds: list[int] | None = None,
        on_review: Callable[[dict[str, Any]], None] | None = None,
        seed: int = 0,
        engine: str = "auto",
        enqueue: bool = False,
        wan_pack_path: str = "",
        on_take: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Synchronously forge one idle/emotion/gesture clip via resident LTX-2.5 (or Wan fallback).
        `on_take` hears of each take as it starts: its number, how many there may be, and what the
        take before it never did."""
        if reference_only and (source_home is None or enqueue or trial.stem != "idle-warm" or audition):
            raise ValueError("Expected a separate offline listening take")
        if audition and (source_home is None or enqueue):
            raise ValueError("Auditions are offline only")
        cid = trial.stem
        category = str(spec.get("category") or "gesture")
        mood = str(spec.get("mood") or "warm")
        one_shot = bool(spec.get("one_shot", category != "idle"))
        decoupled = bool(spec.get("decoupled", True))
        prompt_text = str(spec.get("prompt") or "")
        standard = _CATALOG_BY_ID.get(cid, {})
        if prompt_text != standard.get("prompt") or spec.get("direction"):
            standard = {}  # custom words also keep control of duration and retries
        prompt_key_hint = str(spec.get("prompt_key") or "")
        eff_seed = int(seed) if int(seed or 0) > 0 else random.SystemRandom().randint(1, 2_147_483_646)

        if int(seed or 0) > 0 and cid in _REST_IDS:
            eff_seed = (eff_seed - 1 + _REST_IDS.index(cid) * REST_TAKES) % 2_147_483_646 + 1

        out_mp4 = trial
        home = spec.get("home", "")
        home_png = source_home or self._pack_dir(slug) / "identity" / (f"faces/{home}.png" if home else "home.png")
        # A scratch job uses its own shared absolute path. The deployed
        # avatar directory mapping applies only to hosted packs.
        mapped_root = self.source_mount if source_home else self.packs_root

        health = _http_json(f"{self._base()}/health", timeout=8.0)
        caps = health.get("capabilities") or {}
        use_ltx = (engine == "ltx25") or (engine == "auto" and bool(caps.get("motion_forge") or caps.get("ltx_video")))
        # A nod or a wink is told by its movement. What a still picture shows is filmed through one.
        if (use_ltx and not source_home and one_shot and _CATALOG_BY_ID.get(cid, {"hands": True}).get("hands")
                and cid not in IDLE_MOODS and home_png.is_file() and bank_takes_clips(self.banks_dir, slug, cid)):
            return self._film_hands(slug, {**spec, "id": cid, "mood": mood}, trial, on_take)

        if use_ltx:
            resolved_key = ensure_ltx_prompt(self._base(), prompt_text, prompt_key_hint=prompt_key_hint)
            rest = not one_shot and bool(spec.get("is_base_idle"))  # a clip the avatar rests on
            payload: dict[str, Any] = {
                "id": cid,
                "gesture": cid,
                "category": category,
                "mood": mood,
                "one_shot": one_shot,
                "decoupled_return": decoupled,
                "prompt": resolved_key,
                "bookend_home": True,
                "tail_blend_frames": LANDING_FRAMES,
                # The video model's renders differ in exposure; every frame is brought onto the
                # portrait's tones, so the light does not change inside a clip or between clips.
                "match_portrait_tone": True,
                **(
                    {}
                    if one_shot
                    else {
                        "bookend_settle": False,
                        "frames": REST_FULL_PASS + REST_RETURN_FRAMES,
                        "gesture_frames": REST_FULL_PASS,
                        "pass_latents": REST_PASS_LATENTS,
                    }
                    if rest
                    else {
                        "bookend_settle": False,
                        "frames": PERFORMANCE_FRAMES,
                        "gesture_frames": PERFORMANCE_FREE_FRAMES,
                    }
                ),
                "seed": eff_seed,
                "entity": slug,  # whose clip it is: the engine may have another avatar on stage
                "enqueue": enqueue,
                "export_mp4_path": _engine_visible_avatar_path(out_mp4, mapped_root),
                # A bank the studio built takes the clip as latents; an engine from before clips
                # were compiled, or a hand-made pack, keeps it as filmed. So does a gesture that shares a
                # mood's name: in a bank its name would take the mood's.
                **(
                    {"bank_latents": True}
                    if source_home or (bank_takes_clips(self.banks_dir, slug, cid, rest=_shares_home(spec)) and not (one_shot and cid in IDLE_MOODS))
                    else {}
                ),
            }
            if decoupled:
                if rest and standard:
                    payload["bookend_frame"] = REST_BOOKEND
                    ret_key = resolved_key
                else:
                    ret_key = ensure_ltx_prompt(
                        self._base(), RETURN_HOME_PROMPT_TEXT, prompt_key_hint=RETURN_HOME_PROMPT_KEY
                    )
                if ret_key:
                    payload["return_prompt"] = ret_key
            if home_png.is_file():
                payload["image_path"] = _engine_visible_avatar_path(home_png, mapped_root)
            # If Glitter runs in a container with different filesystem view, request inline MP4 too
            if os.environ.get("SPARKLIVE_ENGINE_AVATARS_DIR"):
                payload["return_b64_mp4"] = True

            if not resolved_key or (decoupled and not payload.get("return_prompt")):
                raise RuntimeError("The engine could not prepare the motion direction. Check the LTX text encoder.")

            # Retry with fresh noise, leaving the entire return intact.
            history: list[dict[str, Any]] = []
            timing = standard.get("timing") if decoupled else None
            if timing:
                payload.update(timing, bookend_settle=False)
            retry_prompt = standard.get("retry_prompt")
            most = REST_TAKES * (2 if home else 1) if rest else standard.get("max_takes", MAX_TAKES if standard else OWN_TAKES)
            # The four base idles share a direction. In an offline batch, try
            # each clip's normal seeds first, then unused seeds from earlier
            # successes. A batch of N idles never costs more than N * REST_TAKES.
            seeds = [(eff_seed - 1 + i) % 2_147_483_646 + 1 for i in range(most)]
            pool = spare_rest_seeds if rest and standard and source_home else None
            if pool is not None:
                seeds.extend(pool)
                pool.clear()
            listening_keys = {prompt_text if home else _REST: resolved_key} if rest else {}
            for take, take_seed in enumerate(seeds):
                previous = history[-1]["missed"] if history else ""
                if on_take:
                    on_take(take + 1, len(seeds), previous)
                request = {**payload, "seed": take_seed}
                direction = prompt_text
                if rest and standard and decoupled:
                    free = REST_FREE_FRAMES[take % REST_TAKES]
                    request.update(gesture_frames=free, frames=free + REST_RETURN_FRAMES)
                if take and retry_prompt:
                    key = ensure_ltx_prompt(self._base(), retry_prompt)
                    if key:
                        request["prompt"] = key
                        direction = retry_prompt
                    if take == 2:
                        request.update(frames=PERFORMANCE_FRAMES, gesture_frames=PERFORMANCE_FREE_FRAMES)
                # A framing or return miss on an unblended performance is
                # evidence to cut earlier. Avoid paying for another long
                # excursion. Keep full length for blink-only/weak takes.
                compact = audition or take >= 2 or (
                    bool(caps.get("studio_landing")) and previous in {
                        "held its framing", "stayed quiet", "came back to the portrait",
                        "settled the expression before the final blend",
                    }
                )
                # Keep explicit user timing, tightly timed head gestures and
                # legacy engines on the fixed recipe. If a portrait repeatedly
                # moves out of frame, try a shorter free performance.
                short_bridge = False
                # Mood idles also return to the live portrait. A fixed return
                # followed by a dissolve can hide an unfinished expression.
                accent = (not one_shot and not rest and not enqueue and not timing
                          and caps.get("studio_landing"))
                # A gesture in somebody's own words has no timing: the cut is found in the take.
                own = one_shot and not standard and caps.get("studio_landing")
                if (decoupled and (own or standard and (rest or accent or cid == "laugh"))
                        and caps.get("adaptive_cut") and request.get("image_path")
                        and request.get("bank_latents")):
                    if own:
                        compact = True
                    if accent:
                        # A shorter free pass keeps an expressive beat brief.
                        # Return to listening instead of performing it again.
                        compact = True
                        if _REST not in listening_keys:
                            listening_keys[_REST] = ensure_ltx_prompt(self._base(), _REST)
                        if key := listening_keys[_REST]:
                            request["return_prompt"] = key
                        short_bridge = take > 0 and not caps.get("posed_cut")
                    if rest and not (audition or reference_only) and caps.get("studio_landing"):
                        recent = [*(rest_history or ()), *history] if source_home else self._rests.get(slug, [])
                        # A shorter first pass alone still leaves 71-87 frames
                        # for the camera to push in on the return. Switch both
                        # windows after demonstrated drift on this portrait.
                        alternative, fixed, retry_adaptive = _listening_plan(recent)
                        short_bridge = not enqueue and fixed and not caps.get("posed_cut")
                        # A long take gives the camera time to drift. One that did is enough to know that of a portrait.
                        compact = compact or retry_adaptive or any(t["missed"] == "held its framing" for t in recent)
                        # Told to look calm or to smile, a concerned face is filmed changing.
                        words = _resting(alternative, home) if home else alternative
                        if words not in listening_keys:
                            listening_keys[words] = ensure_ltx_prompt(self._base(), words)
                        if key := listening_keys[words]:
                            request.update(prompt=key, return_prompt=key)
                            direction = alternative
                    request.update(adaptive_cut=True, bookend_settle=False)
                    for key in ("frames", "gesture_frames", "pass_latents", "bookend_frame"):
                        request.pop(key, None)
                    if caps.get("posed_cut") and not one_shot:
                        pose = trial.with_suffix(".pose.png")
                        if self._paint_lean(request["image_path"], home_png, _CLIP_IDS.index(cid) + take, mood, pose):
                            request.update(pose_path=_engine_visible_avatar_path(pose, mapped_root), pose_frame=LEAN_FRAME)
                            compact = True
                    if compact:
                        request["pass_latents"] = REST_PASS_LATENTS
                if short_bridge:
                    # Two separately generated passes. Two carry latents
                    # decode to nine frames, so the pin index is 9 + n - 1.
                    free, bridge = (41, 55) if take_seed % 2 else (57, 63)
                    request.pop("adaptive_cut")
                    request.update(frames=free + bridge, gesture_frames=free, pass_latents=10,
                                   bookend_frame=bridge + 8)
                clean = bool((short_bridge or request.get("adaptive_cut")) and caps.get("studio_landing") and not enqueue)
                if clean:
                    request["tail_blend_frames"] = 0
                out_mp4.unlink(missing_ok=True)
                res = _forge(f"{self._base()}/v1/live/forge_gesture", request)
                if res.get("already_forging") or (res.get("queued") and not res.get("ready_now")):
                    raise RuntimeError(f"Still filming {slug}/{cid}. Wait for the current take to finish.")
                if source_home and (not res.get("latent_b64") or res.get("enqueued") or not res.get("decoupled_return")):
                    raise RuntimeError("This engine did not isolate the offline take.")
                if not out_mp4.is_file() and res.get("b64_mp4"):
                    out_mp4.write_bytes(base64.b64decode(res["b64_mp4"]))
                if decoupled and (res.get("decoupled_return") is False or res.get("return_frames") == 0):
                    raise RuntimeError("The engine did not film a separate return to the portrait.")
                if "bookend_frame" in request:
                    expected = {
                        "total_frames": request["frames"],
                        "gesture_frames": request["gesture_frames"],
                        "return_frames": request["frames"] - request["gesture_frames"],
                        "bookend_frame": request["bookend_frame"],
                    }
                    for key, value in expected.items():
                        # Glitter can drop quiet outer chunks of a one-shot laugh.
                        # The performance and bridge lengths remain independently reported.
                        if (key == "total_frames" and cid == "laugh" and one_shot
                                and res.get(key) in range(72, value, 24)):
                            continue
                        if key in res and res[key] != value:
                            raise RuntimeError(f"The engine changed the requested {key} from {value} to {res[key]}.")
                for key in ("prompt", "return_prompt"):
                    if request.get(key) and key in res and res[key] != request[key]:
                        raise RuntimeError(f"The engine substituted the requested {key}.")
                if reference_only:
                    # Select from the free performance, before any endpoint correction.
                    # This take is never eligible for the bank or playback.
                    return {
                        "seed": request["seed"],
                        "free_frames": res.get("gesture_frames", request.get("gesture_frames")),
                    }
                quality = clip_quality(out_mp4, landing=0) if clean else clip_quality(out_mp4)
                if quality is None:
                    raise RuntimeError("Could not decode the filmed clip for motion review.")
                if request.get("adaptive_cut"):
                    _validate_adaptive_cut(res, one_shot, quality["frames"], compact=compact, clean=clean)
                landing = {}
                missed = ""
                if clean:
                    # Measure the actual unblended endpoint. Only the exact seam
                    # test belongs after correction; the movement must already pass.
                    landing["raw_quality"] = quality
                    missed = motion_miss({**quality, "seam_db": 35}, one_shot=one_shot, rest=rest, clip_id=cid)
                if clean and (not missed or audition):
                    from .guided.assembly import finish_take

                    try:
                        landing["raw_endpoint_db"] = finish_take(out_mp4, home_png)
                    except ValueError as exc:
                        missed = str(exc)
                    else:
                        quality = clip_quality(out_mp4, landing=1)
                        if quality is None or quality["frames"] != res["total_frames"]:
                            raise RuntimeError("Could not verify the finished take.")
                        res["bookend_psnr_db"] = quality["seam_db"]
                if not missed:
                    missed = motion_miss(quality, one_shot=one_shot, rest=rest, clip_id=cid)
                if not missed and standard:
                    missed = self._strays(out_mp4, standard)
                history.append({
                    "seed": request["seed"], "prompt": request["prompt"], "direction": direction, "missed": missed,
                    "free_frames": res.get("gesture_frames"), "return_frames": res.get("return_frames"),
                    "bookend_frame": res.get("bookend_frame"), "return_prompt": request.get("return_prompt"),
                    "pass_latents": request.get("pass_latents"),
                    **({"performance_frames": res["performance_frames"],
                        "return_attempts": res["return_attempts"]} if request.get("adaptive_cut") else {}),
                    **({"short_bridge": True} if short_bridge else {}),
                    **landing, "quality": quality,
                })
                if rest and not source_home:
                    self._rests.setdefault(slug, []).append(history[-1])
                if on_review:
                    on_review(history[-1])
                if audition:
                    # Keep the first verdict, including misses, for the preview.
                    # No bank update, seed substitution or claim of acceptance.
                    return {"ok": not missed, "review": {"version": 1, "takes": history}}
                if not missed:
                    if pool is not None:
                        pool.extend(seeds[take + 1:])
                    break
            else:
                # A rejected take never replaces the published clip or enters
                # the bank. An older raw engine may hold its last take in RAM.
                reason = history[-1]["missed"]
                if reason == "came back to the portrait":
                    closest = min(entry["quality"]["residual"] for entry in history)
                    reason += f" (closest {closest:.2f})"
                raise RuntimeError(f"no take of '{spec.get('title') or cid}' {reason}")
            compiled = source_home is None and bool(res.get("latent_b64"))
            if compiled:
                if clean:
                    # The original latent packet describes the uncorrected take.
                    from tools.build_wander_bank import decode_mp4_exact_25fps, native_clip
                    frames, _ = decode_mp4_exact_25fps(out_mp4, (0, 0, 1, 1))
                    dtype, shape, data = native_clip(self._base(), frames, portrait=home_png)
                else:
                    dtype = str(res.get("latent_dtype") or "BF16")
                    shape = list(res["latent_shape"])
                    data = base64.b64decode(res["latent_b64"])
                if home:
                    spec = {**spec, "home_face": _encode_anchor(self._base(), _center_crop_rgb512(home_png.read_bytes()))}
                add_bank_clip(
                    self.banks_dir,
                    slug,
                    {**spec, "id": cid, "one_shot": one_shot, "mood": mood, "added": spec.get("added") or self.locked(slug),
                     "home_png": home_png},
                    dtype, shape, data,
                )
            meta = {
                "ok": True,
                "id": cid,
                "title": str(spec.get("title") or cid),
                "category": category,
                "mood": mood,
                "one_shot": one_shot,
                "engine": "ltx25",
                "duration_s": res.get("duration_s"),
                "frames": res.get("total_frames"),
                "bookend_psnr_db": res.get("bookend_psnr_db"),
                "quality": quality,
                "review": {"version": 1, "takes": history},
                "compiled": compiled,
                "disk_path": res.get("disk_path", ""),
                "mp4_path": str(out_mp4) if out_mp4.is_file() else str(res.get("mp4_path") or ""),
                "url": f"/v1/studio/clip/{slug}/{cid}.mp4" if out_mp4.is_file() else None,
                "bytes": out_mp4.stat().st_size if out_mp4.is_file() else int(res.get("mp4_bytes") or 0),
            }
            self._clip_meta.setdefault(slug, {})[cid] = meta
            return meta

        # Fallback: on-demand Wan2.2 motion Sparkle
        if not home_png.is_file():
            raise RuntimeError(f"home.png not found for '{slug}' and LTX-2.5 motion forge is not resident")
        loaded_by_us = False
        loaded_id = 0
        if not caps.get("video_gen"):
            pack = wan_pack_path or os.environ.get("SPARKLIVE_WAN_PACK", "")
            if not pack:
                raise RuntimeError("Neither resident LTX-2.5 nor wan_motion Sparkle is available.")
            lres = _http_json(f"{self._base()}/v1/sparkles/load", {"pack_path": pack}, timeout=180.0)
            loaded_by_us = True
            loaded_id = int(lres.get("id", 0))
        try:
            eng_img = _engine_visible_avatar_path(home_png, self.packs_root)
            eng_out = _engine_visible_avatar_path(out_mp4, self.packs_root)
            res = _http_json(
                f"{self._base()}/v1/videos/generations",
                {
                    "engine": "wan_motion",
                    "image_path": eng_img,
                    "first_frame_path": eng_img,
                    "last_frame_path": eng_img,
                    "output_path": eng_out,
                    "prompt": (
                        standard.get("wan_prompt") or prompt_text
                        or f"Natural {cid.replace('-', ' ')} animation returning to rest pose."
                    ),
                    "fps": 25,
                    "duration_secs": 5,
                    "size": 720,
                    "seed": eff_seed,
                },
                timeout=600.0,
            )
            if not out_mp4.is_file() and res.get("b64_mp4"):
                out_mp4.write_bytes(base64.b64decode(res["b64_mp4"]))
            meta = {
                "ok": out_mp4.is_file(),
                "id": cid,
                "title": str(spec.get("title") or cid),
                "category": category,
                "mood": mood,
                "one_shot": one_shot,
                "engine": "wan_motion",
                "duration_s": 5.0,
                "mp4_path": str(out_mp4) if out_mp4.is_file() else "",
                "url": f"/v1/studio/clip/{slug}/{cid}.mp4" if out_mp4.is_file() else None,
                "bytes": out_mp4.stat().st_size if out_mp4.is_file() else 0,
            }
            self._clip_meta.setdefault(slug, {})[cid] = meta
            return meta
        finally:
            if loaded_by_us and loaded_id > 0:
                try:
                    _http_json(f"{self._base()}/v1/sparkles/unload", {"id": loaded_id}, timeout=30.0)
                except Exception:
                    pass

    def _show_new_bank(self, slug: str, forged: list[dict[str, Any]]) -> None:
        """Give the engine the avatar's bank again once a round of filming has put clips in it. Once
        a round, not once a clip: taking a new bank restarts whatever the avatar is doing on stage."""
        if any(clip.get("compiled") for clip in forged):
            try:
                register_avatar_live(self._base(), slug, self.banks_dir, switch_to=False)
            except Exception:
                pass  # the bank is on disk; the engine takes it the next time the avatar goes on stage

    def _select_specs(
        self,
        slug: str,
        *,
        tier: str = "core",
        clip_ids: list[str] | None = None,
        custom_clips: list[dict[str, Any]] | None = None,
        only_missing: bool = False,
        force: bool = False,
        directions: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        inv = self.inspect_entity_motions(slug)
        ready_set = {
            item["id"] for item in (inv.get("standard") or []) + (inv.get("custom") or []) if item["status"] == "ready"
        }
        specs: list[dict[str, Any]] = []
        if clip_ids:
            for raw in clip_ids:
                std = find_standard_motion(raw)
                if std is not None:
                    specs.append(dict(std))
                else:
                    cid = canon_motion_id(raw)
                    if cid:
                        specs.append(
                            {
                                "id": cid,
                                "title": cid.replace("-", " ").title(),
                                "category": "idle" if cid.startswith("idle-") else "gesture",
                                "mood": "warm",
                                "one_shot": not cid.startswith("idle-"),
                                "decoupled": True,
                                "prompt": f"Give a natural {cid.replace('-', ' ')}.",
                            }
                        )
        elif not custom_clips:
            for std in STANDARD_MOTION_CATALOG:
                if tier == "core" and std.get("tier") != "core":
                    continue
                specs.append(dict(std))
        for cc in custom_clips or []:
            cid = canon_motion_id(str(cc.get("id") or cc.get("name") or cc.get("title") or ""))
            if not cid:
                continue
            cat = str(cc.get("category") or ("idle" if cid.startswith("idle-") else "gesture"))
            specs.append(
                {
                    "id": cid,
                    "title": str(cc.get("title") or cid.replace("-", " ").title()),
                    "category": cat,
                    "mood": str(cc.get("mood") or "warm"),
                    "one_shot": bool(cc.get("one_shot", cat != "idle")),
                    "decoupled": bool(cc.get("decoupled", True)),
                    "prompt": str(cc.get("prompt") or f"Give a natural {cid.replace('-', ' ')}."),
                    "added": True,
                }
            )
        if only_missing and not force:
            specs = [s for s in specs if canon_motion_id(s["id"]) not in ready_set]
        if directions:
            asked = {canon_motion_id(str(cid)): text for cid, text in directions.items()}
            written = {c["id"]: c["direction"] for c in inv["custom"]}  # a move of the user's own keeps its words
            specs = [directed(s, asked[s["id"]] or written.get(s["id"])) if s["id"] in asked else s for s in specs]
        return specs

    def _is_standby_sync(self, *, require_zero_viewers: bool = True) -> bool:
        if require_zero_viewers and self.is_live_active is not None:
            try:
                if self.is_live_active():
                    return False
            except Exception:
                return False
        try:
            h = _http_json(f"{self._base()}/health", timeout=4.0)
        except Exception:
            return not (require_zero_viewers and self.is_live_active is not None and self.is_live_active())
        if h.get("state") == "speaking":
            return False
        if require_zero_viewers:
            if bool(h.get("video_active")):
                return False
            if int(h.get("webrtc_peers") or 0) > 0 or int(h.get("ws_viewers") or 0) > 0:
                return False
        return True

    async def _wait_for_standby_gpu(self, *, require_zero_viewers: bool = True) -> None:
        """Pause before forging whenever live speech or (for background jobs) any live viewer is active."""
        loop = asyncio.get_running_loop()
        poll_s = max(0.02, float(self.standby_poll_s or 0.5))
        max_iters = None if require_zero_viewers else 120
        iters = 0
        while max_iters is None or iters < max_iters:
            ready = await loop.run_in_executor(
                None, lambda: self._is_standby_sync(require_zero_viewers=require_zero_viewers)
            )
            if ready:
                return
            iters += 1
            await asyncio.sleep(poll_s)

    async def ensure_standard_motions(
        self,
        slug: str,
        *,
        tier: str | None = None,
        clip_ids: list[str] | None = None,
        only_missing: bool = True,
        background: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Automatically forge any missing standard idles & gestures for `slug`.

        Background jobs (`background=True`) strictly wait for standby (zero active viewers and idle
        speech) before every single clip so live interactive calls experience zero contention.
        """
        eff_tier = (tier or self.auto_forge_tier or "core").lower()
        loop = asyncio.get_running_loop()
        specs = await loop.run_in_executor(
            None,
            lambda: self._select_specs(slug, tier=eff_tier, clip_ids=clip_ids, only_missing=only_missing, force=force),
        )
        lacks_work = not clip_ids and await loop.run_in_executor(None, self._lacks_work, slug)
        if not specs and not lacks_work:
            return {"ok": True, "entity": slug, "queued": [], "already_complete": True}

        existing = self._tasks.get(slug)
        if background and existing is not None and not existing.done():
            return {
                "ok": True,
                "entity": slug,
                "queued": [s["id"] for s in specs],
                "already_running": True,
            }

        for s in specs:
            self._clip_state.setdefault(slug, {})[s["id"]] = "queued"

        async def _worker() -> dict[str, Any]:
            forged: list[dict[str, Any]] = []
            errors: list[dict[str, str]] = []
            planned = len(specs)
            for idx, spec in enumerate(specs):
                cid = spec["id"]
                await self._wait_for_standby_gpu(require_zero_viewers=background)
                self._clip_state.setdefault(slug, {})[cid] = "generating"
                try:
                    res = await loop.run_in_executor(
                        None, lambda sp=spec: self.forge_single_motion_sync(slug, sp)
                    )
                    self._clip_state.setdefault(slug, {})[cid] = "ready"
                    forged.append(res)
                except Exception as exc:
                    print(f"[studio] {slug}/{cid}: {exc}", flush=True)
                    again = _another_turn(specs, idx, planned)
                    self._clip_state.setdefault(slug, {})[cid] = "queued" if again else "missing"
                    if not again:
                        errors.append({"id": cid, "error": str(exc)})
            await loop.run_in_executor(None, self._show_new_bank, slug, forged)
            if lacks_work:
                await self._wait_for_standby_gpu(require_zero_viewers=background)
                await loop.run_in_executor(None, self.give_work, slug)
            return {"ok": len(errors) == 0, "entity": slug, "forged": forged, "errors": errors}

        if background:
            task = asyncio.create_task(_worker(), name=f"sparklive-auto-forge-{slug}")
            self._tasks[slug] = task
            return {
                "ok": True,
                "entity": slug,
                "background": True,
                "queued": [s["id"] for s in specs],
            }
        return await _worker()

    async def stream_generate_motions(
        self,
        slug: str,
        *,
        tier: str = "core",
        clip_ids: list[str] | None = None,
        custom_clips: list[dict[str, Any]] | None = None,
        only_missing: bool = False,
        force: bool = False,
        directions: dict[str, Any] | None = None,
        seed: int = 0,
        engine: str = "auto",
        wan_pack_path: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """Async generator yielding live SSE progress events for Avatar Studio UX."""
        loop = asyncio.get_running_loop()
        specs = await loop.run_in_executor(
            None,
            lambda: self._select_specs(
                slug,
                tier=tier,
                clip_ids=clip_ids,
                custom_clips=custom_clips,
                only_missing=only_missing,
                force=force,
                directions=directions,
            ),
        )
        yield {"type": "start", "entity": slug, "total": len(specs), "clips": [s["id"] for s in specs]}
        done_urls: dict[str, str] = {}
        errors: list[dict[str, str]] = []
        forged: list[dict[str, Any]] = []
        states = self._clip_state.setdefault(slug, {})
        filming: asyncio.Future[dict[str, Any]] | None = None
        shown = False
        planned = len(specs)
        try:
            for idx, spec in enumerate(specs):
                cid = spec["id"]
                yield {
                    "type": "clip_start",
                    "id": cid,
                    "title": spec["title"],
                    "category": spec["category"],
                    "mood": spec["mood"],
                    "index": idx,
                    "total": len(specs),
                }
                t0 = time.monotonic()
                takes: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

                def film(sp: dict[str, Any] = spec, cid: str = cid, takes: asyncio.Queue = takes) -> dict[str, Any]:
                    def on_take(take: int, of: int, missed: str) -> None:
                        ev = {"type": "clip_take", "id": cid, "take": take, "of": of, "missed": missed}
                        loop.call_soon_threadsafe(takes.put_nowait, ev)

                    # What the filming leaves is settled here, in its own thread: it goes on to its end
                    # whether or not anyone still listens to this stream.
                    try:
                        res = self.forge_single_motion_sync(
                            slug, sp, seed=seed, engine=engine, wan_pack_path=wan_pack_path, on_take=on_take
                        )
                    except Exception:
                        states[cid] = "missing"
                        raise
                    else:
                        forged.append(res)
                        states[cid] = "ready"
                        return res
                    finally:
                        loop.call_soon_threadsafe(takes.put_nowait, None)

                states[cid] = "generating"  # only once it is: a stream dropped before this leaves nothing to settle
                filming = loop.run_in_executor(None, film)
                while (ev := await takes.get()) is not None:
                    yield ev
                try:
                    res = await filming
                    if res.get("url"):
                        done_urls[cid] = str(res["url"])
                    yield {
                        "type": "clip_done",
                        "id": cid,
                        "title": spec["title"],
                        "category": spec["category"],
                        "mood": spec["mood"],
                        "index": idx,
                        "total": len(specs),
                        "ok": bool(res.get("ok")),
                        "engine": res.get("engine"),
                        "url": res.get("url"),
                        "bytes": res.get("bytes", 0),
                        "duration_s": res.get("duration_s"),
                        "bookend_psnr_db": res.get("bookend_psnr_db"),
                        "review": res.get("review"),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
                except Exception as exc:
                    if _another_turn(specs, idx, planned):
                        yield {"type": "clip_again", "id": cid, "error": str(exc)}
                        continue
                    errors.append({"id": cid, "error": str(exc)})
                    yield {
                        "type": "clip_done",
                        "id": cid,
                        "title": spec["title"],
                        "category": spec["category"],
                        "mood": spec["mood"],
                        "index": idx,
                        "total": len(specs),
                        "ok": False,
                        "error": str(exc),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
            await loop.run_in_executor(None, self._show_new_bank, slug, forged)
            shown = True
        finally:
            if not shown:  # the page stopped listening: what was filmed is still given to the engine,
                # once the clip being filmed is in the bank too

                def show(done: asyncio.Future[dict[str, Any]] | None = None) -> None:
                    if done is not None and not done.cancelled():
                        done.exception()  # read here, as nobody is left to be told
                    loop.run_in_executor(None, self._show_new_bank, slug, list(forged))

                if filming is not None and not filming.done():
                    filming.add_done_callback(show)
                else:
                    show()
        yield {"type": "done", "ok": not errors, "entity": slug, "clips": done_urls, "errors": errors}

    def close(self) -> None:
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        self._tasks.clear()


def render_avatar_video_sync(
    glitter_url: str,
    body: dict[str, Any],
    *,
    packs_root: Path | None = None,
) -> dict[str, Any]:
    """High-level Integrated Avatar Video renderer (FlashHead speech + LTX-2.5 gestures + optional scene)."""
    base = glitter_url.rstrip("/")
    payload = dict(body)
    scene_img_b64 = str(payload.pop("scene_image_b64", "") or "").strip()
    temp_files: list[Path] = []
    try:
        if scene_img_b64 and not payload.get("scene_image_path"):
            raw = _decode_data_uri_or_b64(scene_img_b64)
            if raw:
                shared_dir = scene_cache_dir()
                if shared_dir is not None and shared_dir.is_dir():
                    tf_dir = shared_dir
                else:
                    tf_dir = Path(tempfile.gettempdir())
                tf = tf_dir / f".tmp_av_scene_{os.getpid()}_{random.randint(1, 999999)}.png"
                tf.write_bytes(raw)
                temp_files.append(tf)
                payload["scene_image_path"] = str(tf)

        # Resolve named scene (`home`, etc.) to cached studio scene image if present
        scene_name = str(payload.get("scene") or "").strip()
        ent = str(payload.get("entity") or "").strip()
        if scene_name and scene_name != "studio" and not payload.get("scene_image_path") and not payload.get("scene_prompt"):
            if packs_root and ent:
                for ext in (".png", ".jpg", ".jpeg"):
                    cand = packs_root / f"{ent}-avatar" / "scenes" / f"{scene_name}{ext}"
                    if cand.is_file():
                        payload["scene_image_path"] = _engine_visible_avatar_path(cand, packs_root)
                        break
            if not payload.get("scene_image_path"):
                if scene_name.lower() == "home":
                    payload["scene_prompt"] = (
                        "The same person relaxed in their cozy personal home space with warm ambient lighting, "
                        "natural candid framing looking toward the camera."
                    )
                else:
                    payload["scene_prompt"] = scene_name

        # Wait politely if a live voice-call utterance (e.g. speakBeforeTools filler) is finishing.
        for attempt in range(45):
            try:
                return _http_json(f"{base}/v1/live/render_avatar_video", payload, timeout=600.0)
            except RuntimeError as exc:
                if "HTTP 503" in str(exc) and "Live speech" in str(exc) and attempt < 44:
                    time.sleep(0.35)
                    continue
                raise
    finally:
        for tf in temp_files:
            try:
                tf.unlink(missing_ok=True)
            except Exception:
                pass


def compose_open_video_sync(
    glitter_url: str,
    body: dict[str, Any],
    *,
    packs_root: Path | None = None,
) -> dict[str, Any]:
    """High-level Open-Ended Prompted Video composer (full-body, vlog, surreal, home, FLF2V, A2V).

    Pipeline:
      1. Resolve aspect_ratio -> (width, height) cleanly if explicit dimensions not supplied.
      2. If `references` are provided without `first_frame`: compose a reference-consistent keyframe
         via Glitter `qwen_image` (`/v1/images/edits` multi-ref) first so identity/outfit/home stick!
      3. If `script` is provided without `audio`/`wav_path`: synthesize entity voice via Glitter Drama 3.
      4. Route video synthesis cleanly:
           - If `SPARKLIVE_LLOOM_VIDEO_URL` is configured and prompt is free-text -> LLooM native LTX-2.5
             (full Gemma-4-12B live text encoding + arbitrary aspect ratio + audio-to-video / FLF2V!).
           - Otherwise -> Glitter resident LTX-2.5 (`/v1/videos/generations`), hot-encoding the prompt
             first when a local prompt encoder is configured!
    """
    base = glitter_url.rstrip("/")
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")

    aspect = str(body.get("aspect_ratio") or body.get("aspectRatio") or "").strip()
    w = int(body.get("width") or 0)
    h = int(body.get("height") or 0)
    if (w <= 0 or h <= 0) and aspect in ASPECT_RATIO_SIZES:
        w, h = ASPECT_RATIO_SIZES[aspect]
    if w <= 0 or h <= 0:
        w, h = 512, 512

    duration = float(body.get("duration") or body.get("duration_secs") or 4.0)
    seed = int(body.get("seed") or random.SystemRandom().randint(1, 2_147_483_646))
    entity = str(body.get("entity") or "").strip()
    script = str(body.get("script") or "").strip()
    references = [str(r) for r in (body.get("references") or []) if str(r or "").strip()]
    first_frame = str(body.get("first_frame") or body.get("firstFrame") or body.get("image") or "").strip()
    last_frame = str(body.get("last_frame") or body.get("lastFrame") or "").strip()
    response_format = str(body.get("response_format") or "b64_json")

    keyframe_data_uri = ""
    # Stage 1: Compose opening keyframe via Glitter Qwen-Image whenever first_frame is omitted:
    #   - With references -> /v1/images/edits (multi-reference identity/scene fusion)
    #   - Pure text-to-video (no references, local Glitter path) -> /v1/images/generations
    #     so Qwen3-VL-8B paints the exact arbitrary scene before LTX-2.5 animates it!
    lloom_url = os.environ.get("SPARKLIVE_LLOOM_VIDEO_URL", "").strip().rstrip("/")
    if not first_frame and references:
        imgs_b64 = []
        for ref in references[:4]:
            raw = _decode_data_uri_or_b64(ref)
            if raw:
                imgs_b64.append(base64.b64encode(raw).decode("ascii"))
        if imgs_b64:
            try:
                edit_body: dict[str, Any] = {
                    "prompt": prompt,
                    "width": w,
                    "height": h,
                    "seed": seed,
                    "response_format": "b64_json",
                }
                if len(imgs_b64) == 1:
                    edit_body["image_b64"] = imgs_b64[0]
                else:
                    edit_body["images_b64"] = imgs_b64
                edit_res = _http_json(
                    f"{base}/v1/images/edits",
                    edit_body,
                    timeout=240.0,
                )
                item0 = (edit_res.get("data") or [{}])[0]
                if item0.get("b64_json"):
                    keyframe_data_uri = _encode_data_uri(base64.b64decode(item0["b64_json"]), "image/png")
                    first_frame = keyframe_data_uri
            except Exception:
                # Fall back to passing the first reference directly if Qwen-Image edit isn't loaded
                first_frame = _read_image_data_uri(references[0])
    elif not first_frame and not lloom_url:
        # Pure T2V: when Glitter has a native Gemma-4 LTX-2.5 prompt encoder, skip Qwen-Image
        # static keyframe staging (saves ~8s AND lets LTX-2.5 generate dynamic full-motion T2V
        # instead of pinning frame 0 to a still painting!). Only fall back to Qwen-Image when
        # no local prompt encoder is loaded.
        has_native_ltx_enc = False
        try:
            health_res = _http_json(f"{base}/health", None, timeout=3.0)
            has_native_ltx_enc = bool((health_res.get("capabilities") or {}).get("ltx_prompt_encoder"))
        except Exception:
            has_native_ltx_enc = False
        if not has_native_ltx_enc:
            try:
                gen_res = _http_json(
                    f"{base}/v1/images/generations",
                    {
                        "prompt": prompt,
                        "width": w,
                        "height": h,
                        "seed": seed,
                        "response_format": "b64_json",
                    },
                    timeout=240.0,
                )
                item0 = (gen_res.get("data") or [{}])[0]
                if item0.get("b64_json"):
                    keyframe_data_uri = _encode_data_uri(base64.b64decode(item0["b64_json"]), "image/png")
                    first_frame = keyframe_data_uri
            except Exception:
                pass

    # Optional LLooM native LTX-2.5 path for full free-text open-ended video (with live Gemma-4-12B)
    lloom_model = os.environ.get("SPARKLIVE_LLOOM_VIDEO_MODEL", "Lightricks/LTX-2.5-Distilled").strip()
    lloom_key = os.environ.get("SPARKLIVE_LLOOM_API_KEY") or os.environ.get("LLOOM_API_KEY") or ""
    if lloom_url:
        audio_uri = ""
        if script:
            tts_req = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({"input": script, "voice": entity or "default"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(tts_req, timeout=120.0) as resp:
                wav_raw = resp.read()
            if wav_raw:
                audio_uri = _encode_data_uri(wav_raw, "audio/wav")

        lv_body: dict[str, Any] = {
            "model": lloom_model,
            "prompt": prompt,
            "width": w,
            "height": h,
            "duration": duration,
            "seed": seed,
            "response_format": "b64_json",
        }
        if first_frame:
            lv_body["image"] = _read_image_data_uri(first_frame)
        if last_frame:
            lv_body["last_frame"] = _read_image_data_uri(last_frame)
        if audio_uri:
            lv_body["audio"] = audio_uri
            lv_body["workflow"] = "audio-to-video"
        hdrs = {"Authorization": f"Bearer {lloom_key}"} if lloom_key else {}
        lres = _http_json(f"{lloom_url}/v1/videos/generations", lv_body, timeout=900.0, headers=hdrs)
        lres.setdefault("ok", True)
        lres.setdefault("engine", "lloom-ltx25")
        if keyframe_data_uri:
            lres["staged_keyframe"] = True
        return lres

    # Local Glitter LTX-2.5 path (hot-inject free-text prompt if encoder configured)
    ltx_key = ensure_ltx_prompt(base, prompt, prompt_key_hint=str(body.get("ltx_prompt") or ""))
    gv_body: dict[str, Any] = {
        "prompt": prompt,
        "duration": duration,
        "width": w,
        "height": h,
        "seed": seed,
        "response_format": response_format,
    }
    if ltx_key:
        gv_body["ltx_prompt"] = ltx_key
    if entity:
        gv_body["entity"] = entity
    if script:
        gv_body["script"] = script
    if first_frame:
        gv_body["image"] = _read_image_data_uri(first_frame)
    elif references:
        gv_body["references"] = [_read_image_data_uri(r) for r in references[:4]]
    if last_frame:
        gv_body["last_frame"] = _read_image_data_uri(last_frame)
    if body.get("output_path"):
        gv_body["output_path"] = str(body["output_path"])

    res = _http_json(f"{base}/v1/videos/generations", gv_body, timeout=600.0)
    if keyframe_data_uri:
        res["staged_keyframe"] = True
    return res
