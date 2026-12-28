# SPDX-License-Identifier: Apache-2.0
"""What to ask the models for when a whole avatar pack is filmed offline, on one Spark.

Two plain sentences for each clip: how the picture looks, then what the figure does and how that looks. A line is here
because something went wrong without it (LTX 2.5, 8 bits, 512x512, one photoreal portrait):

  the look    Without it the figure fills the time itself: hands to its hair, a bracelet, glasses (2 of 3 idles, then 0 of 6).
  the how     "plays the air drums" alone never drums (0 of 9). With how it looks, 3 of 3.
  "from below the picture"   An object held up is there from the first pictures, a jump at the cut (3 of 5 clips, then none of 3).
  "yes in agreement"  A nod like that is small and warm, and people like it. Our own measurements wanted a deeper one.
  no "no"     "Shakes her head no" is mouthed. Without the word the head flies to one side, or hardly moves. Quiet
              disagreement needs no shake: with "silently disagrees" the smile fades and the look is doubtful. What is
              that quiet is up to the seed (2 of 16 were good), so `take_judge` picks from several takes.

Left out, because it made things worse or changed nothing: "breathing and blinking" (the mouth hangs open), "hands in the
lap" (the camera goes there), "on a video call" (a hand at the ear), "looks away", "sits still", "the camera is still".

A seed decides much of the movement: judge a wording by three or more. The same words and seed give the same film.
"""
from __future__ import annotations

from typing import Any

# The distilled model alone, at 8 bits: about 25 s for a clip and its way home. Hands are clean, which they are not at 4.
FAST = {"guided_steps": 30, "finish_steps": 8, "negative_steps": 0}
# The full model decides the movement and the distilled one sharpens it: about 60 s. Bigger acting (a laugh), but it
# pulls the camera back for a shrug or a phone.
FULL = {"guided_steps": 30, "finish_steps": 3, "negative_steps": 15}

LISTEN = "looks into the camera and listens"
HOME = "looks into the camera"  # the way home, filmed on its own from wherever the act ended
ACTS = {
    "idle-warm": LISTEN,
    "idle-warm-b": LISTEN,
    "idle-warm-c": LISTEN,
    "idle-warm-d": LISTEN,
    "idle-soft": LISTEN + " with concern",
    "idle-soft-b": LISTEN + " with concern",
    "idle-curious": LISTEN + " with curiosity, eyebrows raised",
    "idle-think": "thinks something over, lips pressed together",
    "idle-smile": HOME + " with a big warm smile",
    "nod": "nods {their} head yes in agreement",
    "mild-disagreement": "silently disagrees",
    "doubtful-look": "hears something {they} {disagree} with",
    "head-shake": "says no, head shaking from side to side",
    "laugh": HOME + " and laughs out loud, shoulders bouncing",
    "lookup-phone": "holds up a phone in one hand and reads the screen",
    "lookup-scroll": "holds up a phone and scrolls the screen with one thumb",
    "finger-guns": "does finger guns, pointing both index fingers at the camera with thumbs up",
    "big-shrug": "shrugs, lifting both shoulders and turning both palms up",
    "double-thumbs-up": "gives two thumbs up, one with each hand",
    "jazz-hands": "does jazz hands, both open palms facing the camera beside the shoulders, fingers spread and shaking",
    "high-five": "gives a high five, one open palm coming toward the camera",
    "crossed-fingers": "crosses two fingers for luck, the middle finger wrapped over the index finger, the hand held up beside the face",
    "thumbs-up": "gives a thumbs up with one hand",
    "peace": "makes a peace sign with one hand, two fingers up in a V",
    "blow-kiss": "blows a kiss, fingertips going from the lips toward the camera",
    "salute": "salutes, one flat hand up to the forehead",
    "two-hand-wave": "waves with both hands, open palms going from side to side",
    "wave-goodbye": "waves goodbye, one open palm going from side to side",
    "wave": "waves hello, one open palm going from side to side",
    "face-palm": "facepalms, one palm over the forehead and eyes",
    "playing-drums": "plays the air drums, both fists up in front of the chest, striking down in turn, left and right, in rhythm",
    "heart-with-hands": "makes a heart with both hands in front of the chest, thumbs and fingertips touching",
}
# What words alone do not get: the fingers came out as a V (3 of 3). Painted first and filmed through, they are crossed.
POSES = {
    "crossed-fingers": "one hand is held up beside the face with crossed fingers, the middle finger wrapped over the index finger, "
                       "the other fingers folded down",
}
_POSE = "Keep this exact close-up and this exact person. The head stays the same size, in the same place. Only this changes: {}."
POSE_FRAME = 48
# The painter (Qwen Image 2.1 Turbo) at its best rather than its fastest: about 20 s a picture.
PAINT = {"width": 1024, "height": 1024, "steps": 16}
# The concerned face for `motions._FACE`, on a photoreal portrait. Asked for "a creased forehead" and "moist eyes" the figure is
# distraught, with deep lines. "A tender, caring look" half smiles, and without the eyebrows it is only serious.
CONCERNED = ("is gently sad for a friend: eyebrows drawn up slightly in the middle, soft eyes, lips closed and level, "
             "not smiling")


WHO = {"She": ("she", "her"), "He": ("he", "his"), "The person": ("they", "their"), "It": ("it", "its")}


def shows(thing: str, then: str) -> str:
    """An act with an object in it: `shows("a small gray drive", "turns it between two fingers")`."""
    return f"brings {thing} up from below the picture, then {then}"


def says(look: str, who: str, act: str) -> str:
    """`look` is one sentence about the picture: camera, figure, clothes, wall. `who` is "She", "He", "It" or "The person"."""
    they, their = WHO.get(who, WHO["It"])
    act = act.replace("{their}", their).replace("{they}", they).replace("{disagree}", "disagree" if they == "they" else "disagrees")
    return f"{look} {who} {act}.".strip()


def paint_request(cid: str, portrait: str, seed: int) -> dict[str, Any]:
    return {**PAINT, "prompt": _POSE.format(POSES[cid]), "image_path": portrait, "seed": seed, "response_format": "b64_json"}


def film_request(cid: str, act: str, *, look: str, who: str, home: str, out: str, seed: int, pose: str = "",
                 quality: dict[str, int] | None = None) -> dict[str, Any]:
    """One clip for `/v1/live/forge_gesture`. It ends where it likes and is then filmed on its way back to `home`:
    pinned to the portrait at both ends an avatar hardly moves (a quarter as far as one that is free)."""
    idle = cid.startswith("idle")
    words = says(look, who, act)
    return {
        "id": cid, "gesture": cid, "category": "idle" if idle else "gesture", "mood": "warm", "one_shot": not idle,
        # An idle goes on as it was on the way home. A gesture is over.
        "prompt": words, "return_prompt": words if idle else says(look, who, HOME),
        "image_path": home, "export_mp4_path": out, "seed": seed, "pass_latents": 16,
        "decoupled_return": True, "bookend_home": True, "bookend_settle": False, "adaptive_cut": True,
        "tail_blend_frames": 0, "match_portrait_tone": True, "bank_latents": True, "force": True,
        **(quality or FAST), **({"pose_path": pose, "pose_frame": POSE_FRAME} if pose else {}),
    }
