# SPDX-License-Identifier: Apache-2.0
"""Which take of a clip is the best one, to the eyes of the engine's scorer (Qwen4, `/v1/systemone`).

`motion_review` measures whether a take is sound: it moved, held its framing, came home. It cannot tell what a take means:
it passed a head shake that mouths "no", and turned away nods that a person liked. This looks at the film.

A reaction is weighed against its opposite. Asked only "does the figure agree?", a doubtful look won: with words that
quiet ("silently agrees", "silently disagrees") the seed decides, and one seed gives nearly the same film for both.

One look at ten moments wobbles by 0.2 and more with which ten they are, so there are four looks and the mean counts.
It is good at throwing out the wrong ones: a mouthed "no", a take without the reaction. Between two good ones it is a
coin toss: of the first three takes of three clips it chose the person's own pick twice, and a near tie the third time.
`natural` only ranks. Of gestures it says little: good ones got anything from 0.1 to 0.9.
"""
from __future__ import annotations

import io
from pathlib import Path
from statistics import mean
from typing import Any

from .motions import _ask, _encode_data_uri, _shows_gesture

LOOKS = 4
MOMENTS = 10
SHOWN = 0.2  # good air drums get no more
_REACTIONS = {
    "agrees": "agrees with it: warm, pleased or nodding",
    "doubts": "doubts it or disagrees: the smile fades, a serious or sceptical look",
    "neutral": "no reaction to be seen",
}
_RESTING = {
    "listens": "listens quietly, at ease, hands out of the picture",
    "sad": "is concerned or sad for somebody",
    "curious": "is curious: interested, eyebrows raised",
    "thinks": "thinks something over",
    "smiles": "smiles broadly",
    "busy": "does something else: hands in the picture, or turned away",
}
REACTS = {"nod": "agrees", "head-shake": "doubts", "mild-disagreement": "doubts", "doubtful-look": "doubts"}
_RESTS = {"idle-soft": "sad", "idle-soft-b": "sad", "idle-curious": "curious", "idle-think": "thinks", "idle-smile": "smiles"}
_OPEN_MOUTHED = {"laugh", "idle-smile"}
_TALKS = {"type": "noul", "instructions": "Does the mouth open in any picture, as in speech?",
          "criteria": {"false": "the lips stay together", "true": "the mouth opens"}}
_CALM = {"type": "noul", "instructions": "Would this pass as a natural, subtle reaction of a real person listening?",
         "criteria": {"false": "overacted, strange or broken", "true": "natural and subtle"}}
_WELL_MADE = {"type": "noul", "instructions": "Would this pass as a real person making this gesture on a call?",
              "criteria": {"false": "strange or broken, such as wrong fingers", "true": "natural"}}


def _looks(film: Path) -> list[list[str]]:
    """Ten moments from start to end, four times, each time a little later."""
    import av

    with av.open(str(film)) as container:
        frames = [frame.to_image() for frame in container.decode(video=0)]

    def picture(moment: float) -> str:
        frames[int(moment * len(frames))].resize((256, 256)).save(out := io.BytesIO(), "JPEG", quality=92)
        return _encode_data_uri(out.getvalue(), "image/jpeg")

    return [[picture((i + (look + 0.5) / LOOKS) / MOMENTS) for i in range(MOMENTS)] for look in range(LOOKS)]


def judge(engine: str, film: Path, cid: str, words: str) -> dict[str, Any]:
    """`score` ranks the takes of one clip. `wrong` says why a take is not good enough, or is empty."""
    idle = cid.startswith("idle")
    if cid in REACTS:
        wanted, asked = REACTS[cid], {"instructions": "Somebody just said something to this person. How does the person take it?",
                                      "criteria": _REACTIONS}
    elif idle:
        wanted, asked = _RESTS.get(cid, "listens"), {"instructions": "What does the person do?", "criteria": _RESTING}
    else:
        wanted, asked = "yes", _shows_gesture(cid.replace("-", " "), words)
    request = {
        "state": "Pictures of one short silent video of a person on a call, in order from start to end.", "remember": False,
        "questions": {"shows": {"type": "choice", **asked}, "talks": _TALKS,
                      "natural": _CALM if idle or cid in REACTS else _WELL_MADE},
    }
    seen = [_ask(f"{engine}/v1/systemone", {**request, "images": pictures}, 20.0)["answers"] for pictures in _looks(film)]
    votes = {answer: mean(s["shows"]["probabilities"][answer] for s in seen) for answer in seen[0]["shows"]["probabilities"]}
    talks = 0.0 if cid in _OPEN_MOUTHED else mean(s["talks"]["noul"] for s in seen)
    natural = mean(s["natural"]["noul"] for s in seen)
    first = max(votes, key=votes.__getitem__)
    wrong = ""
    if cid in REACTS and first != wanted or idle and first == "busy":
        wrong = f"came across as '{first}'"
    elif not idle and votes[wanted] < SHOWN:
        wrong = f"hardly showed the {cid}"
    elif talks > 0.5 and (idle or cid in REACTS):  # a gesture may come with an open smile
        wrong = "seemed to talk"
    return {"score": round(votes[wanted] * (1 - talks) * natural, 4), "wrong": wrong,
            "shows": round(votes[wanted], 4), "talks": round(talks, 4), "natural": round(natural, 4)}
