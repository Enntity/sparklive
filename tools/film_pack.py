#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Film every clip of an avatar offline, with the words in `studio/film_kit.py`, on the box where the engine runs.

    film_pack.py avatar.json out/ [--only nod,wave] [--takes 3] [--rounds 2] [--judge http://...]

avatar.json: {"portrait": "home.png"} is enough. What is missing is made, and kept in `out/avatar.json`:
  "look": "A static webcam shot of ...", "who": "She",     the engine's model describes the portrait
  "faces": {"soft": "soft.png"},                           painted; the concerned idles start and end on it
  "acts": {"my-gesture": "..."},                           more clips, or other words for the standard ones
  "seeds": {"nod": 818}, "full": ["laugh"]}                a seed known to be good; clips for the slower model

A round is three takes of a clip. Those with a fault that can be measured are out, and `studio/take_judge.py` picks the
best of the others. When none is good there is another round, and after the last one the clip is left out.
`out/takes.json` has every take, with its seed, its score and what was wrong with it. The engine needs an LTX 2.5 pack with
a `finisher_glit`, the image model, and Qwen4 to describe and to judge (or a second engine with it: `--judge`).
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import film_kit as kit  # noqa: E402
from studio.guided.assembly import finish_take  # noqa: E402
from studio.motion_review import WEAK_NOD, clip_quality, motion_miss  # noqa: E402
from studio.motions import FACE_DRIFT, FACES, _FACE, _ask, _beside, _encode_data_uri, _face_drift, _http_json  # noqa: E402
from studio.take_judge import judge  # noqa: E402

# What the measurements say of a nod's or a shake's meaning. The judge knows better: a person liked nods they turned away.
MEANING = {WEAK_NOD, "kept the nod small enough for conversation", "shook the head from side to side"}
_DESCRIBE = (
    "Describe this picture for a video model, in one plain sentence like this one: A static webcam shot of a young woman with "
    "short turquoise hair and a white high-collared jacket, in front of a pale grey wall. Start with \"A static webcam shot of\". "
    "Name who it is, the hair, the clothes and the background, nothing else: no mood, no light, no guesses. On a second line write "
    "the one word that fits the figure: She, He, They or It.")


def describe(engine: str, portrait: Path) -> tuple[str, str]:
    answer = _ask(f"{engine}/v1/chat/completions", {
        "model": "default", "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 120,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _encode_data_uri(portrait.read_bytes())}}, {"type": "text", "text": _DESCRIBE}]}],
    }, 60.0)["choices"][0]["message"]["content"]
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if len(lines) != 2 or not lines[0].startswith("A static webcam shot of") or (who := lines[1].strip(".")) not in ("She", "He", "They", "It"):
        raise SystemExit(f"Could not describe the portrait. Write \"look\" and \"who\" yourself. The model said: {answer[:300]}")
    return lines[0].rstrip(".") + ".", "The person" if who == "They" else who


def concerned(engine: str, eyes: str, portrait: Path, out: Path) -> None:
    """The portrait with a concerned face: the first painting that keeps the head in place and is seen as concerned."""
    for seed in range(1, 9):
        painted = base64.b64decode(_http_json(f"{engine}/v1/images/edits", {
            **kit.PAINT, "prompt": _FACE.format(kit.CONCERNED), "image_path": str(portrait), "seed": seed,
            "response_format": "b64_json"}, timeout=300)["data"][0]["b64_json"])
        if _face_drift(portrait.read_bytes(), painted) > FACE_DRIFT:
            continue
        seen = _ask(f"{eyes}/v1/systemone", {
            "images": [_encode_data_uri(_beside(portrait.read_bytes(), painted))], "remember": False,
            "state": "The same face twice on a video call. On the left as it usually is.",
            "questions": {"face": {"type": "choice", "instructions": "Which expression is on the face on the right?",
                                   "criteria": {mood: looks for mood, (_, looks) in FACES.items()}}}}, 20.0)["answers"]["face"]
        if seen["choice"] == "soft":
            out.write_bytes(painted)
            return
    raise SystemExit("No painting showed a concerned face. Give one in \"faces\".")


def prepare(engine: str, eyes: str, avatar: dict[str, Any], folder: Path, out: Path) -> dict[str, Any]:
    """The avatar with everything filming needs."""
    out.mkdir(parents=True, exist_ok=True)
    portrait = (folder / avatar["portrait"]).resolve()
    avatar = {**avatar, "portrait": str(portrait), "faces": {m: str((folder / f).resolve()) for m, f in avatar.get("faces", {}).items()}}
    if not avatar.get("look"):
        avatar["look"], avatar["who"] = describe(eyes, portrait)
    if "soft" not in avatar["faces"]:
        concerned(engine, eyes, portrait, soft := out / "soft.png")
        avatar["faces"]["soft"] = str(soft)
    (out / "avatar.json").write_text(json.dumps(avatar, indent=1, ensure_ascii=False) + "\n")
    return avatar


def review(raw: Path, finished: Path, home: Path, cid: str) -> str:
    """What is wrong with a take, or "". `finished` becomes the clip as a pack holds it."""
    finished.write_bytes(raw.read_bytes())
    try:
        finish_take(finished, home)
    except ValueError as err:
        return str(err)
    idle = cid.startswith("idle")
    return motion_miss(clip_quality(finished, landing=1), one_shot=not idle, rest=cid.startswith(("idle-warm", "idle-soft")), clip_id=cid) or ""


def film(engine: str, eyes: str, avatar: dict[str, Any], out: Path, only: list[str], takes: int, rounds: int = 2) -> dict[str, Any]:
    acts = {**kit.ACTS, **avatar.get("acts", {})}
    if unknown := set(only) - set(acts):
        raise SystemExit(f"No such clip: {', '.join(sorted(unknown))}")
    who = avatar.get("who", "The person")
    (out / "raw").mkdir(parents=True, exist_ok=True)
    book = out / "takes.json"
    record = json.loads(book.read_text()) if book.is_file() else {}
    for i, (cid, act) in enumerate(acts.items()):
        if only and cid not in only:
            continue
        home = Path(avatar["faces"]["soft"] if cid.startswith("idle-soft") else avatar["portrait"])
        first = avatar.get("seeds", {}).get(cid, 1000 * (i + 1))  # never the same film for two clips with the same words
        record[cid] = done = []
        (out / f"{cid}.mp4").unlink(missing_ok=True)
        for seed in range(first, first + takes * rounds):
            raw = out / "raw" / f"{cid}-{seed}.mp4"
            finished = raw.with_suffix(".done.mp4")
            raw.unlink(missing_ok=True)
            pose = ""
            if cid in kit.POSES:
                painted = _http_json(f"{engine}/v1/images/edits", kit.paint_request(cid, str(home), seed), timeout=300)
                pose = str(raw.with_suffix(".pose.png"))
                Path(pose).write_bytes(base64.b64decode(painted["data"][0]["b64_json"]))
            _http_json(f"{engine}/v1/live/forge_gesture", timeout=600, payload=kit.film_request(
                cid, act, look=avatar["look"], who=who, home=str(home), out=str(raw), seed=seed, pose=pose,
                quality=kit.FULL if cid in avatar.get("full", []) else kit.FAST))
            if not raw.is_file():  # it answers as if all were well while it films something else
                raise SystemExit("The engine is busy with another film.")
            take = {"seed": seed, "wrong": review(raw, finished, home, cid)}
            if take["wrong"] in MEANING:
                take["wrong"] = ""
            if not take["wrong"]:
                take.update(judge(eyes, finished, cid, kit.says("", who, act)))
            done.append(take)
            book.write_text(json.dumps(record, indent=1) + "\n")
            print(cid, seed, take["wrong"] or f"ok {take['score']:.2f}", flush=True)
            good = [t for t in done if not t["wrong"]]
            if good and len(done) % takes == 0:
                best = max(good, key=lambda t: t["score"])
                best["best"] = True
                book.write_text(json.dumps(record, indent=1) + "\n")
                shutil.copy(out / "raw" / f"{cid}-{best['seed']}.done.mp4", out / f"{cid}.mp4")
                break
    return record


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("avatar", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--engine", default="http://127.0.0.1:8793")
    args.add_argument("--judge", default="", help="the engine that describes and judges, when it is another one")
    args.add_argument("--only", default="", help="clips to film, with commas between")
    args.add_argument("--takes", type=int, default=3, help="takes in a round")
    args.add_argument("--rounds", type=int, default=2)
    a = args.parse_args()
    engine, out = a.engine.rstrip("/"), a.out.resolve()
    eyes = a.judge.rstrip("/") or engine
    avatar = prepare(engine, eyes, json.loads(a.avatar.read_text()), a.avatar.resolve().parent, out)
    record = film(engine, eyes, avatar, out, [c for c in a.only.split(",") if c], a.takes, a.rounds)
    missing = [cid for cid, takes in record.items() if not any(t.get("best") for t in takes)]  # those of earlier runs too
    print("Left out, no good take:", ", ".join(missing)) if missing else print("Every clip has a good take.")
    return bool(missing)


if __name__ == "__main__":
    raise SystemExit(main())
