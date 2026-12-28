#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Film every clip of an avatar offline, with the words in `studio/film_kit.py`, on the box where the engine runs.

    film_pack.py avatar.json out/ [--only nod,wave] [--takes 4]

avatar.json: {"look": "A static webcam shot of ...", "who": "She", "portrait": "home.png",
  "faces": {"soft": "soft.png"},                 the concerned idles start and end on it
  "acts": {"my-gesture": "..."},                 more clips, or other words for the standard ones
  "seeds": {"nod": 818}, "full": ["laugh"]}      a seed known to be good; clips for the slower model

A clip is filmed again on the next seed until it passes the Studio's checks. `out/takes.json` has every take, with its
seed and what was wrong with it. The engine needs an LTX 2.5 pack with a `finisher_glit`, and for a painted pose the image model.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import film_kit as kit  # noqa: E402
from studio.guided.assembly import finish_take  # noqa: E402
from studio.motion_review import clip_quality, motion_miss  # noqa: E402
from studio.motions import _http_json  # noqa: E402


def review(raw: Path, finished: Path, home: Path, cid: str) -> str:
    """What is wrong with a take, or "". `finished` becomes the clip as a pack holds it."""
    finished.write_bytes(raw.read_bytes())
    try:
        finish_take(finished, home)
    except ValueError as err:
        return str(err)
    idle = cid.startswith("idle")
    return motion_miss(clip_quality(finished, landing=1), one_shot=not idle, rest=cid.startswith(("idle-warm", "idle-soft")), clip_id=cid) or ""


def film(engine: str, avatar: dict[str, Any], folder: Path, out: Path, only: list[str], takes: int) -> dict[str, Any]:
    acts = {**kit.ACTS, **avatar.get("acts", {})}
    if unknown := set(only) - set(acts):
        raise SystemExit(f"No such clip: {', '.join(sorted(unknown))}")
    portrait = (folder / avatar["portrait"]).resolve()
    faces = {mood: (folder / name).resolve() for mood, name in avatar.get("faces", {}).items()}
    (out / "raw").mkdir(parents=True, exist_ok=True)
    book = out / "takes.json"
    record = json.loads(book.read_text()) if book.is_file() else {}
    for i, (cid, act) in enumerate(acts.items()):
        if only and cid not in only:
            continue
        home = faces.get("soft", portrait) if cid.startswith("idle-soft") else portrait
        first = avatar.get("seeds", {}).get(cid, 1000 * (i + 1))  # never the same film for two clips with the same words
        record[cid] = []
        for seed in range(first, first + max(takes, kit.TAKES.get(cid, 0))):
            raw = out / "raw" / f"{cid}-{seed}.mp4"
            pose = ""
            if cid in kit.POSES:
                painted = _http_json(f"{engine}/v1/images/edits", kit.paint_request(cid, str(portrait), seed), timeout=300)
                pose = str(raw.with_suffix(".pose.png"))
                Path(pose).write_bytes(base64.b64decode(painted["data"][0]["b64_json"]))
            _http_json(f"{engine}/v1/live/forge_gesture", timeout=600, payload=kit.film_request(
                cid, act, look=avatar["look"], who=avatar.get("who", "They"), home=str(home), out=str(raw), seed=seed, pose=pose,
                quality=kit.FULL if cid in avatar.get("full", []) else kit.FAST))
            wrong = review(raw, out / f"{cid}.mp4", home, cid)
            record[cid].append({"seed": seed, "wrong": wrong})
            book.write_text(json.dumps(record, indent=1) + "\n")
            print(cid, seed, wrong or "ok", flush=True)
            if not wrong:
                break
        else:
            (out / f"{cid}.mp4").unlink(missing_ok=True)
    return record


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("avatar", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--engine", default="http://127.0.0.1:8793")
    args.add_argument("--only", default="", help="clips to film, with commas between")
    args.add_argument("--takes", type=int, default=4, help="most takes of one clip; a few get more")
    a = args.parse_args()
    record = film(a.engine.rstrip("/"), json.loads(a.avatar.read_text()), a.avatar.resolve().parent, a.out.resolve(), [c for c in a.only.split(",") if c], a.takes)
    missing = [cid for cid, takes in record.items() if takes[-1]["wrong"]]  # those of earlier runs too
    print("No good take of:", ", ".join(missing)) if missing else print("Every clip has a good take.")
    return bool(missing)


if __name__ == "__main__":
    raise SystemExit(main())
