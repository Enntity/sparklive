# SPDX-License-Identifier: Apache-2.0
"""Run from the SparkLive root with python -m studio.guided."""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..source_pack import face_crop, home_image, read_manifest, resolve_pack_dir
from . import DEFAULTS, GESTURES, IDLES
from .models import digest, encode, project_weights, verify

IDLE_PROMPT = "Locked camera, candid video portrait. The person listens quietly to a friend just behind the lens. Their smile softens into an attentive expression. A fleeting glance, a natural blink, then a little warmth returns to their eyes. Silent, lips together, the same framing throughout."
PROMPT = "Static camera. A silent portrait. The person breathes slowly, looking steadily at the viewer with a calm expression. Only subtle natural movement."


def prepare(args):
    import cv2 as cv

    from ..motions import ensure_ltx_prompt

    work = args.work.resolve()
    pack = args.pack.resolve()
    if work.is_relative_to(pack) or len(set(args.clips)) != len(args.clips):
        raise ValueError("Use a separate work directory and unique clip IDs")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must fit uint32")
    verify(args.models)

    def resolve(text):
        name = ensure_ltx_prompt(args.glitter_url, text)
        if not name or not re.fullmatch(r"[\w-]+", name):
            raise ValueError("Cannot encode prompt. Check the local LTX encoder or supply --prompt")
        return args.prompt_cache / (name + ".glit")

    prompts = {}
    if set(args.clips).intersection(GESTURES):
        prompts["prompt.glit"] = resolve(PROMPT) if args.prompt_cache else args.prompt
    if set(args.clips).intersection(IDLES):
        prompts["idle.glit"] = args.idle_prompt or (
            resolve(IDLE_PROMPT) if args.prompt_cache else args.prompt
        )
    for prompt in prompts.values():
        if not prompt.is_file():
            raise ValueError(f"Missing cached prompt {prompt}")
    work.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = resolve_pack_dir(pack, Path(tmp))
        if any(p.is_symlink() for p in root.rglob("*")):
            raise ValueError("Source packs must not contain links")
        shutil.copytree(root, work / "input")
    root = work / "input"
    manifest = read_manifest(root)
    image = home_image(root, manifest, "")
    if not image or (bgr := cv.imread(str(image))) is None:
        raise ValueError("Provide a readable home portrait")
    height, width = bgr.shape[:2]
    x, y, r, b = face_crop(manifest, "")
    home = cv.resize(
        bgr[int(y * height) : int(b * height), int(x * width) : int(r * width)],
        (512, 512),
        interpolation=cv.INTER_AREA,
    )
    home = cv.cvtColor(home, cv.COLOR_BGR2RGB)
    home.tofile(work / "home.raw")
    for name, path in prompts.items():
        shutil.copyfile(path, work / name)
    project_weights(args.models, work)
    variant = int(digest(work / "home.raw")[:8], 16) ^ args.seed
    encode(args.models, work, home, args.clips, variant)
    record = {
        "version": 2,
        "clips": args.clips,
        "seed": args.seed,
        "variant": variant,
        "prompts": {name: digest(work / name) for name in prompts},
        "home_sha256": digest(work / "home.raw"),
        "manifest_sha256": digest(root / "manifest.json"),
    }
    (work / "prepared.json").write_text(json.dumps(record, indent=2))


def validate_take(work, name):
    import numpy as np

    from .assembly import generated_entry, process
    from .movement import frame_count

    home = np.fromfile(work / "home.raw", np.uint8).reshape(512, 512, 3)
    frames = np.memmap(work / (name + ".rgb"), dtype="u1", mode="r").reshape(frame_count(name), 512, 512, 3)
    with tempfile.TemporaryDirectory() as folder:
        process(generated_entry(name), frames, home, Path(folder) / "review.mp4", True)


def render(args, job):
    """A failed take never displaces an accepted one or forces a full rerender."""
    work = args.work
    receipt = work / "rendered.json"
    log = work / "takes.json"
    history = {c: [] for c in job["clips"]}
    pending = job["clips"].copy()
    cached = {}
    if args.resume and receipt.exists():
        cached = json.loads(receipt.read_text())
    # Keep completed take hashes across a failed batch, including the
    # winning seeds of clips accepted on earlier retries.
    offset = 0
    if args.resume and log.exists():
        previous = json.loads(log.read_text())
        for name in pending.copy():
            attempts = previous.get(name, [])
            if attempts and attempts[-1]["sha256"] == digest(work / (name + ".rgb")):
                history[name] = attempts
                offset = max(offset, len(attempts))
                if not attempts[-1]["rejection"]:
                    validate_take(work, name)
                    pending.remove(name)
    receipt.unlink(missing_ok=True)
    for attempt in range(offset, offset + args.attempts):
        seed = (job["seed"] + attempt * 7919) % (2**32)
        needed = [c for c in pending if offset or c not in cached or digest(work / (c + ".rgb")) != cached[c]]
        cached = {}
        for mode, ids in (("idle", IDLES), ("gesture", GESTURES)):
            clips = [c for c in needed if c in ids]
            if clips:
                subprocess.run([args.renderer, args.ltx_pack, work, str(seed), mode, *clips], check=True)
        for c in pending.copy():
            reason = ""
            try:
                validate_take(work, c)
            except ValueError as exc:
                reason = str(exc)
            else:
                pending.remove(c)
            history[c].append({"seed": seed, "rejection": reason, "sha256": digest(work / (c + ".rgb"))})
            print(c, seed, reason or "accepted", flush=True)
        log.write_text(json.dumps(history, indent=2))
        if not pending:
            receipt.write_text(json.dumps({c: history[c][-1]["sha256"] for c in job["clips"]}))
            return
    raise ValueError("No passing take for " + ", ".join(pending) + ". See takes.json.")


def run(args):
    if args.guided_action == "setup":
        verify(args.models, download=True)
    elif args.guided_action == "prepare":
        prepare(args)
    else:
        work = args.work
        job = json.loads((work / "prepared.json").read_text())
        if (
            job["version"] != 2
            or not job["clips"]
            or not set(job["clips"]) <= set(DEFAULTS)
            or digest(work / "home.raw") != job["home_sha256"]
            or any(
                name not in ("idle.glit", "prompt.glit") or digest(work / name) != value
                for name, value in job["prompts"].items()
            )
            or digest(work / "input/manifest.json") != job["manifest_sha256"]
        ):
            raise ValueError("Prepared job changed")
        receipt = work / "rendered.json"
        if args.guided_action == "render":
            render(args, job)
        else:
            from .assembly import finish

            if json.loads(receipt.read_text()) != {c: digest(work / (c + ".rgb")) for c in job["clips"]}:
                raise ValueError("Rendered files changed")
            finish(args, job)
