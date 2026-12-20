# SPDX-License-Identifier: Apache-2.0
"""Run from the SparkLive root with python -m studio.guided."""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..motion_review import WEAK_NOD, backdrop_detail
from ..source_pack import face_crop, home_image, read_manifest, resolve_pack_dir, source_clips
from . import FILMED, GESTURES, IDLES
from .models import digest, encode, project_weights, verify

PROMPT = "Static camera. A silent portrait. The person breathes slowly, looking steadily at the viewer with a calm expression. Only subtle natural movement."


def prepare(args):
    import cv2 as cv

    from ..motions import ensure_ltx_prompt

    audition = getattr(args, "audition", False)
    if audition:
        if not 1 <= args.seed <= 2_147_483_646:
            raise ValueError("Audition seed must be between 1 and 2147483646")
        args.clips = ["idle-warm", "nod"]
    work = args.work.resolve()
    pack = args.pack.resolve()
    if work.is_relative_to(pack) or len(set(args.clips)) != len(args.clips):
        raise ValueError("Use a separate work directory and unique clip IDs")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must fit uint32")
    gestures = [name for name in args.clips if name in GESTURES]
    if gestures:
        if not args.models or not (args.prompt or args.prompt_cache):
            raise ValueError("Gestures need --models and either --prompt-cache or --prompt")
        verify(args.models)

    def resolve(text):
        name = ensure_ltx_prompt(args.glitter_url, text)
        if not name or not re.fullmatch(r"[\w-]+", name):
            raise ValueError("Cannot encode prompt. Check the local LTX encoder or supply --prompt")
        return args.prompt_cache / (name + ".glit")

    prompts = {}
    if gestures:
        prompts["prompt.glit"] = resolve(PROMPT) if args.prompt_cache else args.prompt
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
    crop = bgr[int(y * height) : int(b * height), int(x * width) : int(r * width)]
    if (
        getattr(args, "reference", "auto") == "auto"
        and set(IDLES).intersection(args.clips)
        and not manifest.get("studio_reference")
        and not any(source_clips(manifest))
        and not (root / "bank").exists()
    ):
        from ..motions import MotionForgeManager
        from .reference import film_reference, save_reference

        print("Selecting a home frame from a fresh LTX listening take", flush=True)
        manager = MotionForgeManager(args.glitter_url, work, work / "banks")
        rgb, receipt = film_reference(manager, work / "calibration", image, crop, args.seed or 1)
        save_reference(root, manifest, rgb, receipt)
        crop = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        print("Selected LTX frame", receipt["frame"], flush=True)
    home = cv.resize(
        crop,
        (512, 512),
        interpolation=cv.INTER_AREA,
    )
    if (
        backdrop_detail(
            cv.resize(cv.cvtColor(home, cv.COLOR_BGR2GRAY), (160, 160), interpolation=cv.INTER_AREA)
        )
        > 2.5
    ):
        print(
            "Both sides of this portrait look busy. Consider 'sparklive backdrop' before filming.", flush=True
        )
    home = cv.cvtColor(home, cv.COLOR_BGR2RGB)
    home.tofile(work / "home.raw")
    for name, path in prompts.items():
        shutil.copyfile(path, work / name)
    # Let Studio perform the whole idle. The depth adapter guides deliberate
    # gestures only. An idle-only rebuild needs no adapter or renderer.
    performances = [name for name in args.clips if name in FILMED]
    filmed = {}
    if performances:
        from ..motions import MotionForgeManager

        portrait = work / "portrait.png"
        # Send the same square portrait pixels as the browser. Let the
        # engine resize once. The bank still uses the 512px shared crop.
        pixels = crop if crop.shape[0] == crop.shape[1] else cv.cvtColor(home, cv.COLOR_RGB2BGR)
        if not cv.imwrite(str(portrait), pixels):
            raise ValueError("Cannot write the cropped portrait")
        manager = MotionForgeManager(args.glitter_url, work, work / "banks")

        def record_review(take):
            print(take["seed"], take["missed"] or "accepted", flush=True)
            with (work / ("idle-takes.jsonl" if name != "laugh" else "laugh-takes.jsonl")).open("a") as log:
                log.write(json.dumps({"clip": name, **take}) + "\n")

        spare_rest_seeds = []
        for name in performances:
            print("Filming", name, flush=True)
            path = work / (name + ".mp4")
            result = manager.film_source_motion(
                portrait, path, args.seed or 1, on_review=record_review, spare_rest_seeds=spare_rest_seeds,
                audition=audition,
            )
            filmed[name] = {"sha256": digest(path), "takes": result["review"]["takes"]}
            print("Audition" if audition else "Accepted", name, filmed[name]["takes"][-1]["seed"], flush=True)
    if gestures:
        project_weights(args.models, work)
        encode(args.models, work, home, gestures)
    record = {
        "version": 3,
        "audition": audition,
        "clear_nod": digest(work / "nod-clear.latent") if "nod" in gestures else None,
        "filmed": filmed,
        "clips": args.clips,
        "seed": args.seed,
        "prompts": {name: digest(work / name) for name in prompts},
        "home_sha256": digest(work / "home.raw"),
        "manifest_sha256": digest(root / "manifest.json"),
    }
    (work / "prepared.json").write_text(json.dumps(record, indent=2))
    if not gestures:
        (work / "rendered.json").write_text("{}")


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
    history = {c: [] for c in job["clips"] if c in GESTURES}
    pending = list(history)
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
        guides = {c: c for c in pending}
        if "nod" in needed and job.get("clear_nod") and history["nod"]:
            previous = history["nod"][-1]
            if WEAK_NOD in previous["rejection"]:
                if digest(work / "nod-clear.latent") != job["clear_nod"]:
                    raise ValueError("Prepared guide changed")
                guides["nod"] = "nod-clear"
        if needed:
            subprocess.run(
                [args.renderer, args.ltx_pack, work, str(seed), "gesture", *(guides[c] for c in needed)],
                check=True,
            )
            for c in needed:
                if guides[c] != c:
                    (work / (guides[c] + ".rgb")).replace(work / (c + ".rgb"))
        for c in pending.copy():
            reason = ""
            try:
                validate_take(work, c)
            except ValueError as exc:
                reason = str(exc)
            else:
                pending.remove(c)
            history[c].append(
                {"guide": guides[c], "seed": seed, "rejection": reason, "sha256": digest(work / (c + ".rgb"))}
            )
            print(c, seed, reason or "accepted", flush=True)
        log.write_text(json.dumps(history, indent=2))
        if not pending:
            receipt.write_text(json.dumps({c: history[c][-1]["sha256"] for c in history}))
            return
    raise ValueError("No passing take for " + ", ".join(pending) + ". See takes.json.")


def run(args):
    if args.guided_action == "reference":
        from .reference import build_reference

        build_reference(args)
    elif args.guided_action == "bundle":
        from .bundle import export

        export(args.packs, args.output, args.minds)
    elif args.guided_action == "repair":
        from .assembly import finish

        if args.output.resolve().is_relative_to(args.pack.resolve()):
            raise ValueError("Repair to a new directory outside the source")
        with tempfile.TemporaryDirectory() as tmp:
            args.work = Path(tmp) / "repair"
            prepare(args)
            finish(args, json.loads((args.work / "prepared.json").read_text()))
    elif args.guided_action == "setup":
        verify(args.models, download=True)
    elif args.guided_action == "prepare":
        prepare(args)
    else:
        work = args.work
        job = json.loads((work / "prepared.json").read_text())
        if (
            job["version"] != 3
            or not job["clips"]
            or not set(job["clips"]) <= set((*FILMED, *GESTURES))
            or set(job["filmed"]) != set(job["clips"]).intersection(FILMED)
            or any(digest(work / (c + ".mp4")) != item["sha256"] for c, item in job["filmed"].items())
            or digest(work / "home.raw") != job["home_sha256"]
            or any(
                name != "prompt.glit" or digest(work / name) != value
                for name, value in job["prompts"].items()
            )
            or digest(work / "input/manifest.json") != job["manifest_sha256"]
        ):
            raise ValueError("Prepared job changed")
        receipt = work / "rendered.json"
        if job.get("audition"):
            if args.guided_action != "render" or job["clips"] != ["idle-warm", "nod"]:
                raise ValueError("Auditions are preview only. Prepare a production job to build a pack.")
            if args.resume:
                raise ValueError("Auditions have one take and cannot be resumed")
            from .reference import audition_preview

            audition_preview(args, job)
        elif args.guided_action == "render":
            render(args, job)
        else:
            from .assembly import finish

            if json.loads(receipt.read_text()) != {
                c: digest(work / (c + ".rgb")) for c in job["clips"] if c in GESTURES
            }:
                raise ValueError("Rendered files changed")
            finish(args, job)
