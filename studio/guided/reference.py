# SPDX-License-Identifier: Apache-2.0
"""Build a new Studio source with one common, video-derived home portrait."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

from ..source_pack import face_crop, home_image, read_manifest, resolve_pack_dir, source_clips
from .models import digest


def select_frame(video, portrait, *, free_frames=None):
    """Rank interior frames of a centered, single-shot portrait at native cadence."""
    import av
    import cv2 as cv

    def small(rgb):
        return cv.resize(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), (128, 128),
                         interpolation=cv.INTER_AREA).astype(np.float32)

    target = small(portrait)
    face = np.s_[25:89, 34:94]
    eyes = np.s_[39:61, 40:88]
    contrast = max(12.0, float(target[face].std()))
    baseline = max(1.0, float(cv.Laplacian(target[face], cv.CV_32F).std()))
    best = None
    # Require context on both sides, excluding the introductory frame and
    # the return fade. Keep bounded memory even for a long calibration clip.
    samples = deque(maxlen=15)
    with av.open(str(video)) as src:
        for i, frame in enumerate(src.decode(video=0)):
            if free_frames is not None and i >= free_frames:
                break
            if frame.width != frame.height:
                raise ValueError("Use a square, portrait-aligned reference video")
            rgb = frame.reformat(width=512, height=512, format="rgb24").to_ndarray()
            gray = small(rgb)
            samples.append((i, rgb, gray, frame.time))
            if len(samples) < 15:
                continue
            index, pixels, image, seconds = samples[2]
            if index < 8:
                continue
            diff = np.abs(image - target)
            # Prefer the original expression and preserve the eye line.
            # Edge energy is a sharpness proxy, not an eye-state classifier.
            error = (0.55 * diff[face].mean() + 0.25 * diff[eyes].mean() + 0.2 * diff.mean()) / contrast
            motion = np.abs(samples[0][2][face] - samples[4][2][face]).mean() / contrast
            detail = cv.Laplacian(image[face], cv.CV_32F).std()
            if error > 0.55 or detail < 0.45 * baseline:
                continue
            cost = float(error + 0.45 * motion + 0.12 * abs(1 - detail / baseline))
            if best is None or cost < best[0]:
                best = cost, pixels.copy(), {"frame": index, "seconds": seconds,
                                              "error": float(error), "motion": float(motion),
                                              "relative_detail": float(detail / baseline)}
    if best is None:
        raise ValueError("No sharp interior frame near the source portrait. Check framing and clip length.")
    return best[1], best[2]


TAKES = 3  # to find a home frame in: one that strays from the portrait all along has none


def film_reference(manager, folder, image, crop, seed):
    """Film one calibration take from the source crop. Never feed a return back into LTX."""
    import cv2 as cv

    folder.mkdir()
    portrait = cv.resize(crop, (512, 512), interpolation=cv.INTER_AREA)
    pixels = crop if crop.shape[0] == crop.shape[1] else portrait
    raw = folder / "portrait.png"
    if not cv.imwrite(str(raw), pixels):
        raise ValueError("Cannot write calibration portrait")
    blink = None  # better than no avatar, if every take is one: narrow eyes may look closed all along
    for take in range(TAKES):
        video = folder / str(take) / "idle-warm.mp4"
        video.parent.mkdir()
        info = manager.film_source_motion(raw, video, seed + take, reference_only=True)
        free = info["free_frames"]
        if type(free) is not int or free < 21:
            raise ValueError("Cannot isolate a listening performance for the reference")
        try:
            rgb, stats = select_frame(video, cv.cvtColor(portrait, cv.COLOR_BGR2RGB), free_frames=free)
        except ValueError:
            if take == TAKES - 1 and blink is None:
                raise
            continue
        found = rgb, stats, info, video
        if not manager.blinks(raw.read_bytes(), rgb):
            break
        blink = blink or found
    else:
        found = blink
    rgb, stats, info, video = found
    receipt = {
        "version": 1, "method": "video", "portrait_sha256": digest(image),
        "video_sha256": digest(video), **info, **stats,
    }
    return rgb, receipt


def save_reference(dest, manifest, rgb, receipt):
    path = dest / "studio-reference.png"
    if path.exists():
        raise ValueError("Source already contains a Studio reference")
    Image.fromarray(rgb).save(path)
    receipt["reference_sha256"] = digest(path)
    manifest["studio_reference"] = receipt
    manifest["home"] = path.name
    manifest["framing"] = {**(manifest.get("framing") or {}), "faceCrop": [0, 0, 1, 1]}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))


def build_reference(args):
    import cv2 as cv

    output = args.output.resolve()
    if output.exists() or output.is_relative_to(args.pack.resolve()):
        raise ValueError("Choose an unused output folder outside the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        unpack = work / "input"
        unpack.mkdir()
        root = resolve_pack_dir(args.pack.resolve(), unpack)
        if any(p.is_symlink() for p in root.rglob("*")):
            raise ValueError("Source packs must not contain links")
        manifest = read_manifest(root)
        if list(source_clips(manifest)) or manifest.get("studio_reference") or (root / "bank").exists():
            raise ValueError("Start from the original portrait pack, before filming any clips")
        image = home_image(root, manifest, "")
        if not image or (bgr := cv.imread(str(image))) is None:
            raise ValueError("Expected an original portrait")
        h, w = bgr.shape[:2]
        x, y, r, b = face_crop(manifest, "")
        cropped = bgr[int(y*h):int(b*h), int(x*w):int(r*w)]
        portrait = cv.cvtColor(cv.resize(cropped, (512, 512), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
        receipt = {"version": 1, "portrait_sha256": digest(image)}
        if args.video:
            rgb, stats = select_frame(args.video, portrait)
            receipt.update(method="video", video_sha256=digest(args.video), **stats)
        else:
            portrait.tofile(work / "portrait.rgb")
            subprocess.run([args.renderer, str(args.ltx_pack), str(work), "reference"], check=True)
            rgb = np.fromfile(work / "reference.rgb", np.uint8).reshape(512, 512, 3)
            receipt.update(method="vae")
        dest = work / "source"
        shutil.copytree(root, dest)
        save_reference(dest, manifest, rgb, receipt)
        dest.rename(output)
        print(json.dumps(receipt))


def audition_preview(args, job):
    """Keep one take at 25 fps. Rejected samples are never packaged."""
    from itertools import chain
    from .assembly import decoded, generated_entry, process, write_movie
    from .movement import frame_count

    work = args.work
    if (work / "audition.mp4").exists():
        raise ValueError("Audition already rendered")
    subprocess.run([args.renderer, str(args.ltx_pack), str(work), str(job["seed"]), "gesture", "nod"], check=True)
    home = np.fromfile(work / "home.raw", np.uint8).reshape(512, 512, 3)
    nod = np.memmap(work / "nod.rgb", "u1", mode="r").reshape(frame_count("nod"), 512, 512, 3)
    take = job["filmed"]["idle-warm"]["takes"][0]
    report = {"seed": job["seed"], "idle": take, "nod": {}, "fps": 25}
    try:
        report["nod"], _ = process(generated_entry("nod"), nod, home, work / "nod.mp4", True)
    except ValueError as exc:
        report["nod"] = {"missed": str(exc), "raw": True}
        write_movie(work / "nod.mp4", nod)
    write_movie(work / "audition.mp4", chain(decoded(work / "idle-warm.mp4"), decoded(work / "nod.mp4")))
    (work / "audition.json").write_text(json.dumps(report, indent=2))
    print("Audition:", work / "audition.mp4", "idle:", take["missed"] or "passed",
          "nod:", report["nod"].get("missed", "passed"))
