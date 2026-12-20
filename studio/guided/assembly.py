# SPDX-License-Identifier: Apache-2.0
"""Common finishing and decoded quality gates for guided and existing Studio clips."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import av
import numpy as np
from PIL import Image

from ..motion_review import clip_quality, motion_miss
from ..motions import find_standard_motion
from ..source_pack import (
    CLIP_SECTIONS,
    clip_metadata,
    face_crop,
    pack_file,
    read_manifest,
    source_clips,
)
from .movement import FPS, frame_count


def write_movie(path, frames):
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as mux:
        stream = mux.add_stream("libx264", rate=FPS)
        stream.width = stream.height = 512
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "14", "preset": "fast", "threads": "4"}
        for pixels in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)


def decoded(path):
    with av.open(str(path)) as src:
        for frame in src.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def psnr(a, b):
    return float(10 * np.log10(255**2 / max(1e-6, float(np.mean((a.astype("f") - b) ** 2)))))


def aligned(frames, home):
    """Keep action at 1x. Ease into and out of the shared anchor on 24-frame chunk boundaries."""
    # The guide ends with a redundant home sample after the last full chunk.
    if len(frames) % 24 == 1:
        frames = frames[:-1]
    n = len(frames)
    if n < 24:
        raise ValueError("Clip shorter than one chunk")
    extra = (-n) % 24
    # Protect the central beat. Extra samples go on the two quiet edges.
    before = extra // 2
    after = extra - before
    for i in range(n + extra):
        remaining = n + extra - 1 - i
        if before and i < 2 * before:
            t = i * i / (4 * before)
        elif after and remaining < 2 * after:
            t = n - 1 - remaining * remaining / (4 * after)
        else:
            t = i - before
        lo = int(t)
        pixels = frames[lo]
        if t > lo:
            pixels = pixels * (1 - (t - lo)) + frames[lo + 1] * (t - lo)
        w = min(i / 6, remaining / 9, 1)
        if w < 1:
            w = w * w * (3 - 2 * w)
            pixels = home * (1 - w) + pixels * w
        yield np.rint(pixels).astype("u1") if pixels.dtype != np.uint8 else pixels


def review(path, meta, raw=False):
    q = clip_quality(path)
    if q is None:
        raise ValueError("Undecodable clip")
    # Before finishing, require a real return, not an exact codec-level loop.
    miss = motion_miss(
        {**q, "seam_db": 35} if raw else q,
        one_shot=meta["one_shot"],
        rest=meta["is_base_idle"],
        clip_id=meta["id"],
    )
    if miss:
        raise ValueError(f"Motion check failed: {miss}")
    return q


def can_reuse(path, frames, home):
    # Preserve approved footage byte for byte across iterative partial builds.
    if len(frames) % 24 or min(psnr(f, home) for f in (frames[0], frames[-1])) < 35:
        return False
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        return (
            stream.average_rate == FPS
            and stream.width == stream.height == 512
            and stream.codec_context.name == "h264"
            and len(movie.streams) == 1
            and stream.frames == len(frames)
        )


def process(entry, frames, home, target, guided, original=None):
    meta = clip_metadata(entry)
    reuse = original is not None and can_reuse(original, frames, home)
    if reuse:
        shutil.copyfile(original, target)
        initial = review(target, meta)
    else:
        if guided and original is not None:
            # The forge already exported the exact take as an MP4. A second
            # lossy encode here can change a borderline verdict on footage
            # that will never ship. Check the actual export again below.
            initial = review(original, meta)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "take.mp4"
                write_movie(path, frames)
                initial = review(path, meta, raw=True)
        # Do not conceal unrelated footage or a large pose change with a crossfade.
        for frame in (frames[0], frames[-1]):
            if psnr(frame, home) < 25:
                raise ValueError("Endpoint too far from the pack portrait")
        write_movie(target, aligned(frames, home))
    final = review(target, meta)
    if final["frames"] % 24:
        raise ValueError("Incomplete playback chunk")
    movie = iter(decoded(target))
    first = last = next(movie)
    edge_db = float("inf")
    for i, frame in enumerate(movie, 1):
        if i <= 3 or i >= final["frames"] - 3:
            edge_db = min(edge_db, psnr(frame, last))
        last = frame
    if edge_db < 31:
        raise ValueError(f"Abrupt motion at a cut ({edge_db:.1f} dB)")
    score = min(psnr(first, home), psnr(last, home))
    if score < 35:
        raise ValueError(f"Decoded endpoint only {score:.1f} dB against portrait")
    return {
        "method": "guided" if guided else "import",
        "reused": reuse,
        "edge_db": edge_db,
        "before": initial,
        "after": final,
        "home_db": score,
    }, (first, last)


def check_joins(edges):
    scores = {a: {b: psnr(last, first) for b, (first, _) in edges.items()} for a, (_, last) in edges.items()}
    for a, row in scores.items():
        for b, value in row.items():
            if value < 35:
                raise ValueError(f"Unsafe join {a} to {b}: {value:.1f} dB")
    return scores


def generated_entry(name, filmed=None):
    spec = find_standard_motion(name)
    entry = {k: spec[k] for k in ("id", "title", "category", "mood", "one_shot", "is_base_idle")}
    if filmed:
        # Source-level provenance survives subsequent partial rebuilds. Only
        # playback metadata is copied into the compiled bank.
        entry["review"] = {"version": 1, "takes": filmed["takes"]}
    return entry


def assemble(args, job, out):
    from tools.build_wander_bank import decode_mp4_exact_25fps

    work = args.work
    src = work / "input"
    manifest = read_manifest(src)
    home = np.fromfile(work / "home.raw", np.uint8).reshape(512, 512, 3)
    box = face_crop(manifest, "")
    dest = out / "source"
    shutil.copytree(src, dest)
    media = dest / "finished"
    for i in range(1, 10000):
        if not media.exists():
            break
        media = dest / f"finished-{i}"
    media.mkdir()
    Image.fromarray(home).save(media / "home.png")
    original = list(source_clips(manifest))
    videos = {pack_file(src, e.get("video")) for e in original}
    for section in CLIP_SECTIONS:
        manifest.pop(section, None)
    manifest["home"] = f"{media.name}/home.png"
    manifest["framing"] = {**(manifest.get("framing") or {}), "faceCrop": [0, 0, 1, 1]}
    manifest["clips"] = []
    if not manifest.get("entityId") and not manifest.get("displayName"):
        raise ValueError("Provide entityId or displayName")
    report = {"job": job, "accepted": {}, "rejected": {}}
    if (work / "takes.json").exists():
        report["takes"] = json.loads((work / "takes.json").read_text())
    edges = {}
    paths = {}
    generated = [generated_entry(c, job["filmed"].get(c)) for c in job["clips"]]
    for entry in generated + [e for e in original if e["id"] not in job["clips"]]:
        name = entry["id"]
        guided = name in job["clips"]
        # Use our own relative filenames, never interpret a manifest ID as a path.
        target = media / (name + ".mp4" if guided else f"import-{len(paths):03d}.mp4")
        try:
            original_path = None
            if name in job["filmed"]:
                original_path = work / (name + ".mp4")
                frames, _ = decode_mp4_exact_25fps(original_path, (0.0, 0.0, 1.0, 1.0))
            elif guided:
                frames = np.fromfile(work / (name + ".rgb"), np.uint8).reshape(frame_count(name), 512, 512, 3)
            else:
                path = pack_file(src, entry["video"])
                frames, _ = decode_mp4_exact_25fps(path, box)
                if box == (0.0, 0.0, 1.0, 1.0):
                    original_path = path
            result, edge = process(entry, frames, home, target, guided, original_path)
        except ValueError as exc:
            if guided or not args.skip_rejected_imports:
                raise ValueError(f"{name}: {exc}") from exc
            report["rejected"][name] = str(exc)
            target.unlink(missing_ok=True)
            continue
        if name in job["filmed"]:
            result["method"] = "studio"
        edges[name] = edge
        paths[name] = target
        report["accepted"][name] = result
        manifest["clips"].append({**entry, "bookended": True, "video": target.relative_to(dest).as_posix()})
        print("Accepted", name, result["method"], flush=True)
    for path in videos:
        (dest / path.relative_to(src.resolve())).unlink()
    report["joins_db"] = check_joins(edges)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # Alternate idles and actions. No cuts inside a clip or extra fades in the reel.
    rests = [e["id"] for e in manifest["clips"] if clip_metadata(e)["is_base_idle"]]
    actions = [name for name in paths if name not in rests]
    order = []
    while rests or actions:
        for group in (rests, actions):
            if group:
                order.append(group.pop(0))
    report["reel"] = order
    write_movie(out / "preview.mp4", (frame for name in order for frame in decoded(paths[name])))
    (out / "review.json").write_text(json.dumps(report, indent=2))


def finish(args, job):
    output = args.output.resolve()
    if output.exists() or output.is_relative_to((args.work / "input").resolve()):
        raise ValueError("Choose an unused output directory outside the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        out = Path(tmp) / "pack"
        out.mkdir()
        assemble(args, job, out)
        with tarfile.open(out / "source.tar.gz", "w:gz") as archive:
            archive.add(out / "source", arcname="source")
        out.rename(output)
    print("Pack and preview:", output, flush=True)
    if args.source_only:
        return
    compiler = Path(__file__).resolve().parents[2] / "tools" / "compile_entity_pack.py"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        pending = Path(tmp) / "banks"
        subprocess.run(
            [
                sys.executable,
                compiler,
                "--pack",
                output / "source.tar.gz",
                "--out-dir",
                pending,
                "--glitter-url",
                args.glitter_url,
            ],
            check=True,
        )
        pending.rename(output / "banks")
