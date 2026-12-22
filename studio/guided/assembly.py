# SPDX-License-Identifier: Apache-2.0
"""Common finishing and decoded quality gates for guided and existing Studio clips."""

from __future__ import annotations

from collections import deque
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

from ..motion_review import LANDING_FRAMES, clip_quality, motion_miss, review_landing
from ..motions import find_standard_motion
from ..transitions import _edge_cost, aligned, finish_edges, matched_reel, paced, still_steps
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


def _review_luma(frame):
    """Measure the posed seam at the same resolution as motion_review.clip_quality."""
    return av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(
        width=160, height=160, format="gray"
    ).to_ndarray()


def _return_ok(last, home):
    # The sample at t=N-1 is still moving. It has one normal RGB step
    # left to travel. The incoming clip supplies the exact sample at t=N.
    return psnr(last, home) >= 31 and psnr(_review_luma(last), _review_luma(home)) >= 35


class AbruptReturn(ValueError):
    """Only a sudden step on the way home can retry with a longer ease."""


STEP_DB = (29, 31)


def finish_take(path, portrait):
    """Finish the raw engine export once. Both preview and encoder read this file."""
    from tools.build_wander_bank import decode_mp4_exact_25fps, studio_home

    home = studio_home(portrait)
    frames, _ = decode_mp4_exact_25fps(path, (0, 0, 1, 1))
    if not len(frames) or len(frames) % 24:
        raise ValueError("Incomplete take")
    # Test the real model output before the first pixel is corrected.
    score = min(psnr(frame, home) for frame in (frames[0], frames[-1]))
    if score < 25:
        raise ValueError("Generated endpoint too far from portrait")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / "clip.mp4"
        _write_finished(result, frames, home, retry=True)
        result.replace(path)
    return score


def step_limit(frames, home):
    """How far one step at the portrait may go, in dB. Fine texture never comes back exactly: the first
    frame, filmed at rest, shows how closely this portrait can be matched."""
    return float(np.clip(psnr(frames[0], home) - 1, *STEP_DB))


def _write_finished(path, frames, home, *, retry=False, **options):
    """Validate every extra interval after encoding. Fall back to the
    original recipe on the same source if an extended ease fails review.
    """
    limit = step_limit(frames, home)
    candidate, span = finish_edges(frames, home, **options)
    write_movie(path, candidate)
    if span > 3:
        try:
            check_edges(decoded(path), home, landing_span=span, limit=limit)
            return
        except ValueError:
            write_movie(path, aligned(frames, home, **options))
    if not retry:
        return
    try:
        return check_edges(decoded(path), home, limit=limit)
    except AbruptReturn:
        write_movie(path, aligned(frames, home, landing_span=6, **options))
        try:
            return check_edges(decoded(path), home, landing_span=6, limit=limit)
        except ValueError:
            pass
    except ValueError:
        pass
    write_movie(path, paced(frames, home, opening=False))
    try:
        return check_edges(decoded(path), home, limit=limit)
    except ValueError:
        write_movie(path, paced(frames, home))
    return check_edges(decoded(path), home, limit=limit)


def check_edges(movie, home, *, landing_span=3, limit=STEP_DB[1]):
    """Review the actual decoded edges, including sub-second stops."""
    first, last = [], deque(maxlen=landing_span + 1)
    for frame in movie:
        if len(first) < 4:
            first.append(frame)
        last.append(frame)
    if len(first) < 4 or len(last) < landing_span + 1:
        raise ValueError("Incomplete clip")
    edges = (first, list(reversed(last)))
    if any(still_steps(edge) for edge in edges):
        raise ValueError("Paused at the portrait")
    score = psnr(first[0], home)
    if score < 35:
        raise ValueError(f"Decoded opening only {score:.1f} dB against portrait")
    # Measure both sides of the exact sample as served, after compression.
    # Reject a localized lurch even when the background dominates PSNR.
    if not _return_ok(last[-1], home):
        raise AbruptReturn("Return misses the portrait at the cut")
    if psnr(last[-1], home) < 35 and _edge_cost([last[-2], last[-1], home]) > 1.6:
        raise AbruptReturn("Abrupt change of velocity on return")
    edges = ([home, *first[1:]], [home, *reversed(last)])
    step_db = [min(psnr(a, b) for a, b in zip(edge, edge[1:])) for edge in edges]
    edge_db = min(step_db)
    if edge_db < limit:
        error = AbruptReturn if step_db[0] >= limit else ValueError
        raise error(f"Abrupt motion at a cut ({edge_db:.1f} dB)")
    return score, edge_db, (home, last[-1])


def review(path, meta, raw=False, *, landing=LANDING_FRAMES):
    q = clip_quality(path, landing=landing)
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
    if len(frames) % 24 or psnr(frames[0], home) < 35 or not _return_ok(frames[-1], home):
        return False
    if still_steps(frames) or still_steps(frames[::-1]):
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
    landing = review_landing(entry)
    reuse = original is not None and can_reuse(original, frames, home)
    if landing == 1 and guided and not reuse:
        raise ValueError("Finished take did not match the pack portrait")
    if reuse:
        shutil.copyfile(original, target)
        initial = review(target, meta, landing=landing)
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
                initial = review(path, meta, raw=True, landing=landing)
        # Do not conceal unrelated footage or a large pose change with a crossfade.
        for frame in (frames[0], frames[-1]):
            if psnr(frame, home) < 25:
                raise ValueError("Endpoint too far from the pack portrait")
        directed = guided and original is None
        if not directed and still_steps(frames[::-1]) and len(frames) >= 48:
            landing = 6
        _write_finished(target, frames, home, directed=directed, imported=not directed)
    final = initial if reuse else review(target, meta, landing=landing)
    if final["frames"] % 24:
        raise ValueError("Incomplete playback chunk")
    # A clip kept from before met its own take's limit then.
    limit = STEP_DB[0] if reuse else step_limit(frames, home)
    score, edge_db, edges = check_edges(decoded(target), home, limit=limit)
    return {
        "method": "guided" if guided else "import",
        "reused": reuse,
        "edge_db": edge_db,
        "landing_frames": landing,
        "before": initial,
        "after": final,
        "home_db": score,
    }, edges


def check_joins(edges):
    # Pairwise join scores use the same luma scale as the motion report.
    review = {k: (_review_luma(first), _review_luma(last)) for k, (first, last) in edges.items()}
    scores = {a: {b: psnr(last, first) for b, (first, _) in review.items()} for a, (_, last) in review.items()}
    for a, row in scores.items():
        for b, value in row.items():
            if not np.array_equal(edges[a][0], edges[b][0]) or value < 35 or psnr(edges[a][1], edges[b][0]) < 31:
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
    # A distributed pack can also be a source. Its checksums and compiled
    # bank describe the old footage. Never export those as part of a repair.
    receipt = dest / "sparkle.json"
    if receipt.is_file() and json.loads(receipt.read_bytes()).get("arch") == "sparklive-avatar":
        receipt.unlink()
        if (dest / "bank").is_dir():
            shutil.rmtree(dest / "bank")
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
        if result["landing_frames"] == 6:
            entry = {**entry, "transition": "registered-return"}
        manifest["clips"].append({**entry, "bookended": True, "video": target.relative_to(dest).as_posix()})
        print("Accepted", name, result["method"], flush=True)
    if not paths:
        raise ValueError("No usable motion clips in this pack")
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
    report["transitions"] = []
    reel = matched_reel(((name, paths[name]) for name in order), decoded, report["transitions"], home=home)
    write_movie(out / "preview.mp4", reel)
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
