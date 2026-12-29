# SPDX-License-Identifier: Apache-2.0
"""Film additional listening clips and gestures in a new copy of a verified Studio export."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from .install import verify
from ..builder import add_bank_clip
from ..motions import MotionForgeManager, find_standard_motion


def extend(source, dest, clips, engine, seed=0):
    """Do not touch the live pack, operator bindings or active gesture bank."""
    slug = source.name.removesuffix("-avatar")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", slug) or source.name != slug + "-avatar":
        raise ValueError("Expected a Studio export named <slug>-avatar")
    verify(slug, source.parent)
    if dest.exists() or dest.is_symlink() or source.resolve() in dest.resolve().parents:
        raise ValueError("Use a fresh output directory outside the pack")
    bank = json.loads((source / "bank" / f"{slug}_wander_manifest.json").read_bytes())
    existing = {c["id"] for c in bank["clips"]}
    specs = []
    for cid in clips:
        spec = find_standard_motion(cid)
        if not spec or spec["id"] in existing or spec["id"] != cid:
            raise ValueError(f"Expected an additional standard motion, got {cid}")
        specs.append(spec)
        existing.add(cid)
    if not specs or bank["entity"] != slug:
        raise ValueError("Missing motions or mismatched bank")
    from tools.build_wander_bank import decode_mp4_exact_25fps, native_clip

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp).resolve()
        pack = root / source.name
        shutil.copytree(source, pack)
        banks = pack / "bank"
        manager = MotionForgeManager(engine, root, banks)
        for spec in specs:
            cid = spec["id"]
            result = manager.forge_single_motion_sync(
                slug, spec, seed=seed, engine="ltx25", source_home=pack / "identity/home.png",
                on_take=lambda n, total, missed: print(cid, n, "/", total, missed, flush=True),
            )
            video = pack / "clips" / (cid + ".mp4")
            frames, _ = decode_mp4_exact_25fps(video, (0, 0, 1, 1))
            if not result["ok"] or result["compiled"] or len(frames) != result["frames"] or len(frames) % 24:
                raise ValueError("Expected a reviewed offline take in whole playback chunks")
            add_bank_clip(banks, slug, spec, *native_clip(engine, frames, portrait=pack / "identity/home.png"))
        index = pack / "sparkle.json"
        manifest = json.loads(index.read_bytes())
        for f in pack.rglob("*"):
            if f.is_file() and f != index:
                manifest["files"][f.relative_to(pack).as_posix()] = {
                    "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                }
        index.write_text(json.dumps(manifest, indent=2) + "\n")
        verify(slug, root)
        dest.mkdir()
        return pack.rename(dest / source.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--engine", default="http://127.0.0.1:8080")
    parser.add_argument("--seed", type=int, default=0)
    print(extend(**vars(parser.parse_args())))
