#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lay a finished pack, as a Runtime syncs it, out as an avatar folder.

A finished pack plays, but nothing can be added to it. As a folder of its own beside the other avatars it
learns gestures and rests in its dreams like one built in the Studio. The pack itself is only read, and its
files go in as they are: with --sha256 only the one that was approved is opened.

    python tools/open_pack.py packs/nova state/avatars --sha256 <digest>
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.pack_sync import compute_pack_digest, inspect_installed_pack


def open_pack(pack: Path, packs_root: Path, sha256: str = "") -> Path:
    if pack.is_symlink() or any(file.is_symlink() for file in pack.rglob("*")):
        raise ValueError("A pack holds files, not links")
    if sha256 and compute_pack_digest(pack)[0] != sha256:
        raise ValueError("This is not the pack that was approved")
    info = inspect_installed_pack(pack.parent, pack.name)
    if not all(info[f"has_{part}"] for part in ("bank", "manifest", "voice_ref", "portrait")):
        raise ValueError("A finished pack has a bank, its manifest, a voice and a portrait")
    slug, home = info["entity"], packs_root / f"{info['entity']}-avatar"
    if home.exists():
        raise FileExistsError(f"{home} is there already, with what the avatar has learned")
    made = json.loads((pack / "wander_manifest.json").read_text(encoding="utf-8"))
    voice = json.loads((pack / "voice_ref.json").read_text(encoding="utf-8"))
    moods = {mood: json.loads(Path(file).read_text(encoding="utf-8")) for mood, file in info["_paths"]["voice_registers"].items()}
    packs_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{slug}.", dir=packs_root) as tmp:
        new = Path(tmp) / "new"
        (new / "identity").mkdir(parents=True)
        (new / "bank").mkdir()
        shutil.copyfile(info["_paths"]["portrait_path"], new / "identity" / "home.png")
        for part in ("wander_bank.safetensors", "wander_manifest.json"):
            shutil.copyfile(pack / part, new / "bank" / f"{slug}_{part}")
        (new / "bank" / f"{slug}_voice_ref.json").write_text(json.dumps(
            {"entity": slug, **voice, "registers": {**moods, **(voice.get("registers") or {})}}), encoding="utf-8")
        (new / "manifest.json").write_text(json.dumps({
            "schema_version": 2, "slug": slug, "name": made.get("display_name") or slug, "home": "identity/home.png",
            "pack_tier": made.get("pack_tier") or "full", "clips": []}, indent=2) + "\n", encoding="utf-8")
        os.replace(new, home)
    return home


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pack", type=Path)
    parser.add_argument("packs_root", type=Path)
    parser.add_argument("--sha256", default="")
    args = parser.parse_args()
    print(open_pack(args.pack, args.packs_root, args.sha256))
