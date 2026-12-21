#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Install selected original SparkLive avatars into a stopped local Studio."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import tempfile
import time

ROOT = Path(__file__).resolve().parent
NAMES = tuple(
    sorted(
        p.name[:-7]
        for p in ROOT.glob("*-avatar")
        if re.fullmatch(r"[a-z0-9][a-z0-9_-]*-avatar", p.name) and p.is_dir()
    )
)


def verify(slug, root=None):
    source = (root or ROOT) / (slug + "-avatar")
    if source.is_symlink() or (source / "sparkle.json").is_symlink():
        raise ValueError("Expected a regular avatar directory")
    index = json.loads((source / "sparkle.json").read_text())
    if index["name"] != source.name or index["arch"] != "sparklive-avatar":
        raise ValueError("Unexpected avatar " + slug)
    actual = set()
    for f in source.rglob("*"):
        if f.is_symlink():
            raise ValueError(f"Link found in {source.name}")
        if f.is_file() and f != source / "sparkle.json":
            name = f.relative_to(source).as_posix()
            actual.add(name)
            item = index["files"][name]
            if (
                f.stat().st_size != item["bytes"]
                or hashlib.sha256(f.read_bytes()).hexdigest() != item["sha256"]
            ):
                raise ValueError("Checksum mismatch for " + name)
    required = {"manifest.json", f"bank/{slug}_wander_manifest.json", f"bank/{slug}_wander_bank.safetensors"}
    if actual != set(index["files"]) or not required <= actual:
        raise ValueError(f"Incomplete pack {slug}")
    info = json.loads((source / "manifest.json").read_text())
    if info["entityId"] != slug or info["slug"] != slug:
        raise ValueError("Mismatched slug")
    return source, dict(
        slug=slug,
        name=info["name"],
        persona=info["persona"],
        updated_at=time.time(),
        brain=dict(
            mode="direct",
            provider="local",
            model="default",
            base_url="",
            runtime_url="",
            temperature=0.74,
            max_tokens=96,
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--state-dir", type=Path, required=True, help="SparkLive state folder, usually deploy/state"
    )
    ap.add_argument("--banks-dir", type=Path, help="Banks folder, usually deploy/assets/banks")
    ap.add_argument("--check", action="store_true", help="Verify without installing")
    ap.add_argument("avatars", nargs="+", choices=(*NAMES, "all"))
    args = ap.parse_args()
    state = args.state_dir.resolve()
    avatars = state / "avatars"
    banks = args.banks_dir or state.parent / "assets" / "banks"
    mind_file = state / "minds.json"
    if mind_file.is_symlink() or avatars.is_symlink():
        ap.error("Use a regular state directory.")
    minds = json.loads(mind_file.read_bytes()) if mind_file.is_file() else {}
    protected = Path(os.getenv("SPARKLIVE_RUNTIME_BINDINGS") or state / "runtime-identities")
    if os.getenv("SPARKLIVE_RUNTIME_BINDINGS") and not protected.is_dir():
        ap.error("Runtime identity directory is unavailable.")
    packs = {}
    if not NAMES or any(len(slug) > 40 or slug == "all" or slug.endswith(("-", "_")) for slug in NAMES):
        ap.error("No avatars found beside installer")
    for slug in NAMES if "all" in args.avatars else dict.fromkeys(args.avatars):
        for ext in (".pin", ".json"):
            if os.path.lexists(protected / (slug + ext)):
                ap.error("Existing runtime registration for " + slug)
        src, mind = verify(slug)
        if (
            slug in minds
            or any(os.path.lexists(avatars / name) for name in (src.name, slug))
            or any(banks.glob(slug + "_*"))
        ):
            ap.error("Already present, leaving existing files alone: " + slug)
        print("Verified", slug)
        minds[slug] = mind
        packs[slug] = src
    if args.check:
        print("Verified", ", ".join(packs))
        return
    avatars.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=state) as tmp:
        staged = Path(tmp)
        new_minds = staged / "minds.json"
        new_minds.write_text(json.dumps(minds, indent=2, sort_keys=True) + "\n")
        new_minds.chmod(0o600)
        for src in packs.values():
            shutil.copytree(src, staged / src.name)
        installed = []
        try:
            for src in packs.values():
                path = avatars / src.name
                (staged / src.name).rename(path)
                installed.append(path)
            new_minds.replace(mind_file)
        except Exception:
            for path in installed:
                path.rename(staged / path.name)
            raise
    print("Installed", ", ".join(packs))


if __name__ == "__main__":
    main()
