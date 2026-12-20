# SPDX-License-Identifier: Apache-2.0
"""Export only reviewed media, its bank and explicitly requested persona text."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from ..source_pack import home_image, pack_file, read_manifest, source_videos, voice_registers


def _json(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()


def _write_pack(archive, folder, minds, seen):
    src = folder / "source"
    banks = folder / "banks"
    if any(p.is_symlink() for root in (src, banks) for p in [root, *root.rglob("*")]):
        raise ValueError("Use regular source and bank files")
    data = read_manifest(src)
    slug = data.get("entityId", "")
    if (
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", slug)
        or len(slug) > 40
        or slug.endswith(("-", "_"))
        or slug == "all"
        or slug in seen
    ):
        raise ValueError(f"Invalid or repeated avatar ID {slug!r}")
    seen.add(slug)
    bank = json.loads(pack_file(banks, f"{slug}_wander_manifest.json").read_bytes())
    videos = source_videos(src, data)
    clips = {c["id"]: c for c in bank["clips"]}
    report = json.loads((folder / "review.json").read_bytes())
    if (
        bank["entity"] != slug
        or len(clips) != len(bank["clips"])
        or set(clips) != {c["id"] for c, _ in videos}
        or set(clips) != set(report["accepted"])
    ):
        raise ValueError(f"Mismatched source, review and bank for {slug}")
    for name, clip in clips.items():
        if clip["num_frames_25fps"] != report["accepted"][name]["after"]["frames"]:
            raise ValueError(f"Clip length changed for {slug}/{name}")

    root = slug + "-avatar"
    checksums = {}

    def add(name, raw):
        archive.writestr(root + "/" + name, raw)
        checksums[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    files = {path for _, path in videos}
    portrait = home_image(src, data, "")
    if portrait:
        # The browser uses this fixed path for thumbnails and later
        # Motion Forge requests. Use the reviewed crop, not an older
        # input portrait that might also exist under identity/.
        data["home"] = "identity/home.png"
        add(data["home"], portrait.read_bytes())
    voice = data.get("voice") or {}
    if voice.get("refAudio"):
        reference = pack_file(src, voice["refAudio"])
        files.add(reference)
        if reference.relative_to(src.resolve()).as_posix() != "voice/reference.wav":
            # Registers may already refer to the source path.
            add("voice/reference.wav", reference.read_bytes())
            voice["refAudio"] = "voice/reference.wav"
    registers = voice_registers(src)
    if registers:
        for entry in registers.get("registers", {}).values():
            if entry.get("wav"):
                files.add(entry["wav"])
                entry["wav"] = os.path.relpath(entry["wav"], src / "voice/registers")
        add("voice/registers/registers.json", _json(registers))

    for path in sorted(files):
        name = path.relative_to(src.resolve()).as_posix()
        if name in checksums or name in ("manifest.json", "sparkle.json") or name.startswith("bank/"):
            raise ValueError(f"Reserved file name: {name}")
        add(name, path.read_bytes())

    names = [f"{slug}_wander_manifest.json", f"{slug}_wander_bank.safetensors"]
    if bank.get("voice_ref_file"):
        if bank["voice_ref_file"] != f"{slug}_voice_ref.json":
            raise ValueError("Unexpected voice file name")
        names.append(bank["voice_ref_file"])
    for name in names:
        add("bank/" + name, pack_file(banks, name).read_bytes())

    # An explicit profile file is authoritative. A typo must not silently
    # turn a conversational avatar into a generic assistant on install.
    if minds is None:
        persona = data.get("persona", "")
    else:
        profile = minds.get(slug)
        if not isinstance(profile, dict) or not str(profile.get("persona") or "").strip():
            raise ValueError(f"Missing persona for {slug} in --minds")
        persona = profile["persona"]
    if not isinstance(persona, str):
        raise ValueError("Expected persona text")
    if not persona.strip():
        print(f"Warning: {slug} has no persona. Supply --minds for a conversational pack.")
    data.update(slug=slug, name=data.get("displayName") or slug, persona=persona, pack_tier=bank["pack_tier"])
    add("manifest.json", _json(data))
    archive.writestr(
        root + "/sparkle.json",
        _json(
            {
                "schema": "glitter.sparkle.v1",
                "arch": "sparklive-avatar",
                "name": root,
                "source": "SparkLive Avatar Studio",
                "files": checksums,
            }
        ),
    )
    archive.write(folder / "preview.mp4", f"previews/{slug}.mp4")
    archive.writestr(f"previews/{slug}.json", _json(report))


def export(packs, output, minds=None):
    profiles = json.loads(minds.read_bytes()) if minds else None
    if minds and not isinstance(profiles, dict):
        raise ValueError("Expected --minds to contain a profile map")
    if not packs or output.exists():
        raise ValueError("Use at least one pack and a new ZIP filename")
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "avatars.zip"
        with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            for pack in packs:
                _write_pack(archive, pack, profiles, seen)
            archive.write(Path(__file__).with_name("install.py"), "install.py")
            archive.writestr(
                "README.txt",
                "SparkLive Studio avatars\n\n"
                + ", ".join(sorted(seen))
                + "\n\nUnzip the entire archive. With Studio stopped, check the target first.\n"
                "python3 install.py --state-dir /path/to/deploy/state --check all\n"
                "python3 install.py --state-dir /path/to/deploy/state all\n\n"
                "Replace all with individual names to install a selection. Use --banks-dir for a custom location. "
                "Existing avatars are never overwritten. Restart Studio to load the banks. "
                "The previews folder has the 1x clips and build reports.\n",
            )
        target.rename(output)
    print("Exported", ", ".join(sorted(seen)), "to", output)
