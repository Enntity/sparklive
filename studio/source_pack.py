# SPDX-License-Identifier: Apache-2.0
"""Source avatar packs shared by Studio and the two offline bank compilers."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tarfile
from typing import Iterator


CLIP_SECTIONS = ("clips", "idle", "emotions")


def source_clips(manifest: dict) -> Iterator[dict]:
    """Read Studio and legacy entries together. The first occurrence of an ID wins."""
    seen = set()
    for section in CLIP_SECTIONS:
        entries = manifest.get(section)
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"manifest.{section} must be a list")
        for i, entry in enumerate(entries):
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"].strip():
                raise ValueError(f"manifest.{section}[{i}] needs a clip id")
            if entry["id"] not in seen:
                seen.add(entry["id"])
                yield entry


def clip_metadata(entry: dict) -> dict:
    """Convert only playback fields to the bank format. Explicit false beats any alias."""
    def flag(key: str, alias: str | None = None) -> bool:
        value = entry.get(key, entry.get(alias, False) if alias else False)
        if not isinstance(value, bool):
            raise ValueError(f"Clip {entry['id']}: {key} must be a boolean")
        return value

    mood = str(entry.get("mood") or "neutral").lower()
    anchor = entry.get("anchor_mood", entry.get("anchorMood", "neutral"))
    if anchor not in ("neutral", mood) or (anchor != "neutral" and not flag("bookended")):
        raise ValueError(f"Clip {entry['id']}: a separate anchor needs a bookended clip of that mood")
    return {
        "id": entry["id"],
        "mood": mood,
        "anchor_mood": anchor,
        "one_shot": flag("one_shot", "oneShot"),
        "is_base_idle": flag("is_base_idle", "isBaseIdle"),
        "bookended": flag("bookended"),
        "playback_style": entry.get("playback_style", entry.get("playbackStyle")) or "",
    }


def idle_families(manifest: dict, clips: list[dict]) -> dict:
    """Expose compiled listening moods, preserving explicit artist choices.

    A mood without a separate portrait can share the neutral listening
    takes. A one-shot never establishes an ambient mood.
    """
    families = dict(manifest.get("idle_mood_families") or manifest.get("idleMoodFamilies") or {})
    rest = list(dict.fromkeys(
        c["mood"] for c in clips if c.get("is_base_idle") and not c.get("one_shot")
        and c.get("mood") in ("warm", "neutral") and c.get("anchor_mood", "neutral") == "neutral"
    ))
    if rest:
        families.setdefault("neutral", rest)
    for clip in clips:
        mood = clip.get("mood")
        if not mood or mood in ("neutral", "warm") or clip.get("one_shot") or not clip.get("bookended"):
            continue
        shared = rest if clip.get("anchor_mood", "neutral") == "neutral" else []
        families.setdefault(mood, [mood, *shared])
    return families


def pack_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"Expected a relative pack path, got {name!r}")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"File outside pack: {name}")
    if not path.is_file():
        raise ValueError(f"Missing pack file: {name}")
    return path


def source_videos(root: Path, manifest: dict) -> list[tuple[dict, Path]]:
    videos = []
    for entry in source_clips(manifest):
        if not entry.get("video"):
            raise ValueError(f"Clip {entry['id']} needs a video path in the source manifest.json")
        videos.append((clip_metadata(entry), pack_file(root, entry["video"])))
    return videos


def resolve_pack_dir(pack: Path, tmp_dir: Path) -> Path:
    if pack.is_dir():
        return pack
    if not pack.is_file() or not pack.name.endswith((".tar", ".tar.gz", ".tgz")):
        raise ValueError(f"Expected an extracted directory or tar archive: {pack}")

    # Copy regular files only. Never apply archive permissions or follow links.
    with tarfile.open(pack, "r:*") as archive:
        for member in archive:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not (member.isdir() or member.isfile()):
                raise ValueError(f"Unsupported archive member: {member.name}")
            if member.isdir():
                continue
            dest = tmp_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
    manifests = [p for pattern in ("manifest.json", "*/manifest.json")
                 for p in tmp_dir.glob(pattern) if p.is_file()]
    if len(manifests) != 1:
        raise ValueError("Expected one manifest.json at the archive root or one folder down")
    return manifests[0].parent


def read_manifest(root: Path) -> dict:
    manifest = json.loads(pack_file(root, "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or (manifest.get("chunked_bookends") and "anchors" in manifest):
        raise ValueError("Provide the source manifest.json instead of a compiled bank manifest")
    for key in ("framing", "voice", "assets"):
        if manifest.get(key) is not None and not isinstance(manifest[key], dict):
            raise ValueError(f"manifest.{key} must be an object")
    return manifest


def face_crop(manifest: dict, override: str) -> tuple[float, ...]:
    values = override.split(",") if override else (manifest.get("framing") or {}).get("faceCrop")
    if values is None:
        return (0.15, 0.05, 0.85, 0.75)
    if not isinstance(values, list) or not all(isinstance(x, (int, float, str)) for x in values):
        raise ValueError("Expected four coordinates in framing.faceCrop")
    box = tuple(float(x) for x in values)
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("Expected a normalized face crop [left, top, right, bottom]")
    return box


def home_image(root: Path, manifest: dict, override: str) -> Path | None:
    if override:
        return Path(override)
    name = manifest.get("home") or (manifest.get("assets") or {}).get("base")
    return pack_file(root, name) if name else None


def voice_registers(root: Path) -> dict:
    """Resolve calibrated and legacy register paths inside this pack before loading models."""
    name = "voice/registers/registers.json"
    if not (root / name).is_file():
        return {}
    metadata = json.loads(pack_file(root, name).read_text(encoding="utf-8"))
    for entry in (metadata.get("registers") or {}).values():
        if not entry.get("wav"):
            continue
        wav = Path(entry["wav"])
        if wav.is_absolute():
            # Old Studio exports recorded absolute .../voice/registers/<name>.wav
            # and .../voice/reference.wav paths. Rebase only their in-pack suffix.
            if wav.parent.name == "registers":
                wav = Path(wav.name)
            elif wav.parent.name == "voice":
                wav = Path("..") / wav.name
            else:
                raise ValueError("Voice registers must reference files inside the pack")
        entry["wav"] = pack_file(root, str(Path(name).parent / wav))
    return metadata
