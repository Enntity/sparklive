# SPDX-License-Identifier: Apache-2.0
"""Portable entity avatar pack sync & Glitter hot-registration routes.

Allows any remote Enntity Runtime (e.g. running on a mini home server) to treat
SparkLive as a stateless GPU appliance:
  1. ``GET /v1/live/packs/{entity}`` returns whether the entity's canonical pack
     is cached under ``/state/avatars/{entity}/`` and its deterministic SHA-256.
  2. ``POST /v1/live/upload_pack`` accepts a tar / tar.gz (raw body or multipart
     ``pack``/``file`` field), safely extracts and normalizes canonical filenames,
     verifies the SHA-256 digest, atomically installs into ``/state/avatars/{entity}/``,
     and registers the bank, manifest, base voice reference, named voice registers,
     and portrait with Glitter via ``POST /v1/live/register_entity``.
  3. ``POST /v1/live/packs/{entity}/register`` re-registers an already-cached pack
     into Glitter without re-uploading bytes (e.g. after a Glitter restart).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import shutil
import tarfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

import aiohttp
from aiohttp import web

from gateway.session_auth import sanitize_slug

MAX_PACK_BYTES = 256 * 1024 * 1024  # 256 MiB total extracted safety cap
MAX_PACK_FILES = 128

PACK_SYNC_KEY = web.AppKey("sparklive_pack_sync", object) if hasattr(web, "AppKey") else "sparklive_pack_sync"


def _normalize_member_relpath(raw_name: str, slug: str) -> str | None:
    """Validate and normalize a tar member path into canonical pack layout.

    Returns a clean relative POSIX path or ``None`` if the member should be skipped
    (e.g. directory entries or metadata like ``pack.json`` / macOS ``._*`` files).
    Raises ``ValueError`` on unsafe paths (absolute, traversal).
    """
    cleaned = str(raw_name or "").replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.endswith("/"):
        return None
    if cleaned.startswith("/"):
        raise ValueError(f"unsafe absolute path in pack: {raw_name}")
    norm = posixpath.normpath(cleaned)
    if norm in (".", "..") or norm.startswith("../") or "/../" in f"/{norm}":
        raise ValueError(f"unsafe path traversal in pack: {raw_name}")

    parts = norm.split("/")
    base = parts[-1]
    if base.startswith("._") or base in (".DS_Store", "pack.json"):
        return None
    # Allow a single optional top-level folder (e.g. "avatar-pack/..." or "<slug>/...")
    if len(parts) >= 2 and parts[0] in (slug, f"{slug}-pack", f"{slug}-avatar", "avatar-pack"):
        parts = parts[1:]
        norm = "/".join(parts)
        base = parts[-1]

    if len(parts) == 1:
        lower = base.lower()
        if lower in ("wander_bank.safetensors", f"{slug}_wander_bank.safetensors") or lower.endswith("_wander_bank.safetensors"):
            return "wander_bank.safetensors"
        if lower in ("wander_manifest.json", f"{slug}_wander_manifest.json") or lower.endswith("_wander_manifest.json"):
            return "wander_manifest.json"
        if lower in ("voice_ref.json", f"{slug}_voice_ref.json") or lower.endswith("_voice_ref.json"):
            return "voice_ref.json"
        if lower in ("portrait.png", "home.png", f"{slug}.png", f"{slug}_home.png", f"{slug}_home_1080.png"):
            return "portrait.png"
        if lower in ("portrait.jpg", "portrait.jpeg", "home.jpg", f"{slug}.jpg"):
            return "portrait.jpg"
        return norm

    if len(parts) == 2 and parts[0] in ("voice_registers", f"{slug}_voice_registers"):
        lower = base.lower()
        if not lower.endswith(".json"):
            return None
        stem = lower[:-5]
        prefix = f"{slug}_"
        if stem.startswith(prefix) and len(stem) > len(prefix):
            stem = stem[len(prefix):]
        clean_reg = "".join(ch for ch in stem if ch.isalnum() or ch in ("_", "-"))
        if not clean_reg:
            raise ValueError(f"invalid voice register filename: {raw_name}")
        return f"voice_registers/{clean_reg}.json"

    if len(parts) == 2 and parts[0] == "identity" and parts[1].lower() in ("home.png", "portrait.png"):
        return "portrait.png"
    if len(parts) == 2 and parts[0] == "identity" and parts[1].lower() in ("home.jpg", "portrait.jpg"):
        return "portrait.jpg"

    return norm


def compute_pack_digest(pack_dir: Path) -> tuple[str, dict[str, int]]:
    """Compute canonical SHA-256 across all payload files in ``pack_dir``.

    Matches ``enntity-runtime/src/avatar/packSync.js`` byte-for-byte:
    for each file (excluding ``pack.json`` and dotfiles) sorted by relative POSIX path:
    ``sha256.update(rel_path.encode('utf-8') + b'\\0' + str(size).encode('ascii') + b'\\0' + content)``.
    """
    entries: list[tuple[str, Path]] = []
    if pack_dir.is_dir():
        for root, dirs, files in os.walk(pack_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for fn in sorted(files):
                if fn.startswith(".") or fn == "pack.json":
                    continue
                full = Path(root) / fn
                if not full.is_file() or full.is_symlink():
                    continue
                rel = full.relative_to(pack_dir).as_posix()
                entries.append((rel, full))
    entries.sort(key=lambda pair: pair[0])
    h = hashlib.sha256()
    sizes: dict[str, int] = {}
    for rel, full in entries:
        data = full.read_bytes()
        sizes[rel] = len(data)
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\0")
        h.update(data)
    return h.hexdigest(), sizes


def inspect_installed_pack(avatars_root: Path, entity: str) -> dict:
    slug = sanitize_slug(entity)
    pack_dir = avatars_root / slug
    if not pack_dir.is_dir():
        return {
            "entity": slug,
            "installed": False,
            "sha256": None,
            "has_bank": False,
            "has_manifest": False,
            "has_voice_ref": False,
            "has_portrait": False,
            "registers": [],
            "files": {},
        }

    bank = pack_dir / "wander_bank.safetensors"
    manifest = pack_dir / "wander_manifest.json"
    voice_ref = pack_dir / "voice_ref.json"
    portrait_png = pack_dir / "portrait.png"
    portrait_jpg = pack_dir / "portrait.jpg"
    portrait = portrait_png if portrait_png.is_file() else (portrait_jpg if portrait_jpg.is_file() else None)
    reg_dir = pack_dir / "voice_registers"
    registers: dict[str, str] = {}
    if reg_dir.is_dir():
        for p in sorted(reg_dir.glob("*.json")):
            if p.is_file():
                registers[p.stem.lower()] = str(p)

    meta_file = pack_dir / "pack.json"
    stored_sha: str | None = None
    stored_files: dict[str, int] = {}
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(meta.get("sha256"), str) and meta["sha256"]:
                stored_sha = meta["sha256"]
            if isinstance(meta.get("files"), dict):
                stored_files = {str(k): int(v) for k, v in meta["files"].items()}
        except Exception:
            stored_sha = None

    has_any = bank.is_file() or voice_ref.is_file() or bool(registers) or portrait is not None
    if has_any and not stored_sha:
        stored_sha, stored_files = compute_pack_digest(pack_dir)

    return {
        "entity": slug,
        "installed": has_any,
        "sha256": stored_sha if has_any else None,
        "has_bank": bank.is_file(),
        "has_manifest": manifest.is_file(),
        "has_voice_ref": voice_ref.is_file(),
        "has_portrait": portrait is not None,
        "registers": sorted(registers.keys()),
        "files": stored_files,
        "_paths": {
            "dir": str(pack_dir),
            "bank_path": str(bank) if bank.is_file() else "",
            "manifest_path": str(manifest) if manifest.is_file() else "",
            "voice_ref_path": str(voice_ref) if voice_ref.is_file() else "",
            "portrait_path": str(portrait) if portrait is not None else "",
            "voice_registers": registers,
        },
    }


def build_register_payload(info: dict, *, switch_to: bool = False) -> dict:
    paths = info.get("_paths") or {}
    payload: dict = {"entity": info["entity"], "switch_to": bool(switch_to)}
    if paths.get("bank_path") and paths.get("manifest_path"):
        payload["bank_path"] = paths["bank_path"]
        payload["manifest_path"] = paths["manifest_path"]
    if paths.get("voice_ref_path"):
        payload["voice_ref_path"] = paths["voice_ref_path"]
    if paths.get("voice_registers"):
        payload["voice_registers"] = dict(paths["voice_registers"])
    if paths.get("portrait_path"):
        payload["portrait_path"] = paths["portrait_path"]
    return payload


def extract_pack_archive(
    archive_bytes: bytes,
    *,
    avatars_root: Path,
    entity: str,
    expected_sha256: str = "",
) -> dict:
    slug = sanitize_slug(entity)
    if not archive_bytes:
        raise ValueError("empty pack archive")
    if len(archive_bytes) > MAX_PACK_BYTES:
        raise ValueError(f"pack archive exceeds {MAX_PACK_BYTES} byte limit")

    avatars_root.mkdir(parents=True, exist_ok=True)
    staging = avatars_root / f".{slug}.staging.{uuid.uuid4().hex[:10]}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        total_bytes = 0
        file_count = 0
        try:
            tf = tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*")
        except tarfile.TarError as exc:
            raise ValueError(f"invalid tar archive: {exc}") from exc

        with tf:
            for member in tf.getmembers():
                if member.isdir():
                    continue
                if member.issym() or member.islnk() or not member.isfile():
                    raise ValueError(f"unsupported non-regular tar entry: {member.name}")
                rel = _normalize_member_relpath(member.name, slug)
                if rel is None:
                    continue
                file_count += 1
                if file_count > MAX_PACK_FILES:
                    raise ValueError(f"pack exceeds {MAX_PACK_FILES} file limit")
                total_bytes += max(0, member.size)
                if total_bytes > MAX_PACK_BYTES:
                    raise ValueError(f"extracted pack exceeds {MAX_PACK_BYTES} byte limit")
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                dest = (staging / rel).resolve()
                staging_resolved = staging.resolve()
                if staging_resolved not in dest.parents:
                    raise ValueError(f"resolved path escapes staging dir: {member.name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(extracted.read())

        if file_count == 0:
            raise ValueError("pack archive contained no recognized avatar files")

        digest, files_map = compute_pack_digest(staging)
        expected_clean = str(expected_sha256 or "").strip().lower()
        if expected_clean and digest != expected_clean:
            raise ValueError(f"pack sha256 mismatch: expected {expected_clean}, got {digest}")

        reg_dir = staging / "voice_registers"
        registers = sorted(p.stem.lower() for p in reg_dir.glob("*.json")) if reg_dir.is_dir() else []
        meta = {
            "schema_version": 1,
            "entity": slug,
            "sha256": digest,
            "registers": registers,
            "files": files_map,
            "uploaded_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        (staging / "pack.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        target = avatars_root / slug
        backup = avatars_root / f".{slug}.old.{uuid.uuid4().hex[:8]}"
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(staging, target)
        except Exception:
            if backup.exists() and not target.exists():
                os.replace(backup, target)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return inspect_installed_pack(avatars_root, slug)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def mount_pack_sync_routes(
    app: web.Application,
    *,
    avatars_root: Path,
    engine_url: str,
    get_http_session: Callable[[], aiohttp.ClientSession | None],
    stage_allowed: Callable | None = None,
    on_pack_updated: Callable[[str], None] | None = None,
) -> dict:
    """Mount ``GET /v1/live/packs/{entity}``, ``POST /v1/live/packs/{entity}/register``,
    and ``POST /v1/live/upload_pack`` on the gateway app."""

    async def _register_with_engine(
        info: dict,
        *,
        switch_to: bool = False,
        warm_registers: bool = False,
    ) -> tuple[bool, dict]:
        if switch_to and stage_allowed and not stage_allowed(info["entity"]):
            return False, {"ok": False, "error": "Active registered call"}
        payload = build_register_payload(info, switch_to=switch_to)
        if not any(k in payload for k in ("bank_path", "voice_ref_path", "voice_registers", "portrait_path")):
            return False, {"ok": False, "error": "pack has no registrable assets"}
        sess = get_http_session()
        if sess is None:
            return False, {"ok": False, "error": "gateway http session unavailable"}
        try:
            async with sess.post(
                f"{engine_url}/v1/live/register_entity",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=60.0),
            ) as r:
                raw = await r.text()
                try:
                    data = json.loads(raw) if raw else {}
                except Exception:
                    data = {"raw": raw[:200]}
                if r.status != 200 or data.get("ok") is False:
                    return False, {"ok": False, "status": r.status, "engine": data}
                if warm_registers and (payload.get("voice_ref_path") or payload.get("voice_registers")):
                    try:
                        async with sess.post(
                            f"{engine_url}/v1/live/warm_voice_registers",
                            json={"entity": info["entity"]},
                            timeout=aiohttp.ClientTimeout(total=60.0),
                        ) as wr:
                            data["warm_registers_status"] = wr.status
                    except Exception as exc:
                        data["warm_registers_error"] = str(exc)
                return True, data
        except Exception as exc:
            return False, {"ok": False, "error": str(exc)}

    async def _engine_has_entity(slug: str) -> bool | None:
        sess = get_http_session()
        if sess is None:
            return None
        try:
            async with sess.get(f"{engine_url}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                if r.status != 200:
                    return None
                data = await r.json()
                avail = [sanitize_slug(str(e)) for e in (data.get("available_entities") or [])]
                cur = sanitize_slug(str(data.get("entity") or ""))
                return slug in avail or slug == cur
        except Exception:
            return None

    async def get_pack_status(req: web.Request) -> web.Response:
        slug = sanitize_slug(req.match_info.get("entity", ""))
        info = inspect_installed_pack(avatars_root, slug)
        engine_loaded = await _engine_has_entity(slug)
        public = {k: v for k, v in info.items() if not k.startswith("_")}
        if engine_loaded is not None:
            public["engine_loaded"] = engine_loaded
        return web.json_response({"ok": True, **public})

    async def register_cached_pack(req: web.Request) -> web.Response:
        slug = sanitize_slug(req.match_info.get("entity", ""))
        info = inspect_installed_pack(avatars_root, slug)
        if not info.get("installed"):
            return web.json_response({"ok": False, "error": f"pack not installed for {slug}"}, status=404)
        body = {}
        try:
            if req.can_read_body:
                body = await req.json()
                if not isinstance(body, dict):
                    body = {}
        except Exception:
            body = {}
        switch_to = bool(body.get("switch_to", False))
        warm_registers = bool(body.get("warm_registers", False))
        ok, engine_resp = await _register_with_engine(info, switch_to=switch_to, warm_registers=warm_registers)
        public = {k: v for k, v in info.items() if not k.startswith("_")}
        if not ok:
            return web.json_response({"ok": False, "pack": public, "engine": engine_resp}, status=502)
        if on_pack_updated is not None:
            on_pack_updated(slug)
        return web.json_response({"ok": True, **public, "registered": True, "engine": engine_resp})

    async def upload_pack(req: web.Request) -> web.Response:
        entity = (req.query.get("entity") or req.headers.get("X-SparkLive-Entity") or "").strip()
        expected_sha = (req.query.get("sha256") or req.headers.get("X-SparkLive-Pack-Sha256") or "").strip()
        switch_to = str(req.query.get("switch_to", "0")).strip().lower() in ("1", "true", "yes")
        warm_registers = str(req.query.get("warm_registers", "0")).strip().lower() in ("1", "true", "yes")
        archive_bytes = b""

        ctype = (req.content_type or "").lower()
        if ctype.startswith("multipart/"):
            reader = await req.multipart()
            while True:
                part = await reader.next()
                if part is None:
                    break
                name = str(part.name or "").strip()
                if name in ("pack", "file", "archive"):
                    archive_bytes = await part.read(decode=False)
                elif name == "entity":
                    entity = (await part.text()).strip()
                elif name == "sha256":
                    expected_sha = (await part.text()).strip()
                elif name == "switch_to":
                    switch_to = (await part.text()).strip().lower() in ("1", "true", "yes")
                elif name == "warm_registers":
                    warm_registers = (await part.text()).strip().lower() in ("1", "true", "yes")
        else:
            archive_bytes = await req.read()

        if not entity:
            return web.json_response({"ok": False, "error": "entity is required"}, status=400)
        try:
            if stage_allowed and not stage_allowed(sanitize_slug(entity), replace=True):
                raise web.HTTPConflict(text="Pack is registered. Use trusted provisioning")
            info = extract_pack_archive(
                archive_bytes,
                avatars_root=avatars_root,
                entity=entity,
                expected_sha256=expected_sha,
            )
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

        slug = info["entity"]
        if on_pack_updated is not None:
            on_pack_updated(slug)

        ok, engine_resp = await _register_with_engine(info, switch_to=switch_to, warm_registers=warm_registers)
        public = {k: v for k, v in info.items() if not k.startswith("_")}
        if not ok:
            return web.json_response(
                {"ok": False, "error": "engine_registration_failed", "pack": public, "engine": engine_resp},
                status=502,
            )
        return web.json_response({"ok": True, **public, "registered": True, "engine": engine_resp})

    async def restore_from_pack(slug: str) -> dict | None:
        info = inspect_installed_pack(avatars_root, slug)
        if not info.get("installed"):
            return None
        ok, engine_resp = await _register_with_engine(info, switch_to=True, warm_registers=False)
        return {"ok": ok, "engine": engine_resp} if ok else None

    app.router.add_get("/v1/live/packs/{entity}", get_pack_status)
    app.router.add_post("/v1/live/packs/{entity}/register", register_cached_pack)
    app.router.add_post("/v1/live/upload_pack", upload_pack)

    ctx = {"avatars_root": avatars_root, "restore": restore_from_pack}
    app[PACK_SYNC_KEY] = ctx
    return ctx
