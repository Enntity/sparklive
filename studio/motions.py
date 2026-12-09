# SPDX-License-Identifier: Apache-2.0
"""Unified Standard Motion Catalog, Automatic Idle/Gesture Forger, and Open-Ended Video Orchestrator.

Powers three clean workflows over Glitter's resident FlashHead + LTX-2.5 + Qwen-Image engine:
  1. Automatic background forging of missing standard idles, emotions & gestures (`MotionForgeManager`).
  2. On-demand SSE generation/regeneration/custom authoring for the Avatar Studio builder UX.
  3. High-level entity video composition:
       - Integrated Avatar Video (`render_avatar_video`): Drama 3 + FlashHead speech + LTX-2.5
         zero-freeze `<speak><gesture><speak>` transitions + optional scene staging.
       - Open-Ended Prompted Video (`compose_open_video`): T2V / I2V / FLF2V / multi-reference
         (Qwen-Image keyframe staging -> LTX-2.5) + optional spoken audio (`script`).
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, AsyncIterator, Callable


# Canonical Standard Motion Catalog (plain-English 1-sentence prompts; aligned with Glitter
# `kStandardMotions` in `src/avatar_server.cpp` and `tools/pack_ltx25.py`).
STANDARD_MOTION_CATALOG: list[dict[str, Any]] = [
    {
        "id": "idle-warm",
        "title": "Warm Presence Idle",
        "category": "idle",
        "mood": "warm",
        "tier": "core",
        "one_shot": False,
        "is_base_idle": True,
        "decoupled": False,
        "prompt_key": "std_idle_warm",
        "aliases": ["idle_warm", "idle_breathe", "idle-breathe", "warm", "warm_presence_a", "warm_presence_b"],
        "prompt": "A relaxed natural breathing idle with soft blinks and warm eye contact.",
    },
    {
        "id": "idle-curious",
        "title": "Curious Idle",
        "category": "idle",
        "mood": "curious",
        "tier": "core",
        "one_shot": False,
        "is_base_idle": False,
        "decoupled": False,
        "prompt_key": "std_idle_curious",
        "aliases": ["idle_curious", "curious", "curious_a"],
        "prompt": "An attentive curious expression with a gentle head tilt and soft natural blinks.",
    },
    {
        "id": "idle-think",
        "title": "Thoughtful Idle",
        "category": "idle",
        "mood": "think",
        "tier": "core",
        "one_shot": False,
        "is_base_idle": False,
        "decoupled": False,
        "prompt_key": "std_idle_think",
        "aliases": ["idle_think", "think", "think_a", "ponder"],
        "prompt": "A brief thoughtful pause glancing slightly upward with relaxed natural motion.",
    },
    {
        "id": "idle-smug",
        "title": "Confident Idle",
        "category": "idle",
        "mood": "smug",
        "tier": "extended",
        "one_shot": False,
        "is_base_idle": False,
        "decoupled": False,
        "prompt_key": "std_idle_smug",
        "aliases": ["idle_smug", "smug", "smug_a"],
        "prompt": "A relaxed confident half-smile with calm eye contact and subtle breathing.",
    },
    {
        "id": "idle-fidget",
        "title": "Natural Shift Idle",
        "category": "idle",
        "mood": "fidget",
        "tier": "extended",
        "one_shot": False,
        "is_base_idle": False,
        "decoupled": False,
        "prompt_key": "std_idle_fidget",
        "aliases": ["idle_fidget", "fidget", "fidget_shift"],
        "prompt": "A subtle natural posture shift and relaxed glance before settling back comfortably.",
    },
    {
        "id": "smile",
        "title": "Warm Smile",
        "category": "emotion",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": False,
        "prompt_key": "std_smile",
        "aliases": ["happy"],
        "prompt": "A genuine warm smile slowly blooming with relaxed eyes.",
    },
    {
        "id": "laugh",
        "title": "Natural Laugh",
        "category": "emotion",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_laugh",
        "aliases": ["chuckle", "giggle", "laughs"],
        "prompt": "A light natural joyful laugh with gentle shoulder movement.",
    },
    {
        "id": "nod",
        "title": "Listening Nod",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_nod",
        "aliases": ["nod_a", "nod-a", "yes", "agree", "confirm", "nods"],
        "prompt": "A natural friendly nod of agreement while keeping relaxed eye contact.",
    },
    {
        "id": "head-shake",
        "title": "Gentle Head Shake",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_head_shake",
        "aliases": ["head_shake", "no", "nope", "disagree", "headshake"],
        "prompt": "A gentle natural side-to-side head shake.",
    },
    {
        "id": "wave",
        "title": "Friendly Wave",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_wave",
        "aliases": ["hi", "hello", "greet", "waves"],
        "prompt": "Give a natural friendly wave to the camera.",
    },
    {
        "id": "thumbs-up",
        "title": "Thumbs Up",
        "category": "gesture",
        "mood": "warm",
        "tier": "core",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_thumbs_up",
        "aliases": ["thumbs_up", "thumbsup", "approve"],
        "prompt": "Give a casual enthusiastic thumbs-up with a warm smile.",
    },
    {
        "id": "peace",
        "title": "Peace Sign",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_peace",
        "aliases": ["peace-sign", "peace_sign", "v-sign"],
        "prompt": "Hold up a playful peace sign with a natural smile.",
    },
    {
        "id": "shrug",
        "title": "Casual Shrug",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": True,
        "prompt_key": "std_shrug",
        "aliases": ["shrugs", "dunno"],
        "prompt": "Give a casual natural shrug with relaxed shoulders and an expressive glance.",
    },
    {
        "id": "wink",
        "title": "Playful Wink",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": False,
        "prompt_key": "std_wink",
        "aliases": ["playful-wink", "winks"],
        "prompt": "Give a playful quick wink with a slight natural smile.",
    },
    {
        "id": "eye-roll",
        "title": "Amused Eye Roll",
        "category": "gesture",
        "mood": "warm",
        "tier": "extended",
        "one_shot": True,
        "is_base_idle": False,
        "decoupled": False,
        "prompt_key": "std_eye_roll",
        "aliases": ["eye_roll", "eyeroll", "oh-you"],
        "prompt": "Give a lighthearted amused eye roll with a subtle smirk.",
    },
]

RETURN_HOME_PROMPT_KEY = "std_return_home"
RETURN_HOME_PROMPT_TEXT = (
    "The person naturally relaxes and settles back into their calm resting pose looking at the camera."
)

ASPECT_RATIO_SIZES: dict[str, tuple[int, int]] = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (512, 512),
}

_CATALOG_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in STANDARD_MOTION_CATALOG}
_ALIAS_MAP: dict[str, str] = {}
for _spec in STANDARD_MOTION_CATALOG:
    _ALIAS_MAP[_spec["id"]] = _spec["id"]
    for _al in _spec.get("aliases") or []:
        _ALIAS_MAP[re.sub(r"[^a-z0-9]+", "-", _al.lower()).strip("-")] = _spec["id"]


def canon_motion_id(raw: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", str(raw or "").strip().lower()).strip("-")
    return _ALIAS_MAP.get(clean, clean)


def find_standard_motion(raw: str) -> dict[str, Any] | None:
    return _CATALOG_BY_ID.get(canon_motion_id(raw))


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 120.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Accept": "application/json"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        url, data=data, headers=hdrs, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        try:
            parsed = json.loads(body)
            msg = parsed.get("error") or parsed.get("message") or body
        except Exception:
            msg = body or str(exc)
        raise RuntimeError(f"HTTP {exc.code} from {url}: {msg}") from exc


def _engine_visible_avatar_path(host_path: Path, host_packs_root: Path | None = None) -> str:
    eng_dir = os.environ.get("SPARKLIVE_ENGINE_AVATARS_DIR", "").strip()
    if not eng_dir or host_packs_root is None:
        return str(host_path)
    try:
        rel = host_path.resolve().relative_to(host_packs_root.resolve())
        return str(Path(eng_dir) / rel)
    except Exception:
        return str(host_path)


def _decode_data_uri_or_b64(value: str) -> bytes | None:
    s = str(value or "").strip()
    if not s:
        return None
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    elif len(s) < 256 and Path(s).is_file():
        return Path(s).read_bytes()
    try:
        return base64.b64decode(s)
    except Exception:
        return None


def _encode_data_uri(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _read_image_data_uri(path_or_data: str) -> str:
    s = str(path_or_data or "").strip()
    if s.startswith("data:"):
        return s
    p = Path(s)
    if p.is_file():
        ext = p.suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        return _encode_data_uri(p.read_bytes(), mime)
    return s


def ensure_ltx_prompt(
    glitter_url: str,
    prompt_text_or_key: str,
    *,
    prompt_key_hint: str = "",
    cache_dir: Path | None = None,
) -> str | None:
    """Resolve or hot-encode a prompt for Glitter's resident LTX-2.5.

    Returns a prompt key guaranteed to exist in Glitter's `prompts_` map if resolvable,
    or `None` when a custom free-text prompt needs an external text-encoder/LLooM backend.
    """
    base = glitter_url.rstrip("/")
    try:
        listing = _http_json(f"{base}/v1/live/ltx_prompts", timeout=10.0)
    except Exception:
        return prompt_key_hint or None
    loaded = set(listing.get("prompts") or [])
    if prompt_key_hint and prompt_key_hint in loaded:
        return prompt_key_hint
    raw = str(prompt_text_or_key or "").strip()
    if raw and raw in loaded:
        return raw
    if not raw:
        return str(listing.get("active_prompt") or "") or None

    # Optional on-demand Gemma-4 prompt encoder hook (configured via env for custom free-text prompts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    key_name = prompt_key_hint or f"custom_{digest}"
    if key_name in loaded:
        return key_name

    enc_cmd_tpl = os.environ.get("SPARKLIVE_PROMPT_ENCODER_CMD", "").strip()
    tf_path = os.environ.get("SPARKLIVE_LTX25_TRANSFORMER", "").strip()
    te_path = os.environ.get("SPARKLIVE_LTX25_TEXT_ENCODER", "").strip()
    packer = os.environ.get("SPARKLIVE_LTX25_PACKER", "").strip()
    if not (enc_cmd_tpl or (tf_path and te_path and packer and Path(packer).is_file())):
        return None

    cdir = (cache_dir or Path(tempfile.gettempdir()) / "sparklive-prompt-cache").resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    out_glit = cdir / f"{key_name}.glit"
    if not out_glit.is_file():
        if enc_cmd_tpl:
            cmd = [
                part.format(name=key_name, text=raw, out=str(out_glit))
                for part in enc_cmd_tpl.split()
            ]
        else:
            cmd = [
                os.environ.get("SPARKLIVE_PYTHON", "python3"),
                packer,
                "encode-one",
                "--transformer",
                tf_path,
                "--text-encoder",
                te_path,
                "--name",
                key_name,
                "--text",
                raw,
                "--out",
                str(out_glit),
            ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if proc.returncode != 0 or not out_glit.is_file():
            return None

    try:
        res = _http_json(
            f"{base}/v1/live/ltx_prompts",
            {"prompts_path": str(out_glit), "name": key_name},
            timeout=30.0,
        )
        if res.get("ok"):
            return key_name
    except Exception:
        return None
    return None


@dataclass
class MotionForgeManager:
    """Coordinates automatic missing-motion backfill and on-demand Avatar Studio clip forging."""

    engine_url: str
    packs_root: Path
    banks_dir: Path
    is_live_active: Callable[[], bool] | None = None
    standby_poll_s: float = 0.5
    auto_forge_enabled: bool = field(
        default_factory=lambda: os.environ.get("SPARKLIVE_AUTO_FORGE_MOTIONS", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    auto_forge_tier: str = field(
        default_factory=lambda: os.environ.get("SPARKLIVE_AUTO_FORGE_TIER", "core").strip().lower()
        or "core"
    )
    _tasks: dict[str, asyncio.Task[Any]] = field(default_factory=dict, init=False, repr=False)
    _clip_state: dict[str, dict[str, str]] = field(default_factory=dict, init=False, repr=False)
    _clip_meta: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict, init=False, repr=False)

    def _base(self) -> str:
        return self.engine_url.rstrip("/")

    def _pack_dir(self, slug: str) -> Path:
        return (self.packs_root / f"{slug}-avatar").resolve()

    def _clips_dir(self, slug: str) -> Path:
        return self._pack_dir(slug) / "clips"

    def _update_pack_manifest_clip(self, slug: str, spec: dict[str, Any], mp4_path: Path) -> None:
        pack_dir = self._pack_dir(slug)
        man_path = pack_dir / "manifest.json"
        if not man_path.is_file():
            return
        try:
            meta = json.loads(man_path.read_text(encoding="utf-8"))
        except Exception:
            return
        clips = meta.get("clips")
        if not isinstance(clips, list):
            clips = []
        cid = canon_motion_id(spec["id"])
        rel_video = f"clips/{cid}.mp4"
        entry = {
            "id": cid,
            "title": str(spec.get("title") or cid),
            "category": str(spec.get("category") or "gesture"),
            "mood": str(spec.get("mood") or "warm"),
            "one_shot": bool(spec.get("one_shot", spec.get("category") != "idle")),
            "is_base_idle": bool(spec.get("is_base_idle", cid == "idle-warm")),
            "video": rel_video,
            "bookended": True,
            "prompt": str(spec.get("prompt") or ""),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        clips = [c for c in clips if canon_motion_id(str(c.get("id") or "")) != cid]
        clips.append(entry)
        meta["clips"] = clips
        if meta.get("pack_tier") == "minimal" and clips:
            meta["pack_tier"] = "core"
        man_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def inspect_entity_motions(self, slug: str) -> dict[str, Any]:
        """Return unified Ready / Generating / Missing inventory across Glitter + local Studio clips."""
        glitter_inv: dict[str, Any] = {}
        health: dict[str, Any] = {}
        try:
            health = _http_json(f"{self._base()}/health", timeout=6.0)
        except Exception:
            health = {}
        try:
            glitter_inv = _http_json(f"{self._base()}/v1/live/motion_clips", timeout=8.0)
        except Exception:
            glitter_inv = {}

        caps = health.get("capabilities") or {}
        has_ltx_forge = bool(caps.get("motion_forge") or caps.get("ltx_video"))
        has_wan = bool(caps.get("video_gen")) and not has_ltx_forge

        ready_glitter: dict[str, dict[str, Any]] = {}
        for item in glitter_inv.get("standard") or []:
            if item.get("status") == "ready":
                ready_glitter[canon_motion_id(str(item.get("id") or ""))] = item
        dyn_by_id: dict[str, dict[str, Any]] = {}
        for c in (glitter_inv.get("dynamic") or {}).get("clips") or []:
            cid = canon_motion_id(str(c.get("id") or ""))
            if cid:
                dyn_by_id[cid] = c

        clips_dir = self._clips_dir(slug)
        live_states = self._clip_state.get(slug) or {}
        live_meta = self._clip_meta.get(slug) or {}

        standard_out: list[dict[str, Any]] = []
        missing_all: list[str] = []
        missing_core: list[str] = []
        seen_std: set[str] = set()

        for spec in STANDARD_MOTION_CATALOG:
            cid = spec["id"]
            seen_std.add(cid)
            mp4_file = clips_dir / f"{cid}.mp4"
            has_mp4 = mp4_file.is_file() and mp4_file.stat().st_size > 1024
            g_item = ready_glitter.get(cid)
            d_item = dyn_by_id.get(cid)
            cur_state = live_states.get(cid)
            if cur_state in ("generating", "queued"):
                status = cur_state
            elif g_item or d_item or has_mp4:
                status = "ready"
            else:
                status = "missing"
                missing_all.append(cid)
                if spec.get("tier") == "core":
                    missing_core.append(cid)

            source = "none"
            if d_item:
                source = "dynamic_pack"
            elif g_item:
                source = str(g_item.get("source") or "wander_bank")
            elif has_mp4:
                source = "studio_clip"

            extra = live_meta.get(cid) or {}
            standard_out.append(
                {
                    "id": cid,
                    "title": spec["title"],
                    "category": spec["category"],
                    "mood": spec["mood"],
                    "tier": spec["tier"],
                    "one_shot": spec["one_shot"],
                    "decoupled": spec["decoupled"],
                    "prompt": spec["prompt"],
                    "prompt_key": spec["prompt_key"],
                    "status": status,
                    "source": source,
                    "preview_url": f"/v1/studio/clip/{slug}/{cid}.mp4" if has_mp4 else None,
                    "duration_s": (d_item or {}).get("duration_s") or extra.get("duration_s"),
                    "bookend_psnr_db": extra.get("bookend_psnr_db"),
                }
            )

        # Include any user/entity-authored custom clips not in the standard catalog
        custom_out: list[dict[str, Any]] = []
        custom_ids: set[str] = set()
        for cid, d_item in dyn_by_id.items():
            if cid not in seen_std:
                custom_ids.add(cid)
        if clips_dir.is_dir():
            for mp4 in sorted(clips_dir.glob("*.mp4")):
                cid = canon_motion_id(mp4.stem)
                if cid and cid not in seen_std:
                    custom_ids.add(cid)
        for cid in sorted(custom_ids):
            d_item = dyn_by_id.get(cid)
            mp4_file = clips_dir / f"{cid}.mp4"
            has_mp4 = mp4_file.is_file()
            custom_out.append(
                {
                    "id": cid,
                    "title": cid.replace("-", " ").title(),
                    "category": str((d_item or {}).get("category") or "gesture"),
                    "mood": str((d_item or {}).get("mood") or "warm"),
                    "one_shot": bool((d_item or {}).get("one_shot", True)),
                    "prompt": str((d_item or {}).get("prompt") or ""),
                    "status": live_states.get(cid) or "ready",
                    "source": "dynamic_pack" if d_item else "studio_clip",
                    "preview_url": f"/v1/studio/clip/{slug}/{cid}.mp4" if has_mp4 else None,
                    "duration_s": (d_item or {}).get("duration_s"),
                }
            )

        task = self._tasks.get(slug)
        return {
            "ok": True,
            "entity": slug,
            "engine": "ltx25" if has_ltx_forge else ("wan_motion" if has_wan else "none"),
            "motion_forge": has_ltx_forge,
            "video_gen": bool(caps.get("video_gen")),
            "auto_forge_enabled": self.auto_forge_enabled,
            "auto_forging": bool(task is not None and not task.done()),
            "live_active": bool(self.is_live_active()) if self.is_live_active else False,
            "standard": standard_out,
            "custom": custom_out,
            "missing_ids": missing_all,
            "missing_core_ids": missing_core,
        }

    def forge_single_motion_sync(
        self,
        slug: str,
        spec: dict[str, Any],
        *,
        seed: int = 0,
        engine: str = "auto",
        enqueue: bool = False,
        wan_pack_path: str = "",
    ) -> dict[str, Any]:
        """Synchronously forge one idle/emotion/gesture clip via resident LTX-2.5 (or Wan fallback)."""
        cid = canon_motion_id(str(spec.get("id") or ""))
        if not cid:
            raise ValueError("motion clip id is required")
        category = str(spec.get("category") or "gesture")
        mood = str(spec.get("mood") or "warm")
        one_shot = bool(spec.get("one_shot", category != "idle"))
        decoupled = bool(spec.get("decoupled", category == "gesture"))
        prompt_text = str(spec.get("prompt") or "")
        prompt_key_hint = str(spec.get("prompt_key") or "")
        eff_seed = int(seed) if int(seed or 0) > 0 else random.SystemRandom().randint(1, 2_147_483_646)

        clips_dir = self._clips_dir(slug)
        clips_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = clips_dir / f"{cid}.mp4"
        home_png = self._pack_dir(slug) / "identity" / "home.png"

        health = _http_json(f"{self._base()}/health", timeout=8.0)
        caps = health.get("capabilities") or {}
        use_ltx = (engine == "ltx25") or (engine == "auto" and bool(caps.get("motion_forge") or caps.get("ltx_video")))

        if use_ltx:
            resolved_key = ensure_ltx_prompt(
                self._base(),
                prompt_text,
                prompt_key_hint=prompt_key_hint,
                cache_dir=self.packs_root / ".prompt_cache",
            )
            payload: dict[str, Any] = {
                "id": cid,
                "gesture": cid,
                "category": category,
                "mood": mood,
                "one_shot": one_shot,
                "decoupled_return": decoupled,
                "bookend_home": True,
                "seed": eff_seed,
                "enqueue": enqueue,
                "export_mp4_path": _engine_visible_avatar_path(out_mp4, self.packs_root),
            }
            if resolved_key:
                payload["prompt"] = resolved_key
            elif prompt_key_hint:
                payload["prompt"] = prompt_key_hint
            if decoupled:
                ret_key = ensure_ltx_prompt(
                    self._base(), RETURN_HOME_PROMPT_TEXT, prompt_key_hint=RETURN_HOME_PROMPT_KEY
                )
                if ret_key:
                    payload["return_prompt"] = ret_key
            if home_png.is_file():
                payload["image_path"] = _engine_visible_avatar_path(home_png, self.packs_root)
            # If Glitter runs in a container with different filesystem view, request inline MP4 too
            if os.environ.get("SPARKLIVE_ENGINE_AVATARS_DIR"):
                payload["return_b64_mp4"] = True

            res = _http_json(f"{self._base()}/v1/live/forge_gesture", payload, timeout=300.0)
            if not out_mp4.is_file() and res.get("b64_mp4"):
                out_mp4.write_bytes(base64.b64decode(res["b64_mp4"]))
            if out_mp4.is_file():
                self._update_pack_manifest_clip(slug, {**spec, "id": cid}, out_mp4)
            meta = {
                "ok": True,
                "id": cid,
                "title": str(spec.get("title") or cid),
                "category": category,
                "mood": mood,
                "one_shot": one_shot,
                "engine": "ltx25",
                "duration_s": res.get("duration_s"),
                "frames": res.get("total_frames"),
                "bookend_psnr_db": res.get("bookend_psnr_db"),
                "disk_path": res.get("disk_path", ""),
                "mp4_path": str(out_mp4) if out_mp4.is_file() else str(res.get("mp4_path") or ""),
                "url": f"/v1/studio/clip/{slug}/{cid}.mp4" if out_mp4.is_file() else None,
                "bytes": out_mp4.stat().st_size if out_mp4.is_file() else int(res.get("mp4_bytes") or 0),
            }
            self._clip_meta.setdefault(slug, {})[cid] = meta
            return meta

        # Fallback: on-demand Wan2.2 motion Sparkle
        if not home_png.is_file():
            raise RuntimeError(f"home.png not found for '{slug}' and LTX-2.5 motion forge is not resident")
        loaded_by_us = False
        loaded_id = 0
        if not caps.get("video_gen"):
            pack = wan_pack_path or os.environ.get("SPARKLIVE_WAN_PACK", "")
            if not pack:
                raise RuntimeError("Neither resident LTX-2.5 nor wan_motion Sparkle is available.")
            lres = _http_json(f"{self._base()}/v1/sparkles/load", {"pack_path": pack}, timeout=180.0)
            loaded_by_us = True
            loaded_id = int(lres.get("id", 0))
        try:
            eng_img = _engine_visible_avatar_path(home_png, self.packs_root)
            eng_out = _engine_visible_avatar_path(out_mp4, self.packs_root)
            res = _http_json(
                f"{self._base()}/v1/videos/generations",
                {
                    "engine": "wan_motion",
                    "image_path": eng_img,
                    "first_frame_path": eng_img,
                    "last_frame_path": eng_img,
                    "output_path": eng_out,
                    "prompt": prompt_text or f"Natural {cid.replace('-', ' ')} animation returning to rest pose.",
                    "fps": 25,
                    "duration_secs": 5,
                    "size": 720,
                    "seed": eff_seed,
                },
                timeout=600.0,
            )
            if not out_mp4.is_file() and res.get("b64_mp4"):
                out_mp4.write_bytes(base64.b64decode(res["b64_mp4"]))
            if out_mp4.is_file():
                self._update_pack_manifest_clip(slug, {**spec, "id": cid}, out_mp4)
            meta = {
                "ok": out_mp4.is_file(),
                "id": cid,
                "title": str(spec.get("title") or cid),
                "category": category,
                "mood": mood,
                "one_shot": one_shot,
                "engine": "wan_motion",
                "duration_s": 5.0,
                "mp4_path": str(out_mp4) if out_mp4.is_file() else "",
                "url": f"/v1/studio/clip/{slug}/{cid}.mp4" if out_mp4.is_file() else None,
                "bytes": out_mp4.stat().st_size if out_mp4.is_file() else 0,
            }
            self._clip_meta.setdefault(slug, {})[cid] = meta
            return meta
        finally:
            if loaded_by_us and loaded_id > 0:
                try:
                    _http_json(f"{self._base()}/v1/sparkles/unload", {"id": loaded_id}, timeout=30.0)
                except Exception:
                    pass

    def _select_specs(
        self,
        slug: str,
        *,
        tier: str = "core",
        clip_ids: list[str] | None = None,
        custom_clips: list[dict[str, Any]] | None = None,
        only_missing: bool = False,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        inv = self.inspect_entity_motions(slug)
        ready_set = {
            item["id"] for item in (inv.get("standard") or []) + (inv.get("custom") or []) if item["status"] == "ready"
        }
        specs: list[dict[str, Any]] = []
        if clip_ids:
            for raw in clip_ids:
                std = find_standard_motion(raw)
                if std is not None:
                    specs.append(dict(std))
                else:
                    cid = canon_motion_id(raw)
                    if cid:
                        specs.append(
                            {
                                "id": cid,
                                "title": cid.replace("-", " ").title(),
                                "category": "idle" if cid.startswith("idle-") else "gesture",
                                "mood": "warm",
                                "one_shot": not cid.startswith("idle-"),
                                "decoupled": not cid.startswith("idle-"),
                                "prompt": f"Give a natural {cid.replace('-', ' ')}.",
                            }
                        )
        elif not custom_clips:
            for std in STANDARD_MOTION_CATALOG:
                if tier == "core" and std.get("tier") != "core":
                    continue
                specs.append(dict(std))
        for cc in custom_clips or []:
            cid = canon_motion_id(str(cc.get("id") or cc.get("name") or cc.get("title") or ""))
            if not cid:
                continue
            cat = str(cc.get("category") or ("idle" if cid.startswith("idle-") else "gesture"))
            specs.append(
                {
                    "id": cid,
                    "title": str(cc.get("title") or cid.replace("-", " ").title()),
                    "category": cat,
                    "mood": str(cc.get("mood") or "warm"),
                    "one_shot": bool(cc.get("one_shot", cat != "idle")),
                    "decoupled": bool(cc.get("decoupled", cat == "gesture")),
                    "prompt": str(cc.get("prompt") or f"Give a natural {cid.replace('-', ' ')}."),
                }
            )
        if only_missing and not force:
            specs = [s for s in specs if canon_motion_id(s["id"]) not in ready_set]
        return specs

    def _is_standby_sync(self, *, require_zero_viewers: bool = True) -> bool:
        if require_zero_viewers and self.is_live_active is not None:
            try:
                if self.is_live_active():
                    return False
            except Exception:
                return False
        try:
            h = _http_json(f"{self._base()}/health", timeout=4.0)
        except Exception:
            return not (require_zero_viewers and self.is_live_active is not None and self.is_live_active())
        if h.get("state") == "speaking":
            return False
        if require_zero_viewers:
            if bool(h.get("video_active")):
                return False
            if int(h.get("webrtc_peers") or 0) > 0 or int(h.get("ws_viewers") or 0) > 0:
                return False
        return True

    async def _wait_for_standby_gpu(self, *, require_zero_viewers: bool = True) -> None:
        """Pause before forging whenever live speech or (for background jobs) any live viewer is active."""
        loop = asyncio.get_running_loop()
        poll_s = max(0.02, float(self.standby_poll_s or 0.5))
        max_iters = None if require_zero_viewers else 120
        iters = 0
        while max_iters is None or iters < max_iters:
            ready = await loop.run_in_executor(
                None, lambda: self._is_standby_sync(require_zero_viewers=require_zero_viewers)
            )
            if ready:
                return
            iters += 1
            await asyncio.sleep(poll_s)

    async def ensure_standard_motions(
        self,
        slug: str,
        *,
        tier: str | None = None,
        clip_ids: list[str] | None = None,
        only_missing: bool = True,
        background: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Automatically forge any missing standard idles & gestures for `slug`.

        Background jobs (`background=True`) strictly wait for standby (zero active viewers and idle
        speech) before every single clip so live interactive calls experience zero contention.
        """
        eff_tier = (tier or self.auto_forge_tier or "core").lower()
        loop = asyncio.get_running_loop()
        specs = await loop.run_in_executor(
            None,
            lambda: self._select_specs(slug, tier=eff_tier, clip_ids=clip_ids, only_missing=only_missing, force=force),
        )
        if not specs:
            return {"ok": True, "entity": slug, "queued": [], "already_complete": True}

        existing = self._tasks.get(slug)
        if background and existing is not None and not existing.done():
            return {
                "ok": True,
                "entity": slug,
                "queued": [s["id"] for s in specs],
                "already_running": True,
            }

        for s in specs:
            self._clip_state.setdefault(slug, {})[s["id"]] = "queued"

        async def _worker() -> dict[str, Any]:
            forged: list[dict[str, Any]] = []
            errors: list[dict[str, str]] = []
            for spec in specs:
                cid = spec["id"]
                await self._wait_for_standby_gpu(require_zero_viewers=background)
                self._clip_state.setdefault(slug, {})[cid] = "generating"
                try:
                    res = await loop.run_in_executor(
                        None, lambda sp=spec: self.forge_single_motion_sync(slug, sp)
                    )
                    self._clip_state.setdefault(slug, {})[cid] = "ready"
                    forged.append(res)
                except Exception as exc:
                    self._clip_state.setdefault(slug, {})[cid] = "missing"
                    errors.append({"id": cid, "error": str(exc)})
            return {"ok": len(errors) == 0, "entity": slug, "forged": forged, "errors": errors}

        if background:
            task = asyncio.create_task(_worker(), name=f"sparklive-auto-forge-{slug}")
            self._tasks[slug] = task
            return {
                "ok": True,
                "entity": slug,
                "background": True,
                "queued": [s["id"] for s in specs],
            }
        return await _worker()

    async def stream_generate_motions(
        self,
        slug: str,
        *,
        tier: str = "core",
        clip_ids: list[str] | None = None,
        custom_clips: list[dict[str, Any]] | None = None,
        only_missing: bool = False,
        force: bool = False,
        seed: int = 0,
        engine: str = "auto",
        wan_pack_path: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """Async generator yielding live SSE progress events for Avatar Studio UX."""
        loop = asyncio.get_running_loop()
        specs = await loop.run_in_executor(
            None,
            lambda: self._select_specs(
                slug,
                tier=tier,
                clip_ids=clip_ids,
                custom_clips=custom_clips,
                only_missing=only_missing,
                force=force,
            ),
        )
        yield {"type": "start", "entity": slug, "total": len(specs), "clips": [s["id"] for s in specs]}
        done_urls: dict[str, str] = {}
        for idx, spec in enumerate(specs):
            cid = spec["id"]
            self._clip_state.setdefault(slug, {})[cid] = "generating"
            yield {
                "type": "clip_start",
                "id": cid,
                "title": spec["title"],
                "category": spec["category"],
                "mood": spec["mood"],
                "index": idx,
                "total": len(specs),
            }
            t0 = time.monotonic()
            try:
                res = await loop.run_in_executor(
                    None,
                    lambda sp=spec: self.forge_single_motion_sync(
                        slug,
                        sp,
                        seed=seed,
                        engine=engine,
                        wan_pack_path=wan_pack_path,
                    ),
                )
                self._clip_state.setdefault(slug, {})[cid] = "ready"
                if res.get("url"):
                    done_urls[cid] = str(res["url"])
                yield {
                    "type": "clip_done",
                    "id": cid,
                    "title": spec["title"],
                    "category": spec["category"],
                    "mood": spec["mood"],
                    "index": idx,
                    "total": len(specs),
                    "ok": bool(res.get("ok")),
                    "engine": res.get("engine"),
                    "url": res.get("url"),
                    "bytes": res.get("bytes", 0),
                    "duration_s": res.get("duration_s"),
                    "bookend_psnr_db": res.get("bookend_psnr_db"),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                }
            except Exception as exc:
                self._clip_state.setdefault(slug, {})[cid] = "missing"
                yield {
                    "type": "clip_done",
                    "id": cid,
                    "title": spec["title"],
                    "category": spec["category"],
                    "mood": spec["mood"],
                    "index": idx,
                    "total": len(specs),
                    "ok": False,
                    "error": str(exc),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                }
        yield {"type": "done", "ok": True, "entity": slug, "clips": done_urls}

    def close(self) -> None:
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        self._tasks.clear()


def render_avatar_video_sync(
    glitter_url: str,
    body: dict[str, Any],
    *,
    packs_root: Path | None = None,
) -> dict[str, Any]:
    """High-level Integrated Avatar Video renderer (FlashHead speech + LTX-2.5 gestures + optional scene)."""
    base = glitter_url.rstrip("/")
    payload = dict(body)
    scene_img_b64 = str(payload.pop("scene_image_b64", "") or "").strip()
    temp_files: list[Path] = []
    try:
        if scene_img_b64 and not payload.get("scene_image_path"):
            raw = _decode_data_uri_or_b64(scene_img_b64)
            if raw:
                assets_dir = os.environ.get("SPARKLIVE_ASSETS_DIR", "").strip()
                shared_dir = (Path(assets_dir) / "scene_cache") if assets_dir else None
                if shared_dir is not None and shared_dir.is_dir():
                    tf_dir = shared_dir
                else:
                    tf_dir = Path(tempfile.gettempdir())
                tf = tf_dir / f".tmp_av_scene_{os.getpid()}_{random.randint(1, 999999)}.png"
                tf.write_bytes(raw)
                temp_files.append(tf)
                payload["scene_image_path"] = str(tf)

        # Resolve named scene (`home`, etc.) to cached studio scene image if present
        scene_name = str(payload.get("scene") or "").strip()
        ent = str(payload.get("entity") or "").strip()
        if scene_name and scene_name != "studio" and not payload.get("scene_image_path") and not payload.get("scene_prompt"):
            if packs_root and ent:
                for ext in (".png", ".jpg", ".jpeg"):
                    cand = packs_root / f"{ent}-avatar" / "scenes" / f"{scene_name}{ext}"
                    if cand.is_file():
                        payload["scene_image_path"] = _engine_visible_avatar_path(cand, packs_root)
                        break
            if not payload.get("scene_image_path"):
                if scene_name.lower() == "home":
                    payload["scene_prompt"] = (
                        "The same person relaxed in their cozy personal home space with warm ambient lighting, "
                        "natural candid framing looking toward the camera."
                    )
                else:
                    payload["scene_prompt"] = scene_name

        # Wait politely if a live voice-call utterance (e.g. speakBeforeTools filler) is finishing.
        for attempt in range(45):
            try:
                return _http_json(f"{base}/v1/live/render_avatar_video", payload, timeout=600.0)
            except RuntimeError as exc:
                if "HTTP 503" in str(exc) and "Live speech" in str(exc) and attempt < 44:
                    time.sleep(0.35)
                    continue
                raise
    finally:
        for tf in temp_files:
            try:
                tf.unlink(missing_ok=True)
            except Exception:
                pass


def compose_open_video_sync(
    glitter_url: str,
    body: dict[str, Any],
    *,
    packs_root: Path | None = None,
) -> dict[str, Any]:
    """High-level Open-Ended Prompted Video composer (full-body, vlog, surreal, home, FLF2V, A2V).

    Pipeline:
      1. Resolve aspect_ratio -> (width, height) cleanly if explicit dimensions not supplied.
      2. If `references` are provided without `first_frame`: compose a reference-consistent keyframe
         via Glitter `qwen_image` (`/v1/images/edits` multi-ref) first so identity/outfit/home stick!
      3. If `script` is provided without `audio`/`wav_path`: synthesize entity voice via Glitter Drama 3.
      4. Route video synthesis cleanly:
           - If `SPARKLIVE_LLOOM_VIDEO_URL` is configured and prompt is free-text -> LLooM native LTX-2.5
             (full Gemma-4-12B live text encoding + arbitrary aspect ratio + audio-to-video / FLF2V!).
           - Otherwise -> Glitter resident LTX-2.5 (`/v1/videos/generations`), hot-encoding the prompt
             first when a local prompt encoder is configured!
    """
    base = glitter_url.rstrip("/")
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")

    aspect = str(body.get("aspect_ratio") or body.get("aspectRatio") or "").strip()
    w = int(body.get("width") or 0)
    h = int(body.get("height") or 0)
    if (w <= 0 or h <= 0) and aspect in ASPECT_RATIO_SIZES:
        w, h = ASPECT_RATIO_SIZES[aspect]
    if w <= 0 or h <= 0:
        w, h = 512, 512

    duration = float(body.get("duration") or body.get("duration_secs") or 4.0)
    seed = int(body.get("seed") or random.SystemRandom().randint(1, 2_147_483_646))
    entity = str(body.get("entity") or "").strip()
    script = str(body.get("script") or "").strip()
    references = [str(r) for r in (body.get("references") or []) if str(r or "").strip()]
    first_frame = str(body.get("first_frame") or body.get("firstFrame") or body.get("image") or "").strip()
    last_frame = str(body.get("last_frame") or body.get("lastFrame") or "").strip()
    response_format = str(body.get("response_format") or "b64_json")

    keyframe_data_uri = ""
    # Stage 1: Compose opening keyframe via Glitter Qwen-Image whenever first_frame is omitted:
    #   - With references -> /v1/images/edits (multi-reference identity/scene fusion)
    #   - Pure text-to-video (no references, local Glitter path) -> /v1/images/generations
    #     so Qwen3-VL-8B paints the exact arbitrary scene before LTX-2.5 animates it!
    lloom_url = os.environ.get("SPARKLIVE_LLOOM_VIDEO_URL", "").strip().rstrip("/")
    if not first_frame and references:
        imgs_b64 = []
        for ref in references[:4]:
            raw = _decode_data_uri_or_b64(ref)
            if raw:
                imgs_b64.append(base64.b64encode(raw).decode("ascii"))
        if imgs_b64:
            try:
                edit_body: dict[str, Any] = {
                    "prompt": prompt,
                    "width": w,
                    "height": h,
                    "seed": seed,
                    "response_format": "b64_json",
                }
                if len(imgs_b64) == 1:
                    edit_body["image_b64"] = imgs_b64[0]
                else:
                    edit_body["images_b64"] = imgs_b64
                edit_res = _http_json(
                    f"{base}/v1/images/edits",
                    edit_body,
                    timeout=240.0,
                )
                item0 = (edit_res.get("data") or [{}])[0]
                if item0.get("b64_json"):
                    keyframe_data_uri = _encode_data_uri(base64.b64decode(item0["b64_json"]), "image/png")
                    first_frame = keyframe_data_uri
            except Exception:
                # Fall back to passing the first reference directly if Qwen-Image edit isn't loaded
                first_frame = _read_image_data_uri(references[0])
    elif not first_frame and not lloom_url:
        # Pure T2V: when Glitter has a native Gemma-4 LTX-2.5 prompt encoder, skip Qwen-Image
        # static keyframe staging (saves ~8s AND lets LTX-2.5 generate dynamic full-motion T2V
        # instead of pinning frame 0 to a still painting!). Only fall back to Qwen-Image when
        # no local prompt encoder is loaded.
        has_native_ltx_enc = False
        try:
            health_res = _http_json(f"{base}/health", None, timeout=3.0)
            has_native_ltx_enc = bool((health_res.get("capabilities") or {}).get("ltx_prompt_encoder"))
        except Exception:
            has_native_ltx_enc = False
        if not has_native_ltx_enc:
            try:
                gen_res = _http_json(
                    f"{base}/v1/images/generations",
                    {
                        "prompt": prompt,
                        "width": w,
                        "height": h,
                        "seed": seed,
                        "response_format": "b64_json",
                    },
                    timeout=240.0,
                )
                item0 = (gen_res.get("data") or [{}])[0]
                if item0.get("b64_json"):
                    keyframe_data_uri = _encode_data_uri(base64.b64decode(item0["b64_json"]), "image/png")
                    first_frame = keyframe_data_uri
            except Exception:
                pass

    # Optional LLooM native LTX-2.5 path for full free-text open-ended video (with live Gemma-4-12B)
    lloom_model = os.environ.get("SPARKLIVE_LLOOM_VIDEO_MODEL", "Lightricks/LTX-2.5-Distilled").strip()
    lloom_key = os.environ.get("SPARKLIVE_LLOOM_API_KEY") or os.environ.get("LLOOM_API_KEY") or ""
    if lloom_url:
        audio_uri = ""
        if script:
            tts_req = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({"input": script, "voice": entity or "default"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(tts_req, timeout=120.0) as resp:
                wav_raw = resp.read()
            if wav_raw:
                audio_uri = _encode_data_uri(wav_raw, "audio/wav")

        lv_body: dict[str, Any] = {
            "model": lloom_model,
            "prompt": prompt,
            "width": w,
            "height": h,
            "duration": duration,
            "seed": seed,
            "response_format": "b64_json",
        }
        if first_frame:
            lv_body["image"] = _read_image_data_uri(first_frame)
        if last_frame:
            lv_body["last_frame"] = _read_image_data_uri(last_frame)
        if audio_uri:
            lv_body["audio"] = audio_uri
            lv_body["workflow"] = "audio-to-video"
        hdrs = {"Authorization": f"Bearer {lloom_key}"} if lloom_key else {}
        lres = _http_json(f"{lloom_url}/v1/videos/generations", lv_body, timeout=900.0, headers=hdrs)
        lres.setdefault("ok", True)
        lres.setdefault("engine", "lloom-ltx25")
        if keyframe_data_uri:
            lres["staged_keyframe"] = True
        return lres

    # Local Glitter LTX-2.5 path (hot-inject free-text prompt if encoder configured)
    ltx_key = ensure_ltx_prompt(
        base,
        prompt,
        prompt_key_hint=str(body.get("ltx_prompt") or ""),
        cache_dir=(packs_root / ".prompt_cache") if packs_root else None,
    )
    gv_body: dict[str, Any] = {
        "prompt": prompt,
        "duration": duration,
        "width": w,
        "height": h,
        "seed": seed,
        "response_format": response_format,
    }
    if ltx_key:
        gv_body["ltx_prompt"] = ltx_key
    if entity:
        gv_body["entity"] = entity
    if script:
        gv_body["script"] = script
    if first_frame:
        gv_body["image"] = _read_image_data_uri(first_frame)
    elif references:
        gv_body["references"] = [_read_image_data_uri(r) for r in references[:4]]
    if last_frame:
        gv_body["last_frame"] = _read_image_data_uri(last_frame)
    if body.get("output_path"):
        gv_body["output_path"] = str(body["output_path"])

    res = _http_json(f"{base}/v1/videos/generations", gv_body, timeout=600.0)
    if keyframe_data_uri:
        res["staged_keyframe"] = True
    return res
