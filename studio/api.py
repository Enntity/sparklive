# SPDX-License-Identifier: Apache-2.0
"""HTTP routes for Avatar Studio (`/studio` and `/v1/studio/*`) mounted on the SparkLive gateway."""

from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
import tempfile

from aiohttp import web

from .builder import (
    DEFAULT_VOICE_SEED_TEXT,
    build_avatar_pack,
    generate_portrait,
    list_studio_avatars,
    mint_expressive_voice_registers,
    roll_voice_seed,
    slugify_avatar,
)


def _decode_b64_payload(val: str) -> bytes:
    clean = str(val or "").strip()
    if clean.startswith("data:") and "," in clean:
        clean = clean.split(",", 1)[1]
    return base64.b64decode(clean)


def mount_studio_routes(
    app: web.Application,
    *,
    engine_url: str,
    web_root: Path,
    packs_root: Path | None = None,
    banks_dir: Path | None = None,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    eff_packs = Path(packs_root or os.environ.get("SPARKLIVE_PACKS_DIR") or (repo_root / "avatars")).resolve()
    eff_banks = Path(banks_dir or os.environ.get("SPARKLIVE_BANKS_DIR") or (repo_root / "banks")).resolve()
    eff_packs.mkdir(parents=True, exist_ok=True)
    eff_banks.mkdir(parents=True, exist_ok=True)

    async def studio_ui(_req: web.Request) -> web.StreamResponse:
        studio_html = web_root / "studio.html"
        target = studio_html if studio_html.is_file() else (web_root / "index.html")
        return web.FileResponse(target, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})

    async def list_avatars(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "avatars": list_studio_avatars(eff_packs, eff_banks)})

    async def api_generate_portrait(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return web.json_response({"ok": False, "error": "prompt is required"}, status=400)
        flux2_pack = str(body.get("flux2_pack") or os.environ.get("SPARKLIVE_FLUX2_PACK", ""))
        loop = asyncio.get_running_loop()
        with tempfile.TemporaryDirectory(prefix="sparklive-portrait-") as td:
            out_png = Path(td) / "preview.png"
            try:
                res = await loop.run_in_executor(
                    None,
                    lambda: generate_portrait(engine_url, prompt, out_png, flux2_pack_path=flux2_pack),
                )
                img_b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
                return web.json_response({"ok": True, "image_b64": img_b64, "bytes": res["bytes"], "source": res["source"]})
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_roll_voice(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            body = {}
        seed_text = str(body.get("text") or DEFAULT_VOICE_SEED_TEXT).strip()
        loop = asyncio.get_running_loop()
        with tempfile.TemporaryDirectory(prefix="sparklive-voice-") as td:
            out_wav = Path(td) / "seed.wav"
            try:
                res = await loop.run_in_executor(
                    None,
                    lambda: roll_voice_seed(engine_url, out_wav, seed_text=seed_text),
                )
                wav_b64 = base64.b64encode(out_wav.read_bytes()).decode("ascii")
                return web.json_response(
                    {
                        "ok": True,
                        "wav_b64": wav_b64,
                        "text": res["text"],
                        "duration_s": res["duration_s"],
                        "rms_db": res["rms_db"],
                        **({"voice_codes": res["codes"]} if res.get("codes") else {}),
                    }
                )
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_build(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        name = str(body.get("name") or "").strip()
        if not name:
            return web.json_response({"ok": False, "error": "name is required"}, status=400)
        portrait_bytes = _decode_b64_payload(body["portrait_b64"]) if body.get("portrait_b64") else None
        voice_wav_bytes = _decode_b64_payload(body["voice_wav_b64"]) if body.get("voice_wav_b64") else None
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                None,
                lambda: build_avatar_pack(
                    name=name,
                    packs_root=eff_packs,
                    banks_dir=eff_banks,
                    glitter_url=engine_url,
                    portrait_bytes=portrait_bytes,
                    portrait_prompt=str(body.get("portrait_prompt") or ""),
                    voice_wav_bytes=voice_wav_bytes,
                    voice_ref_text=str(body.get("voice_ref_text") or ""),
                    voice_codes=body.get("voice_codes") if isinstance(body.get("voice_codes"), list) else None,
                    flux2_pack_path=str(body.get("flux2_pack") or ""),
                    wan_pack_path=str(body.get("wan_pack") or ""),
                    mint_registers=bool(body.get("mint_registers", True)),
                    generate_motion=bool(body.get("generate_motion", False)),
                    compile_bank=bool(body.get("compile_bank", True)),
                    register_live=bool(body.get("register_live", True)),
                    activate=bool(body.get("activate", True)),
                ),
            )
            return web.json_response({"ok": True, "avatar": res.__dict__})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def api_mint_voices(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        slug = slugify_avatar(str(body.get("entity") or body.get("slug") or ""))
        if not slug:
            return web.json_response({"ok": False, "error": "entity slug is required"}, status=400)
        pack_dir = eff_packs / f"{slug}-avatar"
        seed_wav = pack_dir / "voice" / "reference.wav"
        if not seed_wav.is_file():
            return web.json_response({"ok": False, "error": f"seed voice not found for '{slug}'"}, status=404)
        seed_text = str(body.get("ref_text") or DEFAULT_VOICE_SEED_TEXT)
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                None,
                lambda: mint_expressive_voice_registers(
                    engine_url, slug, seed_wav, seed_text, pack_dir / "voice" / "registers"
                ),
            )
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    app.router.add_get("/studio", studio_ui)
    app.router.add_get("/v1/studio/avatars", list_avatars)
    app.router.add_post("/v1/studio/generate-portrait", api_generate_portrait)
    app.router.add_post("/v1/studio/roll-voice", api_roll_voice)
    app.router.add_post("/v1/studio/build", api_build)
    app.router.add_post("/v1/studio/mint-voices", api_mint_voices)
