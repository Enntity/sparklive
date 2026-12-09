# SPDX-License-Identifier: Apache-2.0
"""Integration tests for Voice-Call Bridge, Bot Adapters, Avatar Studio, Python SDK, and MCP Server."""

import asyncio
import base64
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from bridge.adapters import OpenAISSEAdapter
from bridge.call_session import EnergyVAD, mount_bridge_routes, pcm16k_to_wav
from studio.api import mount_studio_routes
from studio.builder import validate_avatar_request, slugify_avatar


def make_sine_pcm16k(freq_hz: float, dur_s: float, amp: float = 0.25) -> bytes:
    n = int(16000 * dur_s)
    vals = [int(max(-32767, min(32767, amp * 32767 * math.sin(2 * math.pi * freq_hz * i / 16000.0)))) for i in range(n)]
    return struct.pack(f"<{n}h", *vals)


def make_silence_pcm16k(dur_s: float) -> bytes:
    return b"\x00\x00" * int(16000 * dur_s)


def make_tiny_png() -> bytes:
    # Minimal 1x1 RGB PNG
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )


class VadAndStudioUnitTests(unittest.TestCase):
    def test_energy_vad_detects_speech_onset_and_utterance_end(self):
        vad = EnergyVAD(rms_threshold=300.0, onset_frames=3, hangover_frames=5, pre_roll_frames=2)
        ev1 = vad.push_pcm(make_silence_pcm16k(0.2))
        self.assertEqual(ev1, [])
        ev2 = vad.push_pcm(make_sine_pcm16k(220.0, 0.25, amp=0.2))
        self.assertTrue(any(k == "speech_start" for k, _ in ev2))
        ev3 = vad.push_pcm(make_silence_pcm16k(0.2))
        utts = [d for k, d in ev3 if k == "utterance"]
        self.assertEqual(len(utts), 1)
        self.assertGreater(len(utts[0]), 4000)

    def test_studio_validation_enforces_adult_only_and_clean_slugs(self):
        self.assertEqual(slugify_avatar("  Nova Prime! "), "nova-prime")
        self.assertEqual(validate_avatar_request("Nova", portrait_prompt="Warm friendly adult in studio"), [])
        self.assertTrue(validate_avatar_request("admin"))
        self.assertTrue(validate_avatar_request("Nova", portrait_prompt="A 12 year old kid smiling"))


class BridgeAndStudioHttpTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory(prefix="sparklive-test-")
        self.tmp_path = Path(self._tmp.name)
        self.spoken_calls: list[dict] = []
        self.direct_calls: list[dict] = []
        self.registered_calls: list[dict] = []
        self.barge_count = 0

        # Dedicated mock Glitter server started before gateway app is frozen
        mock_app = web.Application()

        async def mock_health(_req):
            return web.json_response({"ok": True, "entity": "nova", "capabilities": {"tts": True, "stt": True, "image_gen": True}})

        async def mock_speak(req):
            body = await req.json()
            self.spoken_calls.append(body)
            return web.json_response({"ok": True})

        async def mock_direct(req):
            body = await req.json()
            self.direct_calls.append(body)
            return web.json_response({"ok": True})

        async def mock_barge(_req):
            self.barge_count += 1
            return web.json_response({"ok": True})

        async def mock_encode_anchor(req):
            raw = await req.read()
            if len(raw) != 512 * 512 * 3:
                return web.json_response({"ok": False, "error": f"bad rgb size {len(raw)}"}, status=400)
            lat = bytes(128 * 5 * 16 * 16 * 2)
            return web.json_response(
                {
                    "ok": True,
                    "shape": [128, 5, 16, 16],
                    "dtype": "BF16",
                    "encode_ms": 3.8,
                    "bytes": len(lat),
                    "latent_b64": base64.b64encode(lat).decode("ascii"),
                }
            )

        async def mock_register(req):
            body = await req.json()
            self.registered_calls.append(body)
            return web.json_response({"ok": True, "entity": body.get("entity")})

        async def mock_warm_regs(req):
            body = await req.json()
            return web.json_response({"ok": True, "entity": body.get("entity"), "warmed": 7})

        async def mock_stt(_req):
            return web.json_response(
                {
                    "ok": True,
                    "text": "Hey there, how is the build looking?",
                    "prosody": {
                        "rms_db": -22.0,
                        "brightness_db": -5.5,
                        "f0_median_hz": 140.0,
                        "f0_range_st": 8.5,
                        "f0_end_rise_st": 4.2,
                        "voicing_pct": 85.0,
                        "active_secs": 1.6,
                        "words_per_sec": 4.4,
                    },
                }
            )

        async def mock_speech(req):
            body = await req.json()
            wav_raw = pcm16k_to_wav(make_sine_pcm16k(180.0, 2.5, amp=0.15), 16000)
            if body.get("return_codes") or body.get("response_format") == "json":
                codes = [[(cb * 10 + t) % 1024 for t in range(12)] for cb in range(10)]
                return web.json_response(
                    {
                        "ok": True,
                        "sample_rate": 44100,
                        "frames": 12,
                        "wav_b64": base64.b64encode(wav_raw).decode("ascii"),
                        "codes": codes,
                    }
                )
            return web.Response(body=wav_raw, content_type="audio/wav")

        async def mock_systemone(_req):
            return web.json_response({"answers": {"voiceTone": {"choice": "curious", "confidence": 0.78}}})

        async def mock_openai_sse(req):
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            chunks = ["Oh nice, ", "everything compiled cleanly! ", "Ready to ship it?"]
            for c in chunks:
                line = f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n"
                await resp.write(line.encode("utf-8"))
                await asyncio.sleep(0.01)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def mock_images(req):
            body = await req.json()
            return web.json_response(
                {
                    "created": 1700000000,
                    "model": "flux2-klein-4b",
                    "data": [{"b64_json": base64.b64encode(make_tiny_png()).decode("ascii"), "width": 768, "height": 768}],
                }
            )

        mock_app.router.add_get("/health", mock_health)
        mock_app.router.add_post("/v1/images/generations", mock_images)
        mock_app.router.add_post("/v1/live/speak", mock_speak)
        mock_app.router.add_post("/v1/live/direct", mock_direct)
        mock_app.router.add_post("/v1/live/barge_in", mock_barge)
        mock_app.router.add_post("/v1/live/encode_anchor", mock_encode_anchor)
        mock_app.router.add_post("/v1/live/register_entity", mock_register)
        mock_app.router.add_post("/v1/live/warm_voice_registers", mock_warm_regs)
        mock_app.router.add_post("/v1/audio/transcriptions", mock_stt)
        mock_app.router.add_post("/v1/audio/speech", mock_speech)
        mock_app.router.add_post("/v1/systemone", mock_systemone)
        mock_app.router.add_post("/v1/chat/completions", mock_openai_sse)

        self.mock_server = TestServer(mock_app)
        await self.mock_server.start_server()
        self.mock_base = str(self.mock_server.make_url("")).rstrip("/")

        app = web.Application()
        mount_bridge_routes(
            app,
            engine_url=self.mock_base,
            initial_config={"kind": "local-glitter", "entity": "nova", "enable_sparkscore_tone": True},
        )
        mount_studio_routes(
            app,
            engine_url=self.mock_base,
            web_root=REPO_ROOT / "web",
            packs_root=self.tmp_path / "avatars",
            banks_dir=self.tmp_path / "banks",
        )
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.mock_server.close()
        self._tmp.cleanup()

    async def test_openai_sse_bridge_streams_expressive_segments(self):
        async with self.client.post("/v1/bridge/turn", json={"text": "Did the build pass?"}) as r:
            self.assertEqual(r.status, 200)
            data = await r.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["segments"], 2)
        self.assertEqual(len(self.spoken_calls), 2)
        # First segment is punchy exclamation -> excited; second segment is question -> curious!
        self.assertEqual(self.spoken_calls[0]["voice_register"], "excited")
        self.assertEqual(self.spoken_calls[1]["voice_register"], "curious")
        self.assertTrue(self.spoken_calls[0]["reset_conversation"])
        self.assertFalse(self.spoken_calls[0]["continue_conversation"])

    async def test_bidirectional_agent_ws_roundtrip_and_barge_in(self):
        # Switch bridge to agent-ws
        async with self.client.post("/v1/bridge/config", json={"kind": "agent-ws"}) as r:
            self.assertEqual(r.status, 200)

        agent_ws = await self.client.ws_connect("/ws/agent?name=test-hermes")
        call_ws = await self.client.ws_connect("/ws/call")
        hello = await call_ws.receive_json()
        self.assertEqual(hello["type"], "bridge.hello")

        async def bot_loop():
            msg = await agent_ws.receive_json()
            self.assertEqual(msg["type"], "user.turn")
            tid = msg["turn_id"]
            await agent_ws.send_json({"type": "assistant.direct", "turn_id": tid, "mood": "smile"})
            await agent_ws.send_json({"type": "assistant.text_delta", "turn_id": tid, "text": "Hello from my custom Hermes bot! "})
            await agent_ws.send_json({"type": "assistant.turn_end", "turn_id": tid})

        bot_task = asyncio.create_task(bot_loop())
        await call_ws.send_json({"type": "user.text", "text": "Hey bot!"})

        seen_end = False
        for _ in range(12):
            ev = await asyncio.wait_for(call_ws.receive_json(), timeout=2.0)
            if ev.get("type") == "assistant.turn_end":
                seen_end = True
                break
        await bot_task
        self.assertTrue(seen_end)
        self.assertTrue(any(c.get("mood") == "smile" for c in self.direct_calls))
        self.assertTrue(any("Hermes bot" in c["text"] for c in self.spoken_calls))

        # Test barge-in
        await call_ws.send_json({"type": "user.barge_in"})
        barge_ev = await asyncio.wait_for(agent_ws.receive_json(), timeout=2.0)
        self.assertEqual(barge_ev["type"], "user.speech_start")
        self.assertGreaterEqual(self.barge_count, 1)

        await call_ws.close()
        await agent_ws.close()

    async def test_studio_roll_voice_and_stage_avatar_pack(self):
        # Roll synthetic voice via mocked Drama 3
        async with self.client.post("/v1/studio/roll-voice", json={"text": "Hello world seed test."}) as r:
            self.assertEqual(r.status, 200)
            rv = await r.json()
        self.assertTrue(rv["ok"])
        self.assertGreater(rv["duration_s"], 2.0)

        # Build avatar pack (skipping GPU compile_bank inside unit test)
        async with self.client.post(
            "/v1/studio/build",
            json={
                "name": "Nova",
                "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                "voice_wav_b64": rv["wav_b64"],
                "voice_ref_text": rv["text"],
                "compile_bank": False,
                "register_live": False,
                "mint_registers": False,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            res = await r.json()
        self.assertTrue(res["ok"])
        self.assertEqual(res["avatar"]["slug"], "nova")
        pack_dir = Path(res["avatar"]["pack_dir"])
        self.assertTrue((pack_dir / "manifest.json").is_file())
        self.assertTrue((pack_dir / "identity" / "home.png").is_file())
        self.assertTrue((pack_dir / "voice" / "reference.wav").is_file())

        async with self.client.get("/v1/studio/avatars") as r:
            listed = await r.json()
        self.assertEqual(len(listed["avatars"]), 1)
        self.assertEqual(listed["avatars"][0]["slug"], "nova")

    async def test_studio_native_glitter_compile_and_6register_mint(self):
        # Full cold-start compile + 6-register minting with ZERO PyTorch or external repos!
        async with self.client.post("/v1/studio/roll-voice", json={"text": "Hey there, ready to build!"}) as r:
            self.assertEqual(r.status, 200)
            rv = await r.json()
        self.assertTrue(rv["ok"])
        self.assertEqual(len(rv.get("voice_codes") or []), 10)

        async with self.client.post(
            "/v1/studio/build",
            json={
                "name": "Aria",
                "portrait_b64": base64.b64encode(make_tiny_png()).decode("ascii"),
                "voice_wav_b64": rv["wav_b64"],
                "voice_ref_text": rv["text"],
                "voice_codes": rv["voice_codes"],
                "compile_bank": True,
                "register_live": True,
                "mint_registers": True,
                "activate": True,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            res = await r.json()
        self.assertTrue(res["ok"])
        av = res["avatar"]
        self.assertTrue(av["compiled"])
        self.assertTrue(av["registered_live"])
        self.assertTrue(av["activated"])
        self.assertGreaterEqual(len(av["voice_registers"]), 6)

        banks_dir = Path(av["banks_dir"])
        bank_file = banks_dir / "aria_wander_bank.safetensors"
        vref_file = banks_dir / "aria_voice_ref.json"
        self.assertTrue(bank_file.is_file())
        self.assertTrue(vref_file.is_file())

        # Verify safetensors header layout matches WanderBank::load expectations
        raw = bank_file.read_bytes()
        hdr_len = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        for key in ("anchor.neutral", "color.neutral", "anchor.warm", "color.warm"):
            self.assertIn(key, hdr)
        self.assertEqual(hdr["anchor.neutral"]["dtype"], "BF16")
        self.assertEqual(hdr["anchor.neutral"]["shape"], [128, 5, 16, 16])

        # Verify nested 6-register voice_ref.json
        vref = json.loads(vref_file.read_text(encoding="utf-8"))
        self.assertEqual(len(vref["codes"]), 10)
        self.assertIn("registers", vref)
        for reg in ("warm", "curious", "playful", "excited", "soft", "thoughtful"):
            self.assertIn(reg, vref["registers"])
        self.assertGreaterEqual(len(self.registered_calls), 2)

    async def test_studio_sse_streams_portraits_voices_and_build(self):
        def _parse_sse(raw: str) -> list[dict]:
            evs = []
            for frame in raw.split("\n\n"):
                for line in frame.splitlines():
                    if line.startswith("data:"):
                        evs.append(json.loads(line[5:].strip()))
            return evs

        # 1. Stream 3 portraits over SSE
        async with self.client.post(
            "/v1/studio/generate-portraits-stream",
            json={"prompt": "Warm friendly architect", "count": 3, "size": "768x768"},
        ) as r:
            self.assertEqual(r.status, 200)
            pevs = _parse_sse(await r.text())
        portraits = [e for e in pevs if e.get("type") == "portrait"]
        self.assertEqual(len(portraits), 3)
        self.assertEqual([p["index"] for p in portraits], [0, 1, 2])
        self.assertTrue(any(e.get("type") == "done" and e.get("count") == 3 for e in pevs))

        # 2. Stream 3 distinct Drama 3 voices over SSE
        async with self.client.post(
            "/v1/studio/roll-voices-stream",
            json={"count": 3, "style": "warm"},
        ) as r:
            self.assertEqual(r.status, 200)
            vevs = _parse_sse(await r.text())
        voices = [e for e in vevs if e.get("type") == "voice"]
        self.assertEqual(len(voices), 3)
        self.assertEqual(len(voices[0].get("voice_codes") or []), 10)

        # 3. Stream avatar build progress over SSE
        async with self.client.post(
            "/v1/studio/build-stream",
            json={
                "name": "Sol",
                "portrait_b64": portraits[0]["image_b64"],
                "voice_wav_b64": voices[0]["wav_b64"],
                "voice_ref_text": voices[0]["text"],
                "voice_codes": voices[0]["voice_codes"],
                "compile_bank": True,
                "register_live": True,
                "mint_registers": True,
                "activate": True,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            bevs = _parse_sse(await r.text())
        stages = [e.get("stage") for e in bevs if e.get("type") == "progress"]
        self.assertIn("anchor", stages)
        self.assertIn("mint", stages)
        done_evs = [e for e in bevs if e.get("type") == "done"]
        self.assertEqual(len(done_evs), 1)
        self.assertTrue(done_evs[0]["ok"])
        self.assertEqual(done_evs[0]["avatar"]["slug"], "sol")

    async def test_stdlib_attach_bridge_roundtrip(self):
        from bridge.attach import run_attach_loop

        gw_url = str(self.client.make_url("")).rstrip("/")
        attach_task = asyncio.create_task(
            run_attach_loop(sparklive_url=gw_url, bot_kind="echo", name="laptop-echo-test", auto_config=True)
        )
        try:
            # Wait for zero-dep RFC 6455 client to connect to /ws/agent
            for _ in range(40):
                async with self.client.get("/v1/bridge/config") as r:
                    cfg = (await r.json())["config"]
                if cfg.get("agent_ws_connected"):
                    break
                await asyncio.sleep(0.05)
            self.assertTrue(cfg.get("agent_ws_connected"))

            async with self.client.post("/v1/bridge/turn", json={"text": "Testing laptop attach!"}) as r:
                self.assertEqual(r.status, 200)
                turn = await r.json()
            self.assertTrue(turn["ok"])
            self.assertIn("Testing laptop attach!", turn["reply_text"])
        finally:
            attach_task.cancel()
            try:
                await attach_task
            except asyncio.CancelledError:
                pass

    def test_portrait_lookup_honors_docker_env_roots(self):
        from gateway.webrtc_gateway import _find_entity_portrait_path

        empty_root = self.tmp_path / "empty-root"
        empty_root.mkdir(exist_ok=True)
        assets_dir = self.tmp_path / "mounted-assets"
        (assets_dir / "pixel_expr").mkdir(parents=True, exist_ok=True)
        asset_portrait = assets_dir / "pixel_expr" / "home.png"
        asset_portrait.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

        packs_dir = self.tmp_path / "state-avatars"
        (packs_dir / "nova-avatar" / "identity").mkdir(parents=True, exist_ok=True)
        studio_portrait = packs_dir / "nova-avatar" / "identity" / "home.png"
        studio_portrait.write_bytes(b"\x89PNG\r\n\x1a\n" + b"1" * 32)

        prev_packs = os.environ.get("SPARKLIVE_PACKS_DIR")
        prev_assets = os.environ.get("SPARKLIVE_ASSETS_DIR")
        try:
            os.environ["SPARKLIVE_PACKS_DIR"] = str(packs_dir)
            os.environ["SPARKLIVE_ASSETS_DIR"] = str(assets_dir)
            self.assertEqual(_find_entity_portrait_path(empty_root, "pixel"), asset_portrait)
            self.assertEqual(_find_entity_portrait_path(empty_root, "nova"), studio_portrait)
        finally:
            if prev_packs is None:
                os.environ.pop("SPARKLIVE_PACKS_DIR", None)
            else:
                os.environ["SPARKLIVE_PACKS_DIR"] = prev_packs
            if prev_assets is None:
                os.environ.pop("SPARKLIVE_ASSETS_DIR", None)
            else:
                os.environ["SPARKLIVE_ASSETS_DIR"] = prev_assets

    def test_video_overlay_playback_and_idle_pull_pause(self):
        import time
        import numpy as np
        from gateway.webrtc_gateway import (
            GlitterMediaHub,
            OPUS_SAMPLES_PER_PKT,
            PCM44_SAMPLES_PER_FRAME,
            VIDEO_H,
            VIDEO_W,
            encode_jpeg_rgb,
        )

        hub = GlitterMediaHub("http://127.0.0.1:1")
        base_rgb = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        base_jpg = encode_jpeg_rgb(base_rgb)
        vid_frames = [
            encode_jpeg_rgb(np.full((VIDEO_H, VIDEO_W, 3), (i * 4) % 255, dtype=np.uint8))
            for i in range(40)
        ]
        tone44 = (np.ones(PCM44_SAMPLES_PER_FRAME, dtype=np.int16) * 500).tobytes()
        zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
        tone48 = np.ones(OPUS_SAMPLES_PER_PKT, dtype=np.int16) * 500

        hub.set_video_overlay(
            vid_frames,
            pcm44_frames=[tone44] * len(vid_frames),
            pcm48_frames=[(tone48, tone48)] * len(vid_frames),
            caption="Galaga live",
            fade_ms=0,
            loop=False,
            has_audio=True,
        )
        st = hub.overlay_status()
        self.assertTrue(st["active"])
        self.assertEqual(st["kind"], "video")
        self.assertEqual(st["frames"], 40)
        # While >1s remains and not speaking, FlashHead idle pulls pause (0% GPU contention)
        now = time.monotonic()
        self.assertTrue(hub.is_overlay_pausing_idle_pulls(now))

        # Tick through frames: verifies 25fps progression + embedded audio mix + automatic fade-out wake
        _, jpg0, pcm0, pkts0, spk0 = hub.compose_output_tick(
            base_rgb, base_jpg, b"", (zero48, zero48), False, now, advance_video=True, need_rgb=False
        )
        self.assertEqual(jpg0, vid_frames[0])
        self.assertEqual(pcm0, tone44)
        self.assertTrue(spk0)
        self.assertTrue(np.array_equal(pkts0[0], tone48))

        # Advance near end (<25 frames left) -> idle pulls resume for seamless return to face
        for _ in range(20):
            hub.compose_output_tick(
                base_rgb, base_jpg, b"", (zero48, zero48), False, now, advance_video=True, need_rgb=False
            )
        self.assertFalse(hub.is_overlay_pausing_idle_pulls(now))
        # Advance to end + fade duration -> cleanly returns to base face
        for _ in range(25):
            hub.compose_output_tick(
                base_rgb, base_jpg, b"", (zero48, zero48), False, now + 2.0, advance_video=True, need_rgb=False
            )
        self.assertFalse(hub.overlay_status()["active"])


if __name__ == "__main__":
    unittest.main()
