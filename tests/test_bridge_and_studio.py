# SPDX-License-Identifier: Apache-2.0
"""Integration tests for Voice-Call Bridge, Bot Adapters, Avatar Studio, Python SDK, and MCP Server."""

import asyncio
import base64
import io
import json
import math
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
        self.barge_count = 0

        # Dedicated mock Glitter server started before gateway app is frozen
        mock_app = web.Application()

        async def mock_health(_req):
            return web.json_response({"ok": True, "entity": "nova", "capabilities": {"tts": True, "stt": True}})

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

        async def mock_speech(_req):
            return web.Response(body=pcm16k_to_wav(make_sine_pcm16k(180.0, 2.5, amp=0.15), 16000), content_type="audio/wav")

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

        mock_app.router.add_get("/health", mock_health)
        mock_app.router.add_post("/v1/live/speak", mock_speak)
        mock_app.router.add_post("/v1/live/direct", mock_direct)
        mock_app.router.add_post("/v1/live/barge_in", mock_barge)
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


if __name__ == "__main__":
    unittest.main()
