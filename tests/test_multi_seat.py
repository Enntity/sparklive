# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

from bridge.call_session import VOICE_BRIDGE_KEY
from gateway.webrtc_gateway import create_app


def _make_mock_engine(entity: str) -> web.Application:
    state = {"entity": entity}
    eng = web.Application()

    async def health(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "state": "idle",
                "entity": state["entity"],
                "available_entities": ["vela", "mira"],
                "capabilities": {"tts": True, "video": True, "llm": True, "stt": True},
            }
        )

    async def switch(req: web.Request) -> web.Response:
        body = await req.json()
        if body.get("entity"):
            state["entity"] = str(body["entity"])
        return web.json_response({"ok": True, "entity": state["entity"]})

    eng.router.add_get("/health", health)
    eng.router.add_post("/v1/live/switch", switch)
    return eng


class MultiSeatGatewayTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory()
        self._eng0 = TestServer(_make_mock_engine("vela"))
        self._eng1 = TestServer(_make_mock_engine("mira"))
        await self._eng0.start_server()
        await self._eng1.start_server()
        eng0_url = f"http://{self._eng0.host}:{self._eng0.port}"
        eng1_url = f"http://{self._eng1.host}:{self._eng1.port}"
        web_root = Path(__file__).resolve().parents[1] / "web"
        return create_app(
            eng0_url,
            web_root,
            state_dir=Path(self._tmp.name) / "state",
            avatars_root=Path(self._tmp.name) / "avatars",
            seat_urls=[eng1_url],
        )

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self._eng0.close()
        await self._eng1.close()
        self._tmp.cleanup()

    async def test_seats_health_and_subapp_isolation(self) -> None:
        r0 = await self.client.get("/health")
        self.assertEqual(r0.status, 200)
        h0 = await r0.json()
        self.assertEqual(h0["entity"], "vela")
        self.assertIn("seats", h0)
        self.assertEqual(len(h0["seats"]), 2)
        self.assertEqual(h0["seats"][0]["prefix"], "")
        self.assertEqual(h0["seats"][1]["prefix"], "/s/1")

        rs = await self.client.get("/v1/seats")
        self.assertEqual(rs.status, 200)
        seats_data = await rs.json()
        self.assertTrue(seats_data["ok"])
        self.assertEqual([s["prefix"] for s in seats_data["seats"]], ["", "/s/1"])

        r1 = await self.client.get("/s/1/health")
        self.assertEqual(r1.status, 200)
        h1 = await r1.json()
        self.assertEqual(h1["entity"], "mira")

        # Seat 1 has its own isolated VoiceCallBridge and supports call.room context.
        bridge0 = self.app[VOICE_BRIDGE_KEY]
        async with self.client.ws_connect("/s/1/ws/call?call_protocol=1") as ws:
            hello = await ws.receive_json()
            self.assertEqual(hello["type"], "bridge.hello")
            await ws.send_json(
                {
                    "type": "call.room",
                    "peers": [{"name": "Vela", "kind": "avatar"}],
                    "mode": "observe",
                    "topic": "midnight ramen",
                }
            )
            # Seat 0's bridge remains completely untouched.
            self.assertEqual(bridge0._room_note, "")

        # Verify Seat 0's _set_call_room, speaker diarization, and camera source attribution.
        self.assertEqual(bridge0._diarize_prompt("Hello there"), "Hello there")
        bridge0._set_call_room(
            {"peers": [{"name": "Mira", "kind": "avatar"}], "mode": "observe", "topic": "ramen", "caller_name": "Jason"}
        )
        self.assertIn("Mira", bridge0._room_note)
        self.assertIn("ramen", bridge0._room_note)
        self.assertEqual(bridge0._diarize_prompt("Sounds good!", "Mira"), "[Mira]: Sounds good!")
        self.assertEqual(bridge0._diarize_prompt("What do you think?"), "[Jason]: What do you think?")
        self.assertEqual(bridge0._diarize_prompt("[Mira]: Already tagged", "Mira"), "[Mira]: Already tagged")
        bridge0._caller_turn({"open": True, "last": True, "text": "Hey Vela", "speaker": "Mira"})
        self.assertEqual(bridge0._told_speaker, "Mira")
        await bridge0.ingest_camera_frame("AAAA", source='Split camera image: LEFT is "Jason", RIGHT is "Mira".')
        _, ctx_kw = bridge0._split_prompt_context(identity="Vela", social_note="", bg_ctx="")
        self.assertIn("LEFT is", ctx_kw.get("room") or ctx_kw.get("turn_context") or bridge0._camera_source)
        bridge0._set_call_room({"peers": [{"name": "Mira", "kind": "avatar"}], "mode": "join", "caller_name": "Jason"})
        self.assertIn("group video call", bridge0._room_note)
        self.assertIn("Jason", bridge0._room_note)
        bridge0.forget_call()
        self.assertEqual(bridge0._room_note, "")
        self.assertEqual(bridge0._told_speaker, "")
        self.assertEqual(bridge0._camera_source, "")

    async def test_self_echo_suppression_and_peer_handoff_fallback(self) -> None:
        bridge0 = self.app[VOICE_BRIDGE_KEY]
        # Self-echo matching catches both exact phrases and high-overlap speaker bleed, never unrelated speech.
        self.assertTrue(bridge0._is_self_echo("garlic ramen with extra", "Oh easy, garlic ramen with extra chashu always."))
        self.assertTrue(bridge0._is_self_echo("garlic ramen extra chashu", "Oh easy, garlic ramen with extra chashu always."))
        self.assertFalse(bridge0._is_self_echo("hold on wait a second", "Oh easy, garlic ramen with extra chashu always."))

        # Peer handoff fallback launches a turn when a peer avatar finishes cleanly but audio VAD missed it.
        launched: list[dict] = []
        orig_launch = bridge0._launch_turn

        def fake_launch(**kwargs):
            launched.append(kwargs)
            return None

        bridge0._launch_turn = fake_launch  # type: ignore[method-assign]
        try:
            bridge0._set_call_room({"peers": [{"name": "Mira"}], "mode": "observe", "caller_name": "Jason"})
            bridge0._caller_turn({"open": True, "last": False, "speaker": "Mira", "text": "Hey Vela,"})
            self.assertEqual(launched, [])
            # Clean close with full text while VAD is not in_turn triggers fallback once.
            bridge0._caller_turn({"open": False, "last": False, "cut": False, "speaker": "Mira", "text": "Hey Vela, what do you think?"})
            self.assertEqual(len(launched), 1)
            self.assertEqual(launched[0]["text"], "Hey Vela, what do you think?")
            self.assertEqual(launched[0]["speaker"], "Mira")
            # Duplicate close with same text within 3s is deduplicated.
            bridge0._caller_turn({"open": True, "last": False, "speaker": "Mira", "text": "Hey Vela, what do you think?"})
            bridge0._caller_turn({"open": False, "last": False, "cut": False, "speaker": "Mira", "text": "Hey Vela, what do you think?"})
            self.assertEqual(len(launched), 1)
            # Interrupted (`cut: true`) peer turn does NOT trigger fallback.
            bridge0._caller_turn({"open": True, "last": False, "speaker": "Mira", "text": "Wait actually"})
            bridge0._caller_turn({"open": False, "last": False, "cut": True, "speaker": "Mira", "text": None})
            self.assertEqual(len(launched), 1)
        finally:
            bridge0._launch_turn = orig_launch  # type: ignore[method-assign]
            bridge0.forget_call()

    async def test_shared_canvas_sync_between_seats_and_image_attachment(self) -> None:
        import base64
        import io
        from PIL import Image

        bridge0 = self.app[VOICE_BRIDGE_KEY]

        # Sync a markdown item authored by Mira over /ws/call `call.canvas.sync`.
        async with self.client.ws_connect("/ws/call?call_protocol=1&canvas=1") as ws:
            hello = await ws.receive_json()
            self.assertEqual(hello["type"], "bridge.hello")
            bridge0._set_call_room({"peers": [{"name": "Mira"}], "mode": "join", "caller_name": "Jason"})
            await ws.send_json(
                {
                    "type": "call.canvas.sync",
                    "author": "Mira",
                    "canvas": {
                        "op": "show",
                        "id": "ramen-plan",
                        "kind": "markdown",
                        "title": "Ramen Plan",
                        "text": "- Garlic tonkotsu\n- Extra chashu",
                    },
                }
            )
            # Send a tiny 8x8 PNG image authored by Jason.
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), (220, 80, 40)).save(buf, format="PNG")
            png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            await ws.send_json(
                {
                    "type": "call.canvas.sync",
                    "author": "Jason",
                    "canvas": {
                        "op": "show",
                        "id": "sketch",
                        "kind": "image",
                        "title": "Kitchen Sketch",
                        "data": png_b64,
                        "mime": "image/png",
                    },
                }
            )
            # Round-trip a sync ping via config or wait briefly for ws loop to process both messages.
            for _ in range(30):
                if "sketch" in bridge0._canvas.items:
                    break
                await __import__("asyncio").sleep(0.02)

            self.assertIn("ramen-plan", bridge0._canvas.items)
            self.assertEqual(bridge0._canvas_authors.get("ramen-plan"), "Mira")
            self.assertIn("sketch", bridge0._canvas.items)
            self.assertEqual(bridge0._pending_canvas_image_id, "sketch")

            summary = bridge0._canvas_room_summary()
            self.assertIn("Ramen Plan", summary)
            self.assertIn("by Mira", summary)
            self.assertIn("Garlic tonkotsu", summary)
            self.assertIn("Kitchen Sketch", summary)

            jpeg_b64, note = await bridge0._pending_canvas_image()
            self.assertTrue(jpeg_b64)
            self.assertIn("Kitchen Sketch", note)
            self.assertIn("Jason", note)

            # Peer hide sync removes item and clears pending image.
            await ws.send_json(
                {"type": "call.canvas.sync", "author": "Jason", "canvas": {"op": "hide", "id": "sketch"}}
            )
            for _ in range(30):
                if "sketch" not in bridge0._canvas.items:
                    break
                await __import__("asyncio").sleep(0.02)
            self.assertNotIn("sketch", bridge0._canvas.items)
            self.assertEqual(bridge0._pending_canvas_image_id, "")
        bridge0.forget_call()


if __name__ == "__main__":
    unittest.main()
