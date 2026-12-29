# SPDX-License-Identifier: Apache-2.0
"""Unit & integration tests for SparkLive scoped session auth and portable pack sync."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gateway.pack_sync import compute_pack_digest
from gateway.webrtc_gateway import create_app


def _make_pack_tar(files: dict[str, bytes], *, gzipped: bool = True) -> bytes:
    buf = io.BytesIO()
    mode = "w:gz" if gzipped else "w"
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


async def _start_mock_engine(extra=()) -> tuple[web.AppRunner, str, dict]:
    state = {
        "entity": "default",
        "available_entities": ["default"],
        "register_calls": [],
        "stt_calls": 0,
        "vision_calls": 0,
        "speak_calls": 0,
    }

    async def health(_req: web.Request) -> web.Response:
        return web.json_response({
            "ok": True,
            "entity": state["entity"],
            "available_entities": state["available_entities"],
            "state": "idle",
            "mood": "warm",
        })

    async def register_entity(req: web.Request) -> web.Response:
        body = await req.json()
        state["register_calls"].append(body)
        ent = str(body.get("entity") or "").strip().lower()
        if ent and ent not in state["available_entities"]:
            state["available_entities"].append(ent)
        if body.get("switch_to"):
            state["entity"] = ent
        return web.json_response({
            "ok": True,
            "entity": ent,
            "flashhead": {"ok": True, "entity": ent, "portrait_registered": bool(body.get("portrait_path"))},
            "drama3": {"ok": True, "entity": ent, "registers": sorted((body.get("voice_registers") or {}).keys())},
        })

    async def switch_entity(req: web.Request) -> web.Response:
        body = await req.json()
        ent = str(body.get("entity") or "").strip().lower()
        if ent not in state["available_entities"]:
            return web.json_response({"ok": False, "error": "unknown entity"}, status=404)
        state["entity"] = ent
        return web.json_response({"ok": True, "entity": ent})

    async def transcriptions(req: web.Request) -> web.Response:
        await req.read()
        state["stt_calls"] += 1
        return web.json_response({"text": "hello from direct stt", "prosody": {"rms_db": -18.5, "words_per_sec": 2.9}})

    async def systemone(req: web.Request) -> web.Response:
        await req.read()
        state["vision_calls"] += 1
        return web.json_response({
            "ok": True,
            "answers": {
                "people_count": {"choice": "one", "confidence": 0.96},
                "emotion": {"choice": "smiling", "confidence": 0.88},
                "attention": {"choice": "engaged_here", "confidence": 0.92},
                "activity": {"choice": "conversing", "confidence": 0.91},
                "lighting": {"choice": "bright", "confidence": 0.95},
                "room_safety": {"choice": "normal", "confidence": 0.99},
            },
            "timing": {"total_ms": 42},
        })

    async def speak(req: web.Request) -> web.Response:
        await req.read()
        state["speak_calls"] += 1
        return web.json_response({"ok": True, "queued": True})

    async def staged(req: web.Request) -> web.Response:
        body = await req.json()
        if req.path.endswith("/stage_speak"):
            state["stage"] = body["stage_id"]
            return web.json_response({"staged": True}, headers={"X-SparkLive-Stage": "ready"})
        if req.path.endswith("/cancel_staged"):
            state.pop("stage", None)
            return web.json_response({"ok": True})
        return web.json_response({"committed": body["stage_id"] == state.pop("stage", None)})

    async def live_state(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "entity": state["entity"], "state": "idle"})

    async def next_chunk(_req: web.Request) -> web.Response:
        await asyncio.sleep(0.05)
        return web.Response(status=204)

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/v1/live/state", live_state)
    app.router.add_get("/v1/live/next_chunk", next_chunk)
    app.router.add_post("/v1/live/register_entity", register_entity)
    app.router.add_post("/v1/live/switch", switch_entity)
    app.router.add_post("/v1/audio/transcriptions", transcriptions)
    app.router.add_post("/v1/systemone", systemone)
    app.router.add_post("/v1/live/speak", speak)
    for op in ("stage_speak", "commit_staged", "cancel_staged"):
        app.router.add_post("/v1/live/" + op, staged)

    for path, handler in dict(extra).items():
        app.router.add_post(path, handler)
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", state


async def _start_gateway(engine_url: str, tmpdir: Path, admin_token: str = "") -> tuple[web.AppRunner, str]:
    app = create_app(
        engine_url,
        ROOT / "web",
        admin_token=admin_token,
        state_dir=tmpdir / "state",
        avatars_root=tmpdir / "avatars",
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


class TestSessionAuthAndPackSync(unittest.IsolatedAsyncioTestCase):
    async def test_private_renderer_requires_individual_keys(self):
        from gateway.private_calls import private_calls, read_keys
        from gateway.session_auth import SessionAuthManager
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bindings.json"
            for keys in ({}, {"nova": "short"}, {"nova": "x" * 32, "vale": "x" * 32},
                         {"bad slug": "x" * 32}, {"nova": "a" * 32}):
                path.write_text(json.dumps(keys))
                with self.assertRaises(ValueError):
                    private_calls(SessionAuthManager("a" * 32), read_keys(path), None)
            path.write_text(json.dumps({"nova": "x" * 32}))
            with self.assertRaises(ValueError):
                private_calls(SessionAuthManager(""), read_keys(path), None)

    async def test_native_private_stage_rejects_wrong_packs_and_busy_viewers(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bindings.json"
            keys = {"nova": "n" * 32, "vale": "v" * 32, "absent": "x" * 32}
            path.write_text(json.dumps(keys))
            engine, eng_url, state = await _start_mock_engine()
            state["available_entities"].extend(["nova", "vale"])
            with patch.dict("os.environ", {"SPARKLIVE_RUNTIME_KEYS_FILE": str(path)}):
                gw, url = await _start_gateway(eng_url, Path(td), admin_token="operator")
            try:
                async with aiohttp.ClientSession() as client:
                    def auth(token):
                        return {"Authorization": "Bearer " + token}

                    async def grant(sender, who, status=200):
                        async with client.post(url + "/v1/live/sessions", headers=auth(keys[sender]),
                                               json={"entity": who, "scopes": ["stream", "stt"]}) as r:
                            self.assertEqual(r.status, status)
                            if r.status == 200:
                                return (await r.json())["token"]

                    async def connect(token, slug):
                        return await client.ws_connect(url + "/ws/stream?paired=1&entity=" + slug,
                                                       headers=auth(token))

                    async def blocked(token, slug, code):
                        with self.assertRaises(aiohttp.WSServerHandshakeError) as caught:
                            await connect(token, slug)
                        self.assertEqual(caught.exception.status, code)

                    async with client.get(url + "/health") as r:
                        self.assertEqual(r.status, 401)
                    async with client.get(url + "/health?entity=nova", headers=auth(keys["nova"])) as r:
                        self.assertEqual(r.status, 200)
                    await grant("nova", "vale", 403)
                    nova = await grant("nova", "nova")
                    vale = await grant("vale", "vale")
                    absent = await grant("absent", "absent")
                    await blocked(nova, "vale", 403)
                    await blocked(absent, "absent", 503)
                    self.assertEqual(state["entity"], "default")
                    first = await connect(nova, "nova")
                    try:
                        self.assertEqual(state["entity"], "nova")
                        await blocked(vale, "vale", 409)
                        await blocked(nova, "nova", 409)
                        for name, slug, expected in (("vale", "vale", 409), ("nova", "vale", 403),
                                                     ("nova", "nova", 200)):
                            async with client.post(url + "/v1/live/speak", headers=auth(keys[name]),
                                                   json={"entity": slug, "text": "test"}) as r:
                                self.assertEqual(r.status, expected)
                        self.assertEqual(state["speak_calls"], 1)
                        async with client.post(url + "/v1/live/switch", headers=auth(keys["nova"]),
                                               json={"entity": "vale"}) as r:
                            self.assertEqual(r.status, 403)
                        self.assertEqual(state["entity"], "nova")
                    finally:
                        await first.close()
                    async with client.delete(url + "/v1/live/sessions/" + nova, headers=auth(keys["vale"])) as r:
                        self.assertEqual(r.status, 403)
                    async with client.delete(url + "/v1/live/sessions/" + nova, headers=auth(keys["nova"])) as r:
                        self.assertTrue((await r.json())["revoked"])
                    await blocked(nova, "nova", 401)
                    second = await connect(vale, "vale")
                    self.assertEqual(state["entity"], "vale")
                    async with client.delete(url + "/v1/live/sessions/" + vale, headers=auth(keys["vale"])) as r:
                        self.assertTrue((await r.json())["revoked"])
                    async with asyncio.timeout(4):
                        async for _ in second:
                            pass
                    self.assertTrue(second.closed)
                    await second.close()
            finally:
                await gw.cleanup()
                await engine.cleanup()

    async def test_a_private_door_beside_the_page_shares_one_stage(self):
        import socket
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td, socket.socket() as spare:
            spare.bind(("127.0.0.1", 0))
            port = spare.getsockname()[1]
            spare.close()
            path = Path(td) / "bindings.json"
            path.write_text(json.dumps({"nova": "n" * 32}))
            engine, eng_url, state = await _start_mock_engine()
            state["available_entities"].append("nova")
            with patch.dict("os.environ", {"SPARKLIVE_RUNTIME_KEYS_FILE": str(path), "SPARKLIVE_PRIVATE_PORT": str(port)}):
                gw, page = await _start_gateway(eng_url, Path(td))
            await web.TCPSite(gw, "127.0.0.1", port).start()
            door, auth = f"http://127.0.0.1:{port}", {"Authorization": "Bearer " + "n" * 32}
            try:
                async with aiohttp.ClientSession() as client:
                    async def mint(url, headers=None, who="nova"):
                        async with client.post(url + "/v1/live/sessions", headers=headers, json={"entity": who}) as r:
                            return r.status, (await r.json()).get("token", "") if r.status == 200 else ""

                    async def viewer(url, token=""):
                        return await client.ws_connect(url + "/ws/stream?paired=1&entity=nova",
                                                       headers={"Authorization": "Bearer " + token} if token else {})

                    async def refused(code, *where):
                        with self.assertRaises(aiohttp.WSServerHandshakeError) as caught:
                            await viewer(*where)
                        self.assertEqual(caught.exception.status, code)

                    # The page is as open as ever, but it neither lists nor reaches the private avatar.
                    async with client.get(page + "/health") as r:
                        self.assertEqual(r.status, 200)
                        self.assertNotIn("nova", (await r.json())["available_entities"])
                    self.assertEqual((await mint(door))[0], 401)
                    self.assertEqual((await mint(page))[0], 404)
                    status, own = await mint(page, who="default")
                    self.assertEqual(status, 200)
                    await refused(401, door, own)  # a token of the page's opens nothing here
                    status, token = await mint(door, auth)
                    self.assertEqual(status, 200)

                    for ask in (client.get(page + "/v1/live/packs/nova"), client.get(page + "/v1/live/portrait?entity=nova"),
                                client.post(page + "/v1/live/switch", json={"entity": "Nova"})):
                        async with ask as r:
                            self.assertEqual(r.status, 404)
                    await refused(404, page)

                    # One stage: whoever talks there keeps it, and whoever only looks at it is shown out.
                    talking = await client.ws_connect(page + "/ws/call")
                    await refused(409, door, token)
                    self.assertEqual(state["entity"], "default")
                    await talking.close()
                    await asyncio.sleep(0.1)
                    with self.assertRaises(aiohttp.WSServerHandshakeError):
                        await client.ws_connect(door + "/ws/call?entity=nova", headers={"Authorization": "Bearer " + token})
                    watching = await client.ws_connect(page + "/ws/stream?paired=1")
                    call = await viewer(door, token)
                    async with asyncio.timeout(3):
                        async for _ in watching:
                            pass
                    self.assertEqual(state["entity"], "nova")
                    await refused(409, page)
                    for route in ("/v1/live/speak", "/api/switch", "/offer", "/v1/live/dream"):
                        async with client.post(page + route, json={"entity": "default", "text": "hi"}) as r:
                            self.assertEqual(r.status, 409, route)
                    async with client.get(page + "/v1/live/snapshot") as r:
                        self.assertEqual(r.status, 409)
                    async with client.get(page + "/health") as r:
                        self.assertEqual(r.status, 200)

                    # The call itself. The avatar's own Runtime is reached through the app that calls.
                    with patch.dict("os.environ", {"SPARKLIVE_REVIEW_AVATAR": "vela"}):
                        talk = await client.ws_connect(door + "/ws/call?call_protocol=1&canvas=1&entity=nova&token=" + token)
                        hello = await talk.receive_json()
                    self.assertFalse(hello["localReview"])
                    async with talk:
                        asked, said = {}, ""

                        async def tell(**frame):
                            await talk.send_json({"type": "call.mind", "frame": {"jsonrpc": "2.0", **frame}})

                        async with asyncio.timeout(10):
                            async for msg in talk:
                                event = msg.json()
                                if event["type"] == "assistant.text_delta":
                                    said += event["text"]
                                if event["type"] == "assistant.turn_end":
                                    break
                                if event["type"] != "call.mind":
                                    continue
                                frame = event["frame"]
                                method, params = frame["method"], frame["params"]
                                asked[method] = params
                                if method == "initialize":
                                    self.assertEqual(params["_meta"]["enntity/presentation"]["avatar"]["packId"], "nova")
                                    await tell(id=frame["id"], result={"_meta": {"enntity/call": {
                                        "version": 1, "preview": "none", "exclusive": False, "callerNotes": False,
                                        "sessionTools": False, "retainTranscript": False, "disconnect": "detach"}}})
                                elif method == "session/new":
                                    await tell(id=frame["id"], result={"sessionId": "s1"})
                                    await talk.send_json({"type": "user.text", "text": "Hi Nova."})
                                elif method == "session/prompt":
                                    for turn, text in ((params["_meta"]["enntity/turnId"], "Hey you."), ("other", "Not this.")):
                                        await tell(method="session/update", params={"sessionId": "s1", "update": {
                                            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text},
                                            "_meta": {"enntity/turnId": turn}}})
                                    await tell(id=frame["id"], result={"stopReason": "end_turn"})
                        self.assertEqual(asked["session/prompt"]["prompt"][0]["text"], "Hi Nova.")
                        self.assertEqual(said.strip(), "Hey you.")
                        with self.assertRaises(aiohttp.WSServerHandshakeError):  # one call
                            await client.ws_connect(door + "/ws/call?entity=nova&token=" + token)
                    await call.close()
                    for _ in range(40):
                        if state["entity"] == "default":
                            break
                        await asyncio.sleep(0.05)
                    self.assertEqual(state["entity"], "default")  # the page finds its own avatar again
            finally:
                await gw.cleanup()
                await engine.cleanup()

    async def test_an_answer_nobody_waits_for_is_not_made(self) -> None:
        begun, dropped = asyncio.Event(), asyncio.Event()

        async def think(_req):
            begun.set()
            try:
                await asyncio.sleep(10)
            finally:
                dropped.set()

        engine, eng_url, _ = await _start_mock_engine(extra={"/v1/chat/warm": think})
        with tempfile.TemporaryDirectory() as td:
            gw, page = await _start_gateway(eng_url, Path(td))
            try:
                async with aiohttp.ClientSession() as client:
                    asked = asyncio.create_task(client.post(page + "/v1/chat/warm", json={"messages": []}))
                    await asyncio.wait_for(begun.wait(), 2)
                    asked.cancel()
                    await asyncio.wait_for(dropped.wait(), 2)
            finally:
                await gw.cleanup()
                await engine.cleanup()

    async def test_silent_stages_require_control_and_carry_the_prefill_ack(self):
        with tempfile.TemporaryDirectory() as td:
            engine, eng_url, state = await _start_mock_engine()
            gw, url = await _start_gateway(eng_url, Path(td), admin_token="control")
            try:
                async with aiohttp.ClientSession() as client:
                    for op in ("stage_speak", "cancel_staged", "commit_staged"):
                        path = f"{url}/v1/live/{op}"
                        async with client.post(path, json={"stage_id": "one"}) as r:
                            self.assertEqual(r.status, 401)
                        async with client.post(path, json={"stage_id": "one"},
                                               headers={"Authorization": "Bearer control"}) as r:
                            self.assertEqual(r.status, 200)
                            data = await r.json()
                            if op == "stage_speak":
                                self.assertEqual(r.headers.get("X-SparkLive-Stage"), "ready")
                            if op == "commit_staged":
                                self.assertFalse(data["committed"])
                    self.assertEqual(state["speak_calls"], 0)
            finally:
                await gw.cleanup()
                await engine.cleanup()

    async def test_portable_studio_recipe_only_exposes_verified_registers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bank = root / "avatars" / "nova" / "voice_ref.json"
            bank.parent.mkdir(parents=True)
            sample = {"transcript": "private reference", "codes": [[1]] * 10}
            bank.write_text(json.dumps({"entity": "nova", "registers": {"warm": sample, "curious": sample},
                                        "delivery": {"recipe": "conversational-v1", "registers": ["curious", "soft"]}}))
            engine, eng_url, _ = await _start_mock_engine()
            gw, url = await _start_gateway(eng_url, root)
            try:
                async with aiohttp.ClientSession() as client:
                    async with client.get(url + "/health?entity=nova") as r:
                        payload = await r.json()
                        self.assertEqual(payload["voice_delivery"]["registers"], ["curious"])
                        self.assertNotIn("private reference", str(payload))
                    async with client.get(url + "/health?entity=other") as r:
                        self.assertNotIn("voice_delivery", await r.json())
            finally:
                await gw.cleanup()
                await engine.cleanup()

    async def test_open_mode_backward_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng_runner, eng_url, eng_state = await _start_mock_engine()
            gw_runner, gw_url = await _start_gateway(eng_url, Path(td), admin_token="")
            try:
                async with aiohttp.ClientSession() as client:
                    async with client.get(f"{gw_url}/health") as r:
                        self.assertEqual(r.status, 200)
                        body = await r.json()
                        self.assertFalse(body["auth_enabled"])

                    # Open mode permits direct media & control without tokens.
                    async with client.post(f"{gw_url}/v1/audio/transcriptions", data=b"RIFF") as r:
                        self.assertEqual(r.status, 200)
                    async with client.post(f"{gw_url}/v1/systemone", json={"state": "test"}) as r:
                        self.assertEqual(r.status, 200)
                    async with client.post(f"{gw_url}/v1/live/speak", json={"entity": "default", "text": "hi"}) as r:
                        self.assertEqual(r.status, 200)
                    # Session minting still works cleanly in open mode.
                    async with client.post(f"{gw_url}/v1/live/sessions", json={"entity": "nova"}) as r:
                        self.assertEqual(r.status, 200)
                        sdata = await r.json()
                        self.assertTrue(sdata["ok"])
                        self.assertTrue(sdata["token"].startswith("slk_"))
                        self.assertEqual(sdata["entity"], "nova")
                    self.assertEqual(eng_state["stt_calls"], 1)
                    self.assertEqual(eng_state["vision_calls"], 1)
                    self.assertEqual(eng_state["speak_calls"], 1)
            finally:
                await gw_runner.cleanup()
                await eng_runner.cleanup()

    async def test_enforced_auth_scopes_entity_isolation_and_revocation(self) -> None:
        admin_tok = "test-admin-secret-999"
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
        with tempfile.TemporaryDirectory() as td:
            eng_runner, eng_url, eng_state = await _start_mock_engine()
            eng_state["available_entities"] = ["default", "nova", "other"]
            gw_runner, gw_url = await _start_gateway(eng_url, Path(td), admin_token=admin_tok)
            try:
                async with aiohttp.ClientSession() as client:
                    # /health is readable without auth and reports auth_enabled=True
                    async with client.get(f"{gw_url}/health") as r:
                        self.assertEqual(r.status, 200)
                        self.assertTrue((await r.json())["auth_enabled"])

                    # Unauthenticated requests fail with 401 across client and admin routes.
                    for method, path in [
                        ("POST", "/v1/live/sessions"),
                        ("POST", "/v1/live/speak"),
                        ("POST", "/v1/audio/transcriptions"),
                        ("POST", "/v1/systemone"),
                        ("GET", "/v1/live/state"),
                        ("GET", "/ws/stream?entity=nova"),
                        ("GET", "/v1/live/packs/nova"),
                    ]:
                        async with client.request(method, f"{gw_url}{path}") as r:
                            self.assertEqual(r.status, 401, f"expected 401 for {method} {path}, got {r.status}")

                    # Mint full-scope session token for nova
                    async with client.post(
                        f"{gw_url}/v1/live/sessions",
                        headers=admin_hdr,
                        json={"entity": "nova", "scopes": ["stream", "stt", "vision"], "ttl_sec": 600},
                    ) as r:
                        self.assertEqual(r.status, 200)
                        sess = await r.json()
                        tok = sess["token"]
                        self.assertEqual(sess["entity"], "nova")
                        self.assertEqual(sess["scopes"], ["stream", "stt", "vision"])

                    sess_hdr = {"Authorization": f"Bearer {tok}"}

                    # Session token works on stt, vision, and stream state
                    async with client.post(f"{gw_url}/v1/audio/transcriptions", headers=sess_hdr, data=b"RIFF") as r:
                        self.assertEqual(r.status, 200)
                        self.assertEqual((await r.json())["text"], "hello from direct stt")
                    async with client.post(f"{gw_url}/v1/systemone", headers=sess_hdr, json={"state": "room"}) as r:
                        self.assertEqual(r.status, 200)
                    async with client.get(f"{gw_url}/v1/live/state", headers=sess_hdr) as r:
                        self.assertEqual(r.status, 200)

                    # Session token CANNOT call admin control routes
                    async with client.post(f"{gw_url}/v1/live/speak", headers=sess_hdr, json={"text": "hack"}) as r:
                        self.assertEqual(r.status, 401)
                    async with client.post(f"{gw_url}/v1/live/sessions", headers=sess_hdr, json={"entity": "other"}) as r:
                        self.assertEqual(r.status, 401)

                    # Entity isolation on HTTP query & WebSocket switch
                    async with client.get(f"{gw_url}/v1/live/portrait?entity=other&token={tok}") as r:
                        self.assertEqual(r.status, 403)
                        self.assertEqual((await r.json())["error"], "entity_scope_violation")

                    ws_url = gw_url.replace("http://", "ws://") + f"/ws/stream?entity=nova&paired=1&token={tok}"
                    async with client.ws_connect(ws_url) as ws:
                        await ws.send_json({"type": "switch", "entity": "other"})
                        msg = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg.get("type"), "error")
                        self.assertEqual(msg.get("error"), "entity_scope_violation")

                    # Mint stream-only token and verify stt/vision get 403
                    async with client.post(
                        f"{gw_url}/v1/live/sessions",
                        headers=admin_hdr,
                        json={"entity": "nova", "scopes": ["stream"]},
                    ) as r:
                        stream_tok = (await r.json())["token"]
                    async with client.post(
                        f"{gw_url}/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {stream_tok}"},
                        data=b"RIFF",
                    ) as r:
                        self.assertEqual(r.status, 403)
                    async with client.post(
                        f"{gw_url}/v1/systemone",
                        headers={"Authorization": f"Bearer {stream_tok}"},
                        json={"state": "room"},
                    ) as r:
                        self.assertEqual(r.status, 403)

                    # Revoke session token and confirm 401
                    async with client.delete(f"{gw_url}/v1/live/sessions/{tok}", headers=admin_hdr) as r:
                        self.assertEqual(r.status, 200)
                        self.assertTrue((await r.json())["revoked"])
                    async with client.post(f"{gw_url}/v1/audio/transcriptions", headers=sess_hdr, data=b"RIFF") as r:
                        self.assertEqual(r.status, 401)
            finally:
                await gw_runner.cleanup()
                await eng_runner.cleanup()

    async def test_portable_pack_upload_digest_and_glitter_registration(self) -> None:
        admin_tok = "pack-admin-secret"
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            eng_runner, eng_url, eng_state = await _start_mock_engine()
            gw_runner, gw_url = await _start_gateway(eng_url, tmp, admin_token=admin_tok)
            try:
                async with aiohttp.ClientSession() as client:
                    # 1. Not installed initially
                    async with client.get(f"{gw_url}/v1/live/packs/nova", headers=admin_hdr) as r:
                        self.assertEqual(r.status, 200)
                        st = await r.json()
                        self.assertFalse(st["installed"])
                        self.assertIsNone(st["sha256"])

                    # 2. Path traversal archive is rejected
                    bad_tar = _make_pack_tar({"../../escape.txt": b"nope"})
                    async with client.post(
                        f"{gw_url}/v1/live/upload_pack?entity=nova",
                        headers={**admin_hdr, "Content-Type": "application/gzip"},
                        data=bad_tar,
                    ) as r:
                        self.assertEqual(r.status, 400)

                    # 3. Upload valid canonical avatar pack
                    fake_png = b"\x89PNG\r\n\x1a\nFAKE_PORTRAIT_DATA_1234567890"
                    pack_files = {
                        "nova_wander_bank.safetensors": b"SAFETENSORS_BYTES",
                        "nova_wander_manifest.json": b'{"entity":"nova","fps":25}',
                        "nova_voice_ref.json": b'{"transcript":"Hi","sample_rate":44100,"num_frames":1,"codes":[[0],[0],[0],[0],[0],[0],[0],[0],[0],[0]]}',
                        "voice_registers/nova_warm.json": b'{"transcript":"Warm","sample_rate":44100,"num_frames":1,"codes":[[1],[1],[1],[1],[1],[1],[1],[1],[1],[1]]}',
                        "voice_registers/nova_curious.json": b'{"transcript":"Curious?","sample_rate":44100,"num_frames":1,"codes":[[2],[2],[2],[2],[2],[2],[2],[2],[2],[2]]}',
                        "home.png": fake_png,
                    }
                    tar_bytes = _make_pack_tar(pack_files)
                    async with client.post(
                        f"{gw_url}/v1/live/upload_pack?entity=nova",
                        headers={**admin_hdr, "Content-Type": "application/gzip"},
                        data=tar_bytes,
                    ) as r:
                        self.assertEqual(r.status, 200, await r.text())
                        up = await r.json()
                        self.assertTrue(up["ok"])
                        self.assertTrue(up["installed"])
                        self.assertTrue(up["registered"])
                        self.assertEqual(up["registers"], ["curious", "warm"])
                        self.assertTrue(up["has_bank"])
                        self.assertTrue(up["has_voice_ref"])
                        self.assertTrue(up["has_portrait"])
                        uploaded_sha = up["sha256"]

                    # Verify canonical digest matches disk computation
                    disk_sha, _ = compute_pack_digest(tmp / "avatars" / "nova")
                    self.assertEqual(uploaded_sha, disk_sha)

                    # Verify Glitter received bank, manifest, voice_ref, all registers, and portrait_path
                    self.assertEqual(len(eng_state["register_calls"]), 1)
                    reg = eng_state["register_calls"][0]
                    self.assertEqual(reg["entity"], "nova")
                    self.assertTrue(reg["bank_path"].endswith("/nova/wander_bank.safetensors"))
                    self.assertTrue(reg["manifest_path"].endswith("/nova/wander_manifest.json"))
                    self.assertTrue(reg["voice_ref_path"].endswith("/nova/voice_ref.json"))
                    self.assertTrue(reg["portrait_path"].endswith("/nova/portrait.png"))
                    self.assertEqual(sorted(reg["voice_registers"].keys()), ["curious", "warm"])

                    # 4. GET /v1/live/packs/nova now reports installed + engine_loaded + matching sha256
                    async with client.get(f"{gw_url}/v1/live/packs/nova", headers=admin_hdr) as r:
                        self.assertEqual(r.status, 200)
                        st = await r.json()
                        self.assertTrue(st["installed"])
                        self.assertEqual(st["sha256"], uploaded_sha)
                        self.assertTrue(st["engine_loaded"])
                        self.assertEqual(st["registers"], ["curious", "warm"])

                    # 5. Portrait endpoint immediately serves uploaded portrait PNG with session token
                    async with client.post(
                        f"{gw_url}/v1/live/sessions",
                        headers=admin_hdr,
                        json={"entity": "nova", "scopes": ["stream"]},
                    ) as r:
                        tok = (await r.json())["token"]
                    async with client.get(f"{gw_url}/v1/live/portrait?entity=nova&token={tok}") as r:
                        self.assertEqual(r.status, 200)
                        self.assertEqual(await r.read(), fake_png)
                        self.assertEqual(r.headers.get("X-Portrait-Sha256"), hashlib.sha256(fake_png).hexdigest())

                    # 6. Cached pack re-registration works without re-uploading bytes
                    async with client.post(
                        f"{gw_url}/v1/live/packs/nova/register",
                        headers=admin_hdr,
                        json={"switch_to": True},
                    ) as r:
                        self.assertEqual(r.status, 200)
                        rr = await r.json()
                        self.assertTrue(rr["registered"])
                    self.assertEqual(len(eng_state["register_calls"]), 2)
                    self.assertEqual(eng_state["entity"], "nova")
            finally:
                await gw_runner.cleanup()
                await eng_runner.cleanup()


if __name__ == "__main__":
    unittest.main()
