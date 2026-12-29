# SPDX-License-Identifier: Apache-2.0
"""Tests for the Enntity Runtime mind: SparkLive as an ACP voice client, against a stand-in agent."""

import asyncio
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bridge.call_session import mount_bridge_routes
from bridge.enntity_runtime import COMMAND_ENV, CONTRACT, EnntityRuntimeAdapter, avatar_action_to_event
from bridge.minds import MindStore, adapter_config_for, mount_mind_routes

# A stand-in for `enn acp`: newline-delimited JSON-RPC on stdio. It records what it is sent.
FAKE_AGENT = textwrap.dedent(
    """
    import json, sys
    log = open(sys.argv[1], "a")
    def send(obj):
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **obj}) + "\\n"); sys.stdout.flush()
    def update(u):
        send({"method": "session/update", "params": {"sessionId": "s1", "update": u}})
    for line in sys.stdin:
        msg = json.loads(line)
        log.write(json.dumps(msg) + "\\n"); log.flush()
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method == "initialize":
            if params.get("_meta", {}).get("enntity/authToken") != "tok-1":
                send({"id": mid, "error": {"code": -32000, "message": "Enntity Cloud login is required"}})
                continue
            send({"id": mid, "result": {"protocolVersion": 1, "agentInfo": {"name": "enntity-runtime", "title": "Vela"},
                  "_meta": {"enntity/entityId": "e-1", "enntity/entityName": "Vela", "enntity/serverCwd": "/srv/vela",
                            "enntity/runtimeRelease": "r42",
                            "enntity/clientApi": {"version": 1, "features": {"avatarActions": True, "voiceTransport": True}}}}})
        elif method == "session/new":
            send({"id": mid, "result": {"sessionId": "s1"}})
        elif method == "enntity/voice/preview":
            send({"id": mid, "result": {"opening": {"text": "Hello."}}})
        elif method == "session/prompt":
            text = params["prompt"][0]["text"]
            if "slow" in text:
                slow_id = mid  # answered only when cancelled
                continue
            send({"id": 900, "method": "session/request_permission", "params": {"sessionId": "s1"}})
            update({"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "private thought"}})
            update({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": ""},
                    "_meta": {"enntity/avatarAction": {"action": "gesture", "name": "Nod", "intensity": 0.6}}})
            update({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Hey you. "}})
            update({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "draft"},
                    "_meta": {"enntity/replaceText": True}})
            update({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "I remember."},
                    "_meta": {"enntity/expressionComplete": True}})
            send({"id": mid, "result": {"stopReason": "end_turn"}})
        elif method == "session/cancel":
            send({"id": slow_id, "result": {"stopReason": "cancelled"}})
    """
)


class _FakeRuntime:
    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.script = root / "fake_acp.py"
        self.script.write_text(FAKE_AGENT)
        self.log = root / "received.jsonl"
        self.command = [sys.executable, str(self.script), str(self.log)]

    def received(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def cleanup(self) -> None:
        self._tmp.cleanup()


class EnntityRuntimeAdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.rt = _FakeRuntime()

    def tearDown(self) -> None:
        self.rt.cleanup()

    async def _turn(self, adapter, text, **kw):
        return [ev async for ev in adapter.stream_turn(text, **kw)]

    async def test_joins_as_a_voice_client_and_performs_what_the_runtime_sends(self):
        adapter = EnntityRuntimeAdapter(
            command=self.rt.command, token="tok-1", presentation={"version": 1, "surface": "voice_chat"}
        )
        try:
            events = await self._turn(
                adapter, "Do you remember me?", system_hint="They sound tired.", scene="a quiet beach", gesture={"name": "bow", "learned": False},
                history=[{"role": "user", "content": "a client-side history must not be sent"}],
            )
        finally:
            await adapter.close()
        self.assertEqual([e.kind for e in events], ["direct", "text_delta", "text_delta", "turn_end"])
        self.assertEqual(events[0].gesture, "nod")
        self.assertEqual("".join(e.text for e in events), "Hey you. I remember.")
        self.assertEqual(adapter.info["entity"], "Vela")
        self.assertEqual(adapter.info["release"], "r42")

        got = self.rt.received()
        init = got[0]["params"]
        self.assertEqual(init["clientInfo"]["name"], "sparklive")
        self.assertEqual(init["_meta"]["enntity/transport"], "voice")
        self.assertEqual(init["_meta"]["enntity/voiceProcessing"]["location"], "local")
        self.assertEqual(init["_meta"]["enntity/presentation"]["surface"], "voice_chat")
        self.assertNotIn("enntity/textReplacement", init["_meta"], "provisional text must never be spoken")
        self.assertEqual(got[1]["params"]["cwd"], "/srv/vela")
        prompt = next(m for m in got if m.get("method") == "session/prompt")["params"]
        self.assertEqual(prompt["prompt"], [{"type": "text", "text": "Do you remember me?"}])
        self.assertEqual(prompt["_meta"]["sparklive/delivery"], "They sound tired.")
        self.assertEqual(prompt["_meta"]["sparklive/scene"], "a quiet beach")
        self.assertEqual(prompt["_meta"]["sparklive/gesture"], {"name": "bow", "learned": False})
        self.assertNotIn("client-side history", json.dumps(got))
        self.assertNotIn("sparklive/lull", prompt["_meta"])
        self.assertEqual(adapter._there(lull=4.2), {"sparklive/lull": 4.2})
        permission = next(m for m in got if m.get("id") == 900)
        self.assertEqual(permission["result"]["outcome"]["outcome"], "cancelled")

    async def test_preview_requires_capability_and_is_not_a_prompt(self):
        adapter = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1")
        try:
            self.assertEqual(await adapter.preview("discard me"), {})
            self.assertNotIn("discard me", str(self.rt.received()))
        finally:
            await adapter.close()
        self.rt.script.write_text(FAKE_AGENT.replace('"voiceTransport": True', '"voiceTransport": True, "voicePreview": True'))
        adapter = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1")
        try:
            up = {"place": "beside", "items": [{"id": "tea", "kind": "markdown"}]}
            self.assertEqual(await adapter.preview("Hi!", turn_id="t1", canvas=up, scene="a beach"), {"text": "Hello."})
            asked = next(m for m in self.rt.received() if m.get("method") == "enntity/voice/preview")
            # What it sees now is what it is told with the turn, or its reply would have to be made again.
            self.assertEqual(asked["params"]["_meta"], {"enntity/turnId": "t1", "sparklive/scene": "a beach", "enntity/canvas": up})
            self.assertFalse(any(m.get("method") == "session/prompt" for m in self.rt.received()))
        finally:
            await adapter.close()

    async def test_what_the_mind_says_of_its_own_accord_is_not_part_of_a_turn(self):
        aside = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": ""},
                 "_meta": {"enntity/unprompted": {"version": 1, "text": " Look, snow! ", "tone": "excited"}}}
        thought = 'update({"sessionUpdate": "agent_thought_chunk"'
        self.rt.script.write_text(FAKE_AGENT.replace(thought, f"update({aside!r}); {thought}"))
        adapter, said = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1"), []
        adapter.on_unprompted = lambda *what: said.append(what)
        try:
            events = await self._turn(adapter, "hello")
        finally:
            await adapter.close()
        self.assertEqual(said, [("Look, snow!", "excited")])
        self.assertNotIn("snow", str(events))

    async def test_one_connection_serves_many_turns(self):
        adapter = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1")
        try:
            await self._turn(adapter, "one")
            await self._turn(adapter, "two")
        finally:
            await adapter.close()
        methods = [m.get("method") for m in self.rt.received()]
        self.assertEqual(methods.count("initialize"), 1)
        self.assertEqual(methods.count("session/new"), 1)
        self.assertEqual(methods.count("session/prompt"), 2)

    async def test_barge_in_cancels_the_turn_at_the_runtime(self):
        adapter = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1")
        cancel = asyncio.Event()
        try:
            task = asyncio.create_task(self._turn(adapter, "slow one", cancel_event=cancel))
            await asyncio.sleep(0.4)
            cancel.set()
            events = await asyncio.wait_for(task, timeout=5)
        finally:
            await adapter.close()
        self.assertEqual([e.kind for e in events], ["turn_end"])
        self.assertIn("session/cancel", [m.get("method") for m in self.rt.received()])

    async def test_a_request_waits_for_the_one_it_replaces_to_close(self):
        adapter = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1")
        cancel = asyncio.Event()
        try:
            first = asyncio.create_task(self._turn(adapter, "slow one", cancel_event=cancel))
            await asyncio.sleep(0.4)
            cancel.set()
            events = await asyncio.wait_for(self._turn(adapter, "make me a picture"), timeout=5)
            await first
        finally:
            await adapter.close()
        self.assertNotIn("error", [e.kind for e in events])
        self.assertIn("Hey you. ", [e.text for e in events])

    async def test_a_mind_that_keeps_the_call_is_told_what_was_heard_of_a_reply(self):
        for exclusive in (True, False):
            adapter = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1")
            try:
                await self._turn(adapter, "hi")
                adapter.policy = {**adapter.policy, "exclusive": exclusive}
                await adapter.note_heard("Hey you. I")
            finally:
                await adapter.close()
        sent = self.rt.received()
        turn = next(m for m in sent if m.get("method") == "session/prompt")["params"]["_meta"][CONTRACT["turn"]]
        self.assertEqual([m["params"]["_meta"] for m in sent if m.get("method") == "session/cancel"],
                         [{CONTRACT["turn"]: turn, "sparklive/heard": "Hey you. I"}])

    async def test_refused_login_and_missing_runtime_read_as_errors(self):
        adapter = EnntityRuntimeAdapter(command=self.rt.command, token="wrong")
        try:
            events = await self._turn(adapter, "hi")
        finally:
            await adapter.close()
        self.assertEqual(events[0].kind, "error")
        self.assertIn("login is required", events[0].error)
        self.assertFalse(adapter.runtime_status()["connected"])

        nowhere = EnntityRuntimeAdapter()
        events = await self._turn(nowhere, "hi")
        self.assertEqual(events[0].kind, "error")
        self.assertIn(COMMAND_ENV, events[0].error)

    def test_avatar_actions_map_to_mood_and_gesture(self):
        self.assertEqual(avatar_action_to_event({"action": "emotion", "name": "Smile"}).mood, "smile")
        self.assertEqual(avatar_action_to_event({"action": "gesture", "name": "wave"}).gesture, "wave")
        dream = avatar_action_to_event({"action": "dream", "name": "me", "description": "On the moon."})
        self.assertEqual((dream.scene, dream.text), ("me", "On the moon."))
        forgotten = avatar_action_to_event({"action": "forget", "name": "bow"})
        self.assertEqual((forgotten.kind, forgotten.gesture), ("forget", "bow"))
        self.assertIsNone(avatar_action_to_event({"action": "none", "name": "x"}))
        self.assertIsNone(avatar_action_to_event({"action": "message", "name": "hello-clip"}))
        self.assertIsNone(avatar_action_to_event("nod"))


class SeeingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rt = _FakeRuntime()

    async def turn(self, script=FAKE_AGENT, look=None, exclusive=True):
        self.rt.script.write_text(script)
        adapter = EnntityRuntimeAdapter(command=self.rt.command, token="tok-1")
        adapter.policy["exclusive"], adapter.on_look = exclusive, look
        try:
            [_ async for _ in adapter.stream_turn("Hi", snapshot_b64="data:image/jpeg;base64,QUJD")]
            await asyncio.sleep(0.05)
        finally:
            await adapter.close()
        sent = self.rt.received()
        return next(m for m in sent if m.get("method") == "session/prompt")["params"]["prompt"][1:], sent

    async def test_a_picture_goes_to_whoever_can_see_it(self):
        """Runtime Lite takes one caller at a time, and was never sent what their camera shows."""
        picture = [{"type": "image", "mimeType": "image/jpeg", "data": "QUJD"}]
        self.assertEqual((await self.turn())[0], [])
        self.rt.log.unlink()
        self.assertEqual((await self.turn(exclusive=False))[0], picture)
        self.rt.log.unlink()
        sees = FAKE_AGENT.replace('"protocolVersion": 1,', '"protocolVersion": 1, "agentCapabilities": {"promptCapabilities": {"image": True}},')
        self.assertEqual((await self.turn(sees))[0], picture)

    async def test_a_mind_can_look_at_its_own_picture(self):
        asks = lambda session: FAKE_AGENT.replace("session/request_permission", "enntity/perception/snapshot").replace(
            '"params": {"sessionId": "s1"}})', f'"params": {{"sessionId": "{session}", "camera": "self"}}}})')
        looked = []

        async def look(of_itself):
            looked.append(of_itself)
            return "TUU="

        for session, answer in (("s1", {"ok": True, "jpegBase64": "TUU="}), ("other", {"ok": False, "cameraOff": True})):
            _, sent = await self.turn(asks(session), look)
            self.assertEqual(sent[0]["params"]["clientCapabilities"]["enntity/perception/snapshot"], 1)
            self.assertEqual(next(m for m in sent if m.get("id") == 900)["result"], answer)
            self.rt.log.unlink()
        self.assertEqual(looked, [True])


class RuntimeMindHttpTests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self.rt = _FakeRuntime()
        self._tmp = tempfile.TemporaryDirectory()
        self.spoken: list[dict] = []
        self.directed: list[dict] = []
        engine = web.Application()

        async def health(_req):
            return web.json_response({"ok": True, "entity": "vela"})

        async def speak(req):
            self.spoken.append(await req.json())
            return web.json_response({"ok": True})

        async def direct(req):
            self.directed.append(await req.json())
            return web.json_response({"ok": True})

        async def ok(_req):
            return web.json_response({"ok": True})

        engine.router.add_get("/health", health)
        engine.router.add_post("/v1/live/speak", speak)
        engine.router.add_post("/v1/live/direct", direct)
        engine.router.add_post("/v1/live/barge_in", ok)
        self.engine = TestServer(engine)
        await self.engine.start_server()
        app = web.Application()
        self.bridge = mount_bridge_routes(
            app, engine_url=str(self.engine.make_url("")).rstrip("/"),
            initial_config={"kind": "echo", "enable_sparkscore_tone": False},
        )
        self.store = MindStore(Path(self._tmp.name), legacy_runtime=True)
        mount_mind_routes(app, bridge=self.bridge, store=self.store)
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.engine.close()
        self.rt.cleanup()
        self._tmp.cleanup()

    async def test_runtime_mind_speaks_and_moves_the_avatar(self):
        with mock.patch.dict(os.environ, {COMMAND_ENV: shlex.join(self.rt.command)}):
            await self.client.post("/v1/mind/keys", json={"provider": "runtime", "api_key": "tok-1"})
            await self.client.put("/v1/mind/vela", json={"brain": {"mode": "runtime"}})
            body = await (await self.client.post("/v1/bridge/turn", json={"text": "Do you remember me?"})).json()
            status = await (await self.client.get("/v1/mind/providers")).json()
        self.assertTrue(body["ok"], body)
        self.assertEqual(body["reply_text"], "Hey you. I remember.")
        self.assertTrue(self.spoken)
        self.assertEqual(self.directed[-1]["gesture"], "nod")
        self.assertTrue(status["runtime"]["connected"])
        self.assertEqual(status["runtime"]["entity"], "Vela")
        self.assertNotIn("tok-1", json.dumps(status))
        self.assertEqual(self.bridge.history[-1]["content"], "Hey you. I remember.")
        self.assertNotIn("history", json.dumps(self.rt.received()))

    async def test_runtime_is_told_what_this_avatar_can_do(self):
        self.bridge.motions_for = lambda slug: {
            "standard": [
                {"id": "nod", "category": "gesture", "status": "ready"},
                {"id": "wave", "category": "gesture", "status": "missing"},
                {"id": "sip", "category": "special", "status": "ready", "work": "drinks coffee"},
                {"id": "jot", "category": "special", "status": "missing", "work": "writes in a notebook"},
                {"id": "smile", "category": "emotion", "status": "ready"},
            ],
            "custom": [{"id": "salute", "category": "gesture", "status": "ready"}],
        }
        with mock.patch.dict(os.environ, {COMMAND_ENV: shlex.join(self.rt.command)}):
            await self.client.put("/v1/mind/vela", json={"name": "Vela", "brain": {"mode": "runtime"}})
            await self.client.post("/v1/bridge/turn", json={"text": "hi"})
        hello = next(m for m in self.rt.received() if m.get("method") == "initialize")
        shown = hello["params"]["_meta"]["enntity/presentation"]
        self.assertEqual((shown["version"], shown["surface"]), (1, "voice_chat"))
        self.assertEqual(shown["avatar"]["packId"], "vela")
        self.assertEqual(shown["avatar"]["displayName"], "Vela")
        self.assertEqual(shown["avatar"]["gestures"], ["nod", "salute"])
        self.assertEqual(shown["avatar"]["emotions"], ["smile"])
        self.assertEqual(shown["avatar"]["working"], {"sip": "drinks coffee"})
        self.assertIn("thoughtful", shown["avatar"]["idleMoods"])

    def test_the_environment_token_stays_with_the_local_runtime(self):
        from bridge.adapters import create_adapter_from_config
        from bridge.enntity_runtime import TOKEN_ENV

        with mock.patch.dict(os.environ, {TOKEN_ENV: "tok-env"}):
            local = create_adapter_from_config({"kind": "enntity-runtime"})
            remote = create_adapter_from_config({"kind": "enntity-runtime", "runtime_url": "wss://elsewhere.example"})
        self.assertEqual((local.token, remote.token), ("tok-env", ""))

    def test_command_comes_from_the_environment_never_the_request(self):
        store = MindStore(Path(self._tmp.name) / "x", legacy_runtime=True)
        with mock.patch.dict(os.environ, {COMMAND_ENV: ""}):
            waiting = adapter_config_for(store.put("a", {"brain": {"mode": "runtime", "runtime_command": "rm -rf /"}}), store)
            self.assertEqual(waiting, {"kind": "agent-ws", "identity": ""})
            self.assertNotIn("runtime_command", json.dumps(store.get("a")))
            dialled = adapter_config_for(store.put("b", {"brain": {"mode": "runtime", "runtime_url": "wss://rt.example/acp"}}), store)
            self.assertEqual(dialled["kind"], "enntity-runtime")
            with self.assertRaises(ValueError):
                store.put("c", {"brain": {"mode": "runtime", "runtime_url": "http://rt.example/acp"}})


if __name__ == "__main__":
    unittest.main()
