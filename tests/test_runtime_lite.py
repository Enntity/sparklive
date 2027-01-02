# SPDX-License-Identifier: Apache-2.0
"""Runtime Lite opt-in, privacy, and optional interop checks with a local Lite checkout."""
import asyncio
import json
import os
import shlex
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bridge.call_contract import CONTRACT, Registry
from bridge.adapters import create_adapter_from_config
from bridge.minds import MindStore, adapter_config_for
from bridge.runtime_lite import LiteAdapter

CLI = Path(os.environ.get("TEST_LITE_CLI", "../enntity-runtime-lite/src/cli.js")).resolve()


class LiteConfig(unittest.TestCase):
    def test_explicit_local_avatar_only(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "SPARKLIVE_LITE_AVATAR": "sample", "SPARKLIVE_LITE_CMD": "node sample.js",
            "PRIVATE_TOKEN": "never-forward",
        }):
            Registry(root).enroll("sample", "lite", "sample", shlex.split(os.environ["SPARKLIVE_LITE_CMD"]))
            store = MindStore(root)
            mind = store.put("sample", {"brain": {"mode": "runtime"}})
            cfg = adapter_config_for(mind, store)
            self.assertFalse(cfg["presentation"]["avatar"]["continuousPresence"])
            adapter = create_adapter_from_config(cfg)
            self.assertIsInstance(adapter, LiteAdapter)
            self.assertNotIn("PRIVATE_TOKEN", adapter.child_env)
            self.assertFalse(adapter.token)
            with self.assertRaises(ValueError):
                store.put("other", {"brain": {"mode": "runtime"}})
            mind["brain"]["runtime_url"] = "wss://example.org/acp"
            with self.assertRaises(ValueError):
                adapter_config_for(mind, store)

    def test_one_gateway_serves_every_avatar_named(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "SPARKLIVE_LITE_AVATAR": "ada, bea", "SPARKLIVE_LITE_CMD": "node sample.js",
        }):
            for slug in ("ada", "bea", "cleo"):
                Registry(root).enroll(slug, "lite", "session-" + slug, ["node", "sample.js"])
            store = MindStore(root)
            for slug in ("ada", "bea"):
                mind = store.put(slug, {"brain": {"mode": "runtime"}})
                self.assertIsInstance(create_adapter_from_config(adapter_config_for(mind, store)), LiteAdapter)
            with self.assertRaises(ValueError):
                store.put("cleo", {"brain": {"mode": "runtime"}})


@unittest.skipUnless(CLI.is_file() and shutil.which("node"), "requires a local Runtime Lite checkout and Node 22")
class LiteStdio(unittest.IsolatedAsyncioTestCase):
    async def test_pause_proposal_is_optional_and_only_acknowledged_speech_enters_the_call(self):
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        prompts, decisions, reading = [], [], asyncio.Event()

        async def score(_request):
            return web.json_response({"answers": {"it": {"probabilities": {}}}})

        async def warm(_request):
            reading.set()
            await asyncio.sleep(2)
            return web.json_response({})

        async def respond(request):
            payload = await request.json()
            if request.headers.get("x-sparklive-bank") == "1":
                decisions.append(payload)
                self.assertNotIn("tools", payload)
                self.assertNotIn("pauseOnly", payload)
                self.assertEqual(request.headers["x-lloom-request-class"], "background")
                reply = "New thought " + str(len(decisions))
                if len(decisions) == 3:
                    await asyncio.sleep(1.8)  # the chip has only just stopped filming
            else:
                prompts.append(payload["messages"])
                reply = "Answer."
            data = json.dumps({"choices": [{"delta": {"content": reply}}]})
            return web.Response(text="data: " + data + "\n\ndata: [DONE]\n\n", content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        app.router.add_post("/v1/chat/warm", warm)
        app.router.add_post("/v1/systemone", score)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "SPARKLIVE_LITE_AVATAR": "sample",
            "SPARKLIVE_LITE_CMD": shlex.join([shutil.which("node"), str(CLI), "acp"]),
        }):
            Registry(root).enroll("sample", "lite", "sample", shlex.split(os.environ["SPARKLIVE_LITE_CMD"]))
            store = MindStore(root)
            mind = store.put("sample", {"brain": {"mode": "runtime"}})
            adapter = create_adapter_from_config(adapter_config_for(mind, store), engine_url=str(server.make_url("/")))
            try:
                await adapter._ready()
                for turn in range(3):
                    events = [e async for e in adapter.stream_turn("Subject " + str(turn))]
                    self.assertEqual(events[-1].kind, "turn_end")
                    if turn < 2:
                        self.assertEqual(await adapter.pause_request("pause"), {})  # nothing failed and nothing runs
                        candidate = await adapter.pause_request("pause", failed="curtsy")
                        self.assertEqual(candidate["line"], "New thought " + str(turn+1))
                        self.assertFalse((await adapter.pause_request("pause_spoken", "stale"))["ok"])
                        await adapter.pause_request("discard_pause" if turn == 0 else "pause_spoken", candidate["id"])
                        self.assertEqual(await adapter.pause_request("pause"), {})
                answers = [m["content"] for m in prompts[-1] if m["role"] == "assistant"]
                self.assertEqual(answers, ["Answer.", "Answer. New thought 2"])
                self.assertEqual(len(decisions), 2)
                # Reading ahead goes before a second thought, but not before the word on what did not work.
                # The latest one counts.
                before = asyncio.create_task(adapter.warm_prefix())
                await asyncio.wait_for(reading.wait(), 2)
                reading.clear()
                ahead = asyncio.create_task(adapter.warm_prefix())
                self.assertFalse(await asyncio.wait_for(before, 1))
                await asyncio.wait_for(reading.wait(), 2)
                self.assertEqual(await adapter.pause_request("pause"), {})
                self.assertEqual((await adapter.pause_request("pause", failed="bow"))["line"], "New thought 3")
                await asyncio.wait_for(ahead, 1)
            finally:
                await adapter.close()

    async def test_only_a_turn_that_was_heard_leaves_a_note(self):
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        judged, read = [], []

        async def respond(request):
            read.append((await request.json())["messages"])
            asked = read[-1][-1]["content"]
            reply = json.dumps({"note": "I like tea."}) if asked.startswith("You keep notes") else "Noted."
            data = json.dumps({"choices": [{"delta": {"content": reply}}]})
            return web.Response(text="data: " + data + "\n\ndata: [DONE]\n\n", content_type="text/event-stream")

        async def warm(request):
            read.append((await request.json())["messages"])
            return web.json_response({})

        async def score(request):
            judged.append((await request.json())["state"])
            return web.json_response({"answers": {"it": {"probabilities": {"remember": .9}}}})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        app.router.add_post("/v1/chat/warm", warm)
        app.router.add_post("/v1/systemone", score)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "SPARKLIVE_LITE_AVATAR": "sample", "LITE_MEMORY": str(Path(root) / "test.db"),
            "SPARKLIVE_LITE_CMD": shlex.join([shutil.which("node"), str(CLI), "acp"]),
        }):
            Registry(root).enroll("sample", "lite", "sample", shlex.split(os.environ["SPARKLIVE_LITE_CMD"]))
            store = MindStore(root)
            mind = store.put("sample", {"brain": {"mode": "runtime"}})
            adapter = create_adapter_from_config(adapter_config_for(mind, store), engine_url=str(server.make_url("/")))
            try:
                await adapter._ready()
                self.assertTrue(await adapter.warm_prefix(profile="a"*64))
                async def run(text, gate, cancel):
                    return [e async for e in adapter.stream_turn(text, profile="a"*64, commit_event=gate, cancel_event=cancel)]
                gate, cancel = asyncio.Event(), asyncio.Event()
                task = asyncio.create_task(run("Remember that I like coffee.", gate, cancel))
                await asyncio.sleep(.08)
                self.assertFalse(task.done())
                cancel.set()
                self.assertNotIn("turn_end", [e.kind for e in await asyncio.wait_for(task, 2)])
                # Only what the caller said was still to be read.
                self.assertEqual(read[0][:-1], read[1][:-1])
                self.assertEqual(read[1][-1]["content"], read[0][-1]["content"] + " Remember that I like coffee.")
                gate, cancel = asyncio.Event(), asyncio.Event()
                task = asyncio.create_task(run("Remember that I like tea.", gate, cancel))
                await asyncio.sleep(.08)
                self.assertFalse(task.done())
                gate.set()
                events = await asyncio.wait_for(task, 2)
                self.assertEqual(events[-1].kind, "turn_end")
                self.assertEqual("".join(e.text for e in events if e.kind == "text_delta"), "Noted.")
                # Bound Lite calls use the same in-memory notebook until hangup.
                for _ in range(40):
                    if judged and any(row[-1]["content"].startswith("You keep notes") for row in read):
                        break
                    await asyncio.sleep(.05)
                self.assertTrue(await adapter.warm_prefix(profile="a"*64))
                self.assertIn("I like tea.", json.dumps(read[-1]))
                self.assertNotIn("coffee", json.dumps(read[-1]))
                self.assertFalse(Path(os.environ["LITE_MEMORY"]).exists())
                self.assertEqual(judged, ["Said on a video call: Remember that I like tea."])
            finally:
                await adapter.close()


    async def test_lite_separates_speakers_and_resets_both_on_reconnect(self):
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        from bridge.perception import Perception
        import time
        import numpy as np

        prompts = []

        async def respond(request):
            messages = (await request.json())["messages"]
            asked = messages[-1]["content"]
            if asked.startswith("You keep notes"):
                reply = json.dumps({"note": "I like jasmine tea."})
            else:
                prompts.append(asked)
                reply = "Okay."
            data = json.dumps({"choices": [{"delta": {"content": reply}}]})
            return web.Response(text="data: " + data + "\n\ndata: [DONE]\n\n", content_type="text/event-stream")

        async def score(request):
            return web.json_response({"answers": {"it": {"probabilities": {"remember": .95}}}})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        app.router.add_post("/v1/systemone", score)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "SPARKLIVE_LITE_AVATAR": "test", "LITE_MEMORY": str(Path(root) / "notes.db"),
            "SPARKLIVE_LITE_CMD": shlex.join([shutil.which("node"), str(CLI), "acp"]),
            "SPARKLIVE_PERCEPTION": "", "SPARKLIVE_SHARED_CALL": "", "SPARKLIVE_PEOPLE": "",
        }):
            Registry(root).enroll("test", "lite", "test", shlex.split(os.environ["SPARKLIVE_LITE_CMD"]))
            store = MindStore(root)
            mind = store.put("test", {"brain": {"mode": "runtime"}})

            async def visit(turns):
                adapter = create_adapter_from_config(adapter_config_for(mind, store), engine_url=str(server.make_url("/")))
                p = Perception()
                try:
                    await adapter._ready()
                    with patch.object(p, "_verify"):
                        await p.connect(adapter.registration, root)
                        await p.voice_job
                    for who, text in turns:
                        p.begin()
                        t = time.monotonic()
                        face = np.eye(2, 128, dtype="f")[who]
                        p.people.see(face, t-.7)
                        p.people.see(face, t-.1)
                        voice = asyncio.get_running_loop().create_future()
                        voice.set_result(np.eye(2, 192, dtype="f")[who])
                        cues = p.finish(p.key, voice, None, t, text)
                        delivery = p.describe("", cues)
                        p.commit(cues)
                        events = [e async for e in adapter.stream_turn(text, profile="a"*64, system_hint=delivery)]
                        self.assertEqual(events[-1].kind, "turn_end")
                    self.assertIsNone(p.people.path)
                finally:
                    await adapter.close()

            await visit([(0, "My favorite drink is jasmine tea."), (0, "My name is Robin."),
                         (1, "What do I drink?"), (0, "What do I drink?")])
            self.assertNotIn("jasmine", prompts[-2])
            self.assertNotIn("Robin", prompts[-2])
            self.assertIn("Robin", prompts[-1])
            self.assertIn("familiar voice and face", prompts[-1])
            self.assertIn("jasmine", prompts[-1])
            await visit([(0, "What do I drink?")])
            self.assertNotIn("jasmine", prompts[-1])
            self.assertNotIn("Robin", prompts[-1])
            self.assertNotIn("familiar voice and face", prompts[-1])
            self.assertFalse(Path(os.environ["LITE_MEMORY"]).exists())


class LiteDelivery(unittest.TestCase):
    def test_casual_lite_preserves_mood_but_avoids_forced_direction(self):
        from bridge.call_session import VoiceCallBridge
        from bridge.embodiment import EmbodimentDirector
        from types import SimpleNamespace

        bridge = VoiceCallBridge("http://127.0.0.1:1")
        bridge.config.update(first_clause_chars=28, voice_consistency_mode="anchored")
        bridge.adapter = SimpleNamespace(is_lite=True, casual=True)
        for sentence in ("Bandits in the Trash, simple and scruffy.",
                         "Oh. I thought it was in your pocket.", "Yeah, I do that too. All the time."):
            splitter = bridge._sentence_splitter()
            self.assertEqual([chunk for ch in sentence for chunk in splitter.push(ch)], [])
            self.assertEqual(splitter.flush(), [sentence])
        director = EmbodimentDirector()
        plan = director.plan_segment("No way!", knee_tone="excited")
        mood = plan.mood
        self.assertTrue(plan.text.startswith("["))
        plan = bridge._finalize_speech_plan(plan, entity="sample")
        self.assertEqual((plan.text, plan.mood), ("No way!", mood))
        self.assertEqual((plan.temperature, plan.top_p), (0.84, 0.90))
        for cue in ("[chuckles]", "[whispering]"):
            plan = bridge._finalize_speech_plan(director.plan_segment(cue + " You sure?"), entity="sample")
            self.assertIn(cue, plan.text)

    def test_keep_short_reply_whole_and_preserve_inflection(self):
        from bridge.call_session import VoiceCallBridge
        from bridge.embodiment import EmbodimentDirector
        from unittest.mock import Mock

        bridge = VoiceCallBridge("http://127.0.0.1:1")
        bridge.config.update(first_clause_chars=28, voice_consistency_mode="anchored")
        bridge.adapter = Mock(is_lite=True)
        splitter = bridge._sentence_splitter()
        self.assertEqual(splitter.push("That's a keeper, I think, for sure."), [])
        self.assertEqual(splitter.flush(), ["That's a keeper, I think, for sure."])
        for sentence in (
            "Tomorrow's loaf will be softer than that doorstop, right?",
            "An orange cat against moss green is a beautiful contrast — let him.",
        ):
            splitter = bridge._sentence_splitter()
            self.assertEqual([chunk for ch in sentence for chunk in splitter.push(ch)], [])
            self.assertEqual(splitter.flush(), [sentence])
        splitter = bridge._sentence_splitter()
        self.assertEqual(splitter.push("An orange cat against green is beautiful, especially in the afternoon."),
                         ["An orange cat against green is beautiful,"])
        director = EmbodimentDirector()
        for words in ("No way!", "I'm sorry you had a rough day.", "Guilty as charged."):
            plan = bridge._finalize_speech_plan(director.plan_segment(words, knee_tone="soft", directed=True), entity="sample")
            self.assertEqual(plan.voice_register, "warm")
            self.assertTrue(plan.text.startswith("["))
        plan = director.plan_segment("[laughs softly] Hardly.")
        self.assertEqual(plan.mood, "smile")
        self.assertEqual(plan.text.count("laughs"), 1)


class LiteTrust(unittest.TestCase):
    def test_review_is_scoped_to_local_registered_lite(self):
        from types import SimpleNamespace as NS
        from bridge.call_session import local_call_review
        req = NS(remote="127.0.0.1", headers={"Origin":"http://localhost"}, host="localhost")
        with patch.dict(os.environ, {"SPARKLIVE_REVIEW_AVATAR": "sample"}):
            adapter = NS(registration=NS(kind="full", pack="sample"))
            self.assertFalse(local_call_review(req, adapter))
            adapter.registration.kind = "lite"
            self.assertTrue(local_call_review(req, adapter))
            req.remote = "192.168.1.5"
            self.assertFalse(local_call_review(req, adapter))
            req.remote = "::1"
            adapter.registration.pack = "other"
            self.assertFalse(local_call_review(req, adapter))
            self.assertFalse(local_call_review(req, NS()))


    def test_tool_grant_checks_peer_and_same_origin(self):
        from types import SimpleNamespace
        from bridge.call_session import local_session_owner

        def allowed(peer, origin, host="127.0.0.1:8080"):
            return local_session_owner(SimpleNamespace(remote=peer, headers={"Origin": origin}, host=host))
        for proxy in ("X-Forwarded-For", "Forwarded"):
            self.assertFalse(local_session_owner(SimpleNamespace(remote="127.0.0.1", host="localhost:8790", headers={
                "Origin": "http://localhost:8790", proxy: "203.0.113.9"})))

        self.assertTrue(allowed("127.0.0.1", "http://127.0.0.1:8080"))
        self.assertTrue(allowed("::1", "https://localhost", "localhost"))
        self.assertFalse(allowed("192.168.0.10", "http://127.0.0.1:8080"))
        self.assertFalse(allowed("127.0.0.1", "http://127.0.0.1:8081"))
        self.assertFalse(allowed("127.0.0.1", "http://bad.example", "bad.example"))
        self.assertFalse(allowed("127.0.0.1", "null"))

    def test_background_updates_are_never_part_of_a_draft_or_the_next_turn(self):
        with patch.dict(os.environ, {"SPARKLIVE_LITE_AVATAR": "sample", "SPARKLIVE_LITE_CMD": "node fake.js"}):
            a = LiteAdapter({"avatar": {"packId": "sample"}}, "http://127.0.0.1:1")
        a._updates = asyncio.Queue()
        seen = []
        a._session_update({"sessionUpdate": "lite_job", "job": {"stage": "ignored"}})
        a.on_job = seen.append
        a._session_update({"sessionUpdate": "lite_job", "job": {"stage": "done"}})
        self.assertTrue(a._updates.empty())
        self.assertEqual(seen, [{"stage": "done"}])
        a._session_update({"sessionUpdate": "agent_message_chunk"})
        self.assertEqual(a._updates.qsize(), 1)

    def test_who_says_after_a_turn_that_it_is_home_comes_home(self):
        with patch.dict(os.environ, {"SPARKLIVE_LITE_AVATAR": "sample", "SPARKLIVE_LITE_CMD": "node fake.js"}):
            a = LiteAdapter({"avatar": {"packId": "sample"}}, "http://127.0.0.1:1")
        a.policy = {**a.policy, "preview": "draft"}
        dreams, late = [], lambda turn, **action: {"sessionUpdate": "agent_message_chunk", "_meta": {CONTRACT["turn"]: turn, CONTRACT["action"]: action}}
        a.on_dream = lambda *what: dreams.append(what)
        a._session_update(late("one", action="dream", name="home", description=""))  # between turns
        self.assertEqual(dreams, [("home", "")])
        a._turn_id, a._updates = "two", asyncio.Queue()
        a._session_update(late("one", action="dream", name="home"))  # the next one has begun
        self.assertEqual(dreams, [("home", "")] * 2)
        a._session_update(late("one", action="gesture", name="wave"))
        self.assertTrue(a._updates.empty())
        a._session_update(late("two", action="dream", name="home"))  # in its own turn it comes in order with the words
        self.assertEqual((len(dreams), a._updates.qsize()), (2, 1))


class AutonomicSpeech(unittest.TestCase):
    def test_frozen_voice_never_changes_after_staging(self):
        from bridge.call_session import DraftTone

        late = DraftTone()
        self.assertEqual(late.freeze(), "")
        late.status, late.choice, late.confidence = "ready", "amused", .98
        self.assertEqual(late.freeze(), "")
        for choice, confidence, expected in (
            ("warm", 1, ""), ("amused", .21, "playful"), ("playful", .49, "playful"), ("playful", .75, "playful"),
            ("amused", .72, "playful"), ("excited", .9, "excited"), ("invented", .97, ""),
            ("whisper", .98, "whisper"), ("whisper", .4, ""),
        ):
            self.assertEqual(DraftTone(status="ready", choice=choice, confidence=confidence).freeze(), expected)

    def test_anchor_keeps_cue_but_does_not_duplicate_inline_sounds(self):
        from bridge.call_session import DraftTone, VoiceCallBridge
        from types import SimpleNamespace

        b = VoiceCallBridge("http://127.0.0.1:1")
        b.config["voice_consistency_mode"] = "anchored"
        b.adapter = SimpleNamespace(is_lite=True, casual=True, autonomic=True)
        for line, tone, expected in (
            ("Good call, that'll help", "playful", "[smiling] Good call, that'll help"),
            ("No way!", "excited", "[excited] No way!"),
            ("[chuckles] Really?", "playful", "[chuckles] Really?"),
            ("[normal] Really?", "playful", "Really?"),
            ("I can picture it.", "soft", "[softly] I can picture it."),
        ):
            plan = b.embodiment.plan_segment(line, knee_tone=tone, directed=True)
            prepared = b._finalize_speech_plan(plan, entity="sam")
            self.assertEqual((prepared.voice_register, prepared.text), ("warm", expected))
        plan = b.embodiment.plan_segment("[whispering] Over here.", knee_tone="excited", directed=True)
        self.assertEqual(b._finalize_speech_plan(plan, entity="sam").voice_register, "whisper")
        # Asked for by the caller, it needs no cue from the mind, and holds for the next reply.
        asked = b._finalize_speech_plan(b.embodiment.plan_segment("Come closer.", knee_tone="whisper", directed=True), entity="sam")
        self.assertEqual((asked.voice_register, asked.text), ("whisper", "[whispering] Come closer."))
        b.embodiment.remember_delivery("sam", "whisper")
        prior = b.embodiment.recent_delivery("sam", "What else?")
        self.assertEqual(DraftTone(status="ready", choice="whisper", confidence=.55, prior=prior).freeze(), "whisper")

    def test_the_mind_is_told_the_scene_until_the_avatar_wakes(self):
        from bridge.call_session import VoiceCallBridge
        from types import SimpleNamespace

        b = VoiceCallBridge("http://127.0.0.1:1", hub=SimpleNamespace(telemetry={"active_scene": "studio"}))
        b.note_scene(json.dumps({"scene": "dream-1", "prompt": "a quiet  beach"}).encode())
        for bad in (b"", b"[]", b"{}", b'{"scene":"dream-2"}', b'{"scene":["x"],"prompt":"y"}'):
            b.note_scene(bad)
        said = lambda: b._adapter_stream_kwargs(**b._split_prompt_context(identity="", social_note="", bg_ctx="")[1])
        b.adapter = SimpleNamespace(supports_turn_context=True)
        self.assertNotIn("beach", str(said()))
        b.hub.telemetry["active_scene"] = "dream-1"
        self.assertIn("a quiet beach", said()["turn_context"])
        b.adapter = SimpleNamespace(is_lite=True)
        self.assertEqual(said(), {"scene": "a quiet beach"})
        for i in range(20):
            b.note_scene(json.dumps({"scene": f"s{i}", "prompt": "x"}).encode())
        self.assertEqual(len(b.scenes), 8)

    def test_trailing_chuckle_stays_on_the_same_breath(self):
        from bridge.embodiment import StreamingSentenceSplitter
        s = StreamingSentenceSplitter(first_min_chars=42, join_short=True)
        self.assertEqual(s.push("Really? [chuckles]") + s.flush(), ["Really? [chuckles]"])


class ExpressiveDelivery(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from bridge.call_session import VoiceCallBridge

        self.bridge = VoiceCallBridge("http://127.0.0.1:1")
        self.bridge.adapter = SimpleNamespace(is_lite=True, casual=True, autonomic=True,
            expressive_registers={"playful", "curious", "soft", "excited"})
        self.bridge.config["voice_consistency_mode"] = "anchored"

    def plan(self, text, hint="", role="reply", **kw):
        plan = self.bridge.embodiment.plan_segment(text, knee_tone=hint, directed=True, reply_role=role, **kw)
        return self.bridge._finalize_speech_plan(plan, entity="sam")

    def test_same_vote_across_words_and_tools(self):
        for role in ("reply", "result", "research", "generate_image", "workspace_shell"):
            for words in ("Good call, that'll help.", "Oh no!", "Is that closer?", "I’m sorry.", "It starts at nine."):
                with self.subTest(role=role, words=words):
                    self.assertEqual(self.plan(words, "", role).text, words)
                    for mood, cue in (("playful", "[smiling]"), ("curious", "[curious]"), ("soft", "[softly]")):
                        plan = self.plan(words, mood, role)
                        self.assertEqual((plan.voice_register, plan.text), (mood, cue+" "+words))

    def test_whisper_normal_and_explicit_are_authoritative(self):
        self.assertEqual(self.plan("[whispering] Really?", "excited").voice_register, "whisper")
        self.assertEqual(self.plan("[normal] Really?", "playful").text, "Really?")
        self.assertEqual(self.plan("[chuckles] Really?", "playful").text, "[chuckles] Really?")
        self.assertEqual(self.plan("Really?", "excited", explicit_tone="soft").text, "[softly] Really?")
        self.assertEqual(self.plan("Oh yes.", recent_tone="soft").voice_register, "warm")
        smile = self.plan("[smiling] That figures.", "curious")
        self.assertEqual((smile.voice_register, smile.text), ("playful", "[smiling] That figures."))

    def test_anchor_and_history_isolation(self):
        b = self.bridge
        plan = self.plan("It starts at six.")
        b._note_drama_spoken("sam", plan)
        self.assertTrue(self.plan("That's tomorrow.").continue_conversation)
        for _ in range(2):
            reaction = self.plan("Really?", "curious")
            self.assertTrue(reaction.reset_conversation)
            self.assertFalse(reaction.continue_conversation or reaction.record_history)
            b._note_drama_spoken("sam", reaction)
        self.assertFalse(self.plan("We could go.").continue_conversation)
        b.adapter.expressive_registers = set()
        reaction = self.plan("Did it work?", "curious")
        self.assertEqual((reaction.voice_register, reaction.text), ("warm", "[curious] Did it work?"))
