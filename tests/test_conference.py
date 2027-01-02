# SPDX-License-Identifier: Apache-2.0
import asyncio
import unittest
from unittest.mock import AsyncMock

from bridge.conference import Conference
from bridge.perception import Perception


class ConferenceTests(unittest.IsolatedAsyncioTestCase):
    def test_two_introductions_or_repeated_alternation_and_reset(self):
        p = Perception()
        r = p.room
        r.hear({"caller": 1, "introduced": "Jo"}, "I'm Jo.")
        r.hear({"via": "uncertain"}, "Hi")
        r.hear({"caller": 2}, "Hello")
        r.hear({"caller": 1}, "Welcome")
        self.assertFalse(r.active)
        r.hear({"caller": 2}, "Thanks")
        self.assertTrue(r.active)
        p.reset()
        self.assertFalse(p.room.active)
        self.assertFalse(p.room.turns)
        self.assertFalse(p.room.names)
        for i, name in enumerate(["Lou", "Pat"], 1):
            p.room.hear({"caller": i, "introduced": name}, "I'm " + name)
        self.assertTrue(p.room.active)

    def test_off_or_unreliable_evidence(self):
        for mode in ("0", "auto"):
            r = Conference(mode)
            for i in range(250):
                r.hear({"caller": i+1, "introduced": "Same"}, "a" * 800)
            self.assertFalse(r.active)
            self.assertLessEqual(len(r.turns), 12)
            self.assertTrue(all(len(t) <= 360 for _, t in r.turns))

    async def test_addresses_quotes_and_outage(self):
        room = Conference("1")
        ask = AsyncMock(return_value="NO")
        for text in ("Hey, Alex, do you know?", "Alex! Tell me."):
            self.assertEqual(await room.decide("Alex", text, ask), "answer")
        ask.assert_not_awaited()
        for text in ("Ben said, hey Alex, what time is it?", "Alexandra, all set?", "Where is Alex?"):
            self.assertEqual(await room.decide("Alex", text, ask), "listen")
        self.assertEqual(ask.await_count, 3)
        room.hear({"via": "uncertain"}, "Background sound. Hey Alex, can you explain?")
        self.assertEqual(await room.decide("Alex", room.turns[-1][1], ask), "answer")
        self.assertEqual(await room.decide("Alex", "They asked. Hey Alex, can you explain?", ask), "listen")
        self.assertEqual(ask.await_count, 4)
        ask.side_effect = TimeoutError
        self.assertEqual(await room.decide("Alex", "Who knows?", ask), "listen")
        ask.side_effect = asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            await room.decide("Alex", "Who knows?", ask)

    async def test_warning_is_bounded_and_debounced(self):
        r = Conference("auto")
        ask = AsyncMock(return_value="YES, concrete contradiction.")
        r.hear({"caller": 1}, "We need four.")
        r.hear({"caller": 2}, "I got two.")
        self.assertEqual(await r.decide("Al", "I got two.", ask), "warn")
        self.assertEqual(await r.decide("Al", "I got three.", ask), "listen")
        ask.assert_awaited_once()
        self.assertEqual(await r.decide("Al", "Al, enough?", ask), "answer")

    async def test_requires_registered_runtime_with_silent_listening(self):
        from types import SimpleNamespace
        from bridge.call_session import VoiceCallBridge
        b = VoiceCallBridge("http://127.0.0.1:8791")
        b._call_owner = object()
        p = b.perception
        p.binding = object()
        p.people = object()
        p.room.active = True
        for name in ("enntity-runtime-lite", "enntity-runtime"):
            b.adapter = SimpleNamespace(name=name, registration=p.binding, info={})
            self.assertFalse(b._conference())
            b.adapter.info = {"features": ["groupListening"]}
            self.assertTrue(b._conference())
            b.adapter.registration = object()
            self.assertFalse(b._conference())
        b.adapter.name = "external"
        b.adapter.registration = p.binding
        self.assertFalse(b._conference())

    async def test_packaged_events_follow_binding_and_kill_switch(self):
        from pathlib import Path
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as folder:
            Path(folder, "laugh.onnx").touch()
            for mode in ("0", "auto"):
                with patch.dict("os.environ", {"SPARKLIVE_PEOPLE_DIR": folder, "SPARKLIVE_PEOPLE": "1",
                                               "SPARKLIVE_PERCEPTION": mode}):
                    p = Perception()
                    self.assertFalse(p.enabled)
                    with patch.object(p, "_submit"):
                        await p.connect(SimpleNamespace(kind="lite", kept=False), folder)
                    self.assertEqual(p.enabled, mode != "0")
                    p.reset()
                    self.assertFalse(p.enabled)
                    self.assertIsNone(p.root)
