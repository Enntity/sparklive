# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from bridge.call_contract import Registry, CONTRACT, HELLO
from bridge.minds import MindStore, adapter_config_for
from bridge.enntity_runtime import COMMAND_ENV
from gateway.pack_sync import compute_pack_digest


class RegisteredCalls(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.packs = self.root / "avatars"
        self.packs.mkdir()
        self.records = Registry(self.root)
        self.records.enroll("alpha", "lite", "session-1", ["node", "cli.js"])
        self.records.enroll("bravo", "full", "person-2", url="wss://runtime.invalid/acp")
        env = patch.dict(os.environ, {"SPARKLIVE_LITE_AVATAR": "alpha", "SPARKLIVE_LITE_CMD": "node cli.js",
                                      COMMAND_ENV: ""})
        env.start()
        self.addCleanup(env.stop)
        self.store = MindStore(self.root, avatars_root=self.packs)
        self.a = self.store.put("alpha", {"brain": {"mode": "runtime"}})
        self.b = self.store.put("bravo", {"brain": {"mode": "runtime", "runtime_url": "wss://runtime.invalid/acp"}})

    def test_studio_persona_only_reaches_lite(self):
        for mind, lite in ((self.a, True), (self.b, False)):
            config = adapter_config_for({**mind, "persona": "  A studio assistant. "}, self.store)
            avatar = config["presentation"]["avatar"]
            self.assertEqual(avatar.get("persona"), "A studio assistant." if lite else None)
            self.assertEqual(avatar["continuousPresence"], not lite)

    def test_pin_and_route_are_independent_of_editable_mind(self):
        for mind in (self.a, self.b):
            self.assertNotIn("key", self.store.public(mind["slug"]))
            self.assertEqual(adapter_config_for(mind, self.store)["_registration"].pack, mind["slug"])
            with self.assertRaises(web.HTTPConflict):
                self.store.delete(mind["slug"])
            with self.assertRaises(ValueError):
                self.store.put(mind["slug"], {"brain": {"mode": "runtime", "runtime_url": "wss://wrong.invalid"}})
            with self.assertRaises(ValueError):
                self.store.put(mind["slug"], {"brain": {"mode": "direct"}})
        with self.assertRaises(ValueError):
            self.records.enroll("different", "lite", "person-2", ["node"])
        with self.assertRaises(ValueError):
            self.records.enroll("alpha", "full", "person-3", ["full"])
        with patch.dict(os.environ, {"SPARKLIVE_LITE_CMD": ""}):
            with self.assertRaises(ValueError):
                adapter_config_for(self.a, self.store)
        with patch.dict(os.environ, {"SPARKLIVE_LITE_AVATAR": "bravo"}):
            with self.assertRaises(ValueError):
                adapter_config_for(self.b, self.store)
        self.store._minds["bravo"]["slug"] = "alpha"
        with self.assertRaises(ValueError):
            self.store.get("bravo")

    def test_missing_file_or_swapped_backup_is_not_a_new_character(self):
        path = self.records.bound["alpha"].path
        path.unlink()
        with self.assertRaises(OSError):
            MindStore(self.root)
        shutil.copy(self.records.bound["bravo"].path, path)
        with self.assertRaises(ValueError):
            MindStore(self.root)

    def test_pack_verification_on_restore(self):
        pack = self.packs / "third"
        pack.mkdir()
        source = pack / "voice_ref.json"
        source.write_text("approved")
        self.records.enroll("third", "full", "person-3", ["full"], digest=compute_pack_digest(pack)[0])
        MindStore(self.root, avatars_root=self.packs)
        source.write_text("unapproved")
        with self.assertRaises(ValueError):
            MindStore(self.root, avatars_root=self.packs)

    def test_a_gesture_learned_here_joins_the_approved_pack(self):
        pack = self.packs / "third-avatar"
        (pack / "clips").mkdir(parents=True)
        (pack / "manifest.json").write_text("{}")
        self.records.enroll("third", "full", "person-3", ["full"], digest=compute_pack_digest(pack)[0])
        with self.records.changing("third", pack):
            (pack / "clips" / "wave.mp4").write_bytes(b"wave")
        self.assertEqual(MindStore(self.root, avatars_root=self.packs).registry.bound["third"].digest,
                         compute_pack_digest(pack)[0])
        # Stopped halfway, the call service still starts, on the pack as it was left.
        change = self.records.changing("third", pack)
        change.__enter__()
        (pack / "clips" / "bow.mp4").write_bytes(b"bow")
        self.assertEqual(MindStore(self.root, avatars_root=self.packs).registry.bound["third"].digest,
                         compute_pack_digest(pack)[0])
        change.__exit__(None, None, None)
        # What something else changed is never approved along with a clip.
        (pack / "manifest.json").write_text('{"name": "someone else"}')
        with self.assertRaises(ValueError):
            with self.records.changing("third", pack):
                self.fail("a changed pack was opened for editing")
        with self.assertRaises(ValueError):
            MindStore(self.root, avatars_root=self.packs)
        with self.records.changing("somebody", pack):  # not registered: nothing to follow
            pass

    def test_authenticate_before_adopting_session_capabilities(self):
        for slug, policy in [("alpha", "session"), ("bravo", "persistent")]:
            record = self.records.bound[slug]
            offer = record.offer()
            response = {**offer, **CONTRACT["policy"][policy],
                        "proof": record.proof("runtime", offer["nonce"], offer["issued"])}
            def verify(challenge=offer, **overrides):
                record.verify(challenge, {HELLO: {**response, **overrides}, "enntity/entityId": record.subject})
            verify()
            with self.assertRaises(ValueError):
                verify(record.offer())
            for change in [dict(nonce=""), dict(proof=offer["proof"]), dict(version=2),
                           dict(retainTranscript=True), dict(sessionTools=policy != "session")]:
                with self.assertRaises(ValueError):
                    verify(**change)

    def test_public_contract_matches_pin(self):
        folder = Path(__file__).resolve().parents[1] / "bridge"
        pin = json.loads((folder / "core.lock.json").read_text())
        self.assertEqual(hashlib.sha256((folder / "call-contract.json").read_bytes()).hexdigest(),
                         pin["files"]["contract.json"])


class CallScheduling(unittest.IsolatedAsyncioTestCase):
    async def test_registered_preview_window_and_explicit_overrides(self):
        from types import SimpleNamespace
        from bridge.call_session import VoiceCallBridge
        for owner in ("persistent", "session"):
            with patch.dict(os.environ, {}, clear=True):
                bridge = VoiceCallBridge("http://127.0.0.1:1")
                bridge.config["_registration"] = object()
                bridge.adapter = SimpleNamespace(policy=CONTRACT["policy"][owner])
                bridge._set_draft_window()
                self.assertEqual(bridge.fast_vad.eager_hangover_frames, 1)
                self.assertEqual(bridge.fast_vad.commit_hangover_frames, 25)
                self.assertFalse(await bridge._use_atd())
                self.assertTrue(bridge._reserve_for_preview())
                bridge.config["turn_detector"] = "atd"
                self.assertTrue(await bridge._use_atd())
            with patch.dict(os.environ, SPARKLIVE_VAD_EAGER_MS="160", SPARKLIVE_TURN_DETECTOR="atd",
                            SPARKLIVE_CONVERSATIONAL="0"):
                bridge = VoiceCallBridge("http://127.0.0.1:1")
                bridge.config["_registration"] = object()
                bridge.adapter = SimpleNamespace(policy=CONTRACT["policy"][owner])
                bridge._set_draft_window()
                self.assertEqual(bridge.fast_vad.eager_hangover_frames, 8)
                self.assertFalse(bridge._reserve_for_preview())
                self.assertTrue(await bridge._use_atd())

    async def test_short_hybrid_pause_preserves_recognizer_context_only(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from bridge.call_session import VoiceCallBridge, pcm16k_to_wav
        from bridge.turn_engine import TurnEvent
        bridge = VoiceCallBridge("http://127.0.0.1:1")
        bridge.config["_registration"] = object()
        bridge.adapter = SimpleNamespace(policy=CONTRACT["policy"]["persistent"])
        bridge._start_speculative_draft = Mock()
        for source, silence, pad in [("hybrid_vad", 80, 160), ("hybrid_vad", 240, 0), ("atd", 80, 0)]:
            raw = bytes([12, 17]) * 320 + bytes(32 * silence)
            pause = TurnEvent(kind="eager_end", source=source, pcm_bytes=raw, meta={"silence_ms": silence})
            await bridge._handle_turn_events([pause])
            bridge._start_speculative_draft.assert_called_with(pcm16k_to_wav(raw + bytes(32 * pad)))
            self.assertEqual(pause.pcm_bytes, raw)

    async def test_directed_anchor_does_not_authorize_an_alternate_reference(self):
        from types import SimpleNamespace
        from bridge.call_session import VoiceCallBridge
        b = VoiceCallBridge("http://127.0.0.1:1")
        b.config["voice_consistency_mode"] = "anchored"
        b.adapter = SimpleNamespace(policy=CONTRACT["policy"]["persistent"],
                                    info={"features": ["directedSpeech", "shortSpokenTurns"]})
        self.assertTrue(b._direction_enabled("sample"))
        self.assertEqual(b._voice_policy("sample"), ((), ()))
        self.assertEqual(b._sentence_splitter().push("Oh wow! "), [])
        opening = "Head of security who's scared of doorbells?"
        second = " That's a promotion in title only."
        for chunks in [[opening + second], [opening, second], list(opening + second)]:
            splitter = b._sentence_splitter()
            self.assertEqual([line for chunk in chunks for line in splitter.push(chunk)], [opening])
            self.assertEqual(splitter.flush(), [second.strip()])
        splitter = b._sentence_splitter()
        splitter.push(opening)
        self.assertEqual(splitter.flush(), [opening])
        long = "That walk took us past the bakery and the playground all the way to the river."
        self.assertEqual(b._sentence_splitter().push(long + " Then"), [long[:33], long[34:]])
        plan = b.embodiment.plan_segment("No way!", directed=True, reply_role="reply", knee_tone="excited")
        spoken = b._finalize_speech_plan(plan, entity="sample")
        self.assertEqual(spoken.voice_register, "warm")
        self.assertTrue(spoken.text.startswith("["))
        b.adapter.info = {}
        self.assertFalse(b._direction_enabled("sample"))
