# SPDX-License-Identifier: Apache-2.0
import asyncio
import time
import unittest
from unittest.mock import AsyncMock, patch

from bridge.call_session import VoiceCallBridge
from bridge.perception import Cue, Perception, native


class TestPerception(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.env = patch.dict("os.environ", {
            "SPARKLIVE_PERCEPTION": "", "SPARKLIVE_SHARED_CALL": "", "SPARKLIVE_GROUP_TIMING": "",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.b = VoiceCallBridge("http://127.0.0.1:1")
        self.addAsyncCleanup(self.b.close)
        self.p = self.b.perception

    async def test_camera_revocation_while_scoring(self):
        b = self.b
        response = AsyncMock()
        response.status = 200
        response.json.return_value = {"answers": {"people_count": {"choice": "one"}}}
        b._camera_active = True
        with patch.object(b, "_session", new_callable=AsyncMock) as session:
            from unittest.mock import MagicMock
            session.return_value = MagicMock()
            session.return_value.post.return_value.__aenter__.return_value = response
            generation = b._camera_generation
            b.clear_camera()
            b._camera_active = True
            await b._score_vision_opportunistic("image", generation)
            self.assertIsNone(b.embodiment.last_vision)
            self.assertFalse(self.p.vision)
            self.assertFalse(b._vision_in_flight)

    async def test_default_inert(self):
        self.assertIsNone(self.p.start(b""))
        self.assertEqual(self.p.describe("plain", ()), "plain")
        self.assertFalse(self.p.enabled)
        self.assertFalse(self.p.identify)

    async def test_bad_or_missing_extension_is_inert(self):
        for obj in (None, {}, [], {"version": 2, "raised": 1}, {"version": 1, "raised": True,
                    "affect_logits": [0, 1, 2, float("nan"), 4, 5, 6], "sigh": "yes", "laugh": float("inf")}):
            self.assertFalse(native(obj, 0))

    async def test_temporal_alignment(self):
        p = self.p
        p.enabled = True
        p.see({"people_count": {"choice": "two_or_more", "confidence": .97},
               "emotion": {"choice": "laughing", "confidence": 1}}, 1.)
        cues = native({"version": 1, "raised": .97, "sigh": 2.7, "affect_logits": [0,0,0,4,1,0,2]}, 1.)
        note = p.describe("", cues, 2.)
        self.assertIn("multiple", note)
        self.assertIn("raised", note)
        self.assertIn("sigh", note)
        self.assertIn("joy", note)
        self.assertNotIn("laughing", str(note.observations))
        self.assertNotIn("sigh", p.describe("", cues, 5.1))
        self.assertEqual("", p.describe("", cues, 16.1))
        self.assertNotIn("joy", p.describe("", cues, .5))
        self.assertEqual(note.observations["cues"][0]["age_ms"], 1000)

    async def test_stale_fusion_ignored(self):
        raw = {"version": 1, "affect_logits": [0,0,0,4,1,0,2]}
        pool = [12,0,0,0,0,0,0]
        self.assertEqual(native(raw, 1, (.95, pool))[0].value, "anger")
        self.assertEqual(native(raw, 1, (.70, pool))[0].value, "joy")

    async def test_private_voice_config_requires_shared_mode(self):
        with patch.dict("os.environ", {"SPARKLIVE_PERCEPTION":"1","SPARKLIVE_PERCEPTION_DIR":"a",
                                       "SPARKLIVE_VOICE_GALLERY":"private"}):
            self.assertFalse(Perception().identify)

    async def test_stale_or_slow_jobs_cannot_change_turn(self):
        p = self.p
        p.enabled = p.identify = True
        f = asyncio.get_running_loop().create_future()
        with patch.object(asyncio.get_running_loop(), "run_in_executor", return_value=f):
            handle = p.start(b"a")
            self.assertIsNone(p.start(b"b"))
            self.assertEqual(p.finish(p.key, handle, None, 0), ())
            key = p.key
            p.begin()
            f.set_result(object())
            self.assertEqual(p.finish(key, handle, None, 0), ())
            p.reset()
            self.assertEqual(p.finish(key, handle, None, 0), ())

    async def test_failed_model_disables_only_its_lane(self):
        p = self.p
        p.enabled = p.identify = True
        with patch.object(p, "_verify", side_effect=RuntimeError()):
            task = p.start(b"bad")
            await asyncio.gather(task, return_exceptions=True)
            self.assertIsNone(p.start(b"b"))
            self.assertEqual(p.finish(p.key, task, {"version":1,"raised":.96}, 1)[0].kind, "intensity")

    async def test_ambient_laughter_cancel_and_reset(self):
        p = self.p
        p.enabled, p.root = True, "models"
        with patch.object(p, "_run", return_value=(.99, None)):
            p.listen(b"ab"*1600, False)
            await p.stream_job
            self.assertIn("laugh", p.describe("", ()))
            p.listen(b"ab"*1600, False)
            p.listen(b"ab"*1600, True)
            await p.stream_job
            self.assertFalse(p.events)
            p.listen(b"ab"*1600, False)
            self.b.forget_call()
            await p.stream_job
            self.assertFalse(p.events)

    async def test_abstention_and_private_trackers(self):
        import numpy as np
        p = self.p
        p.enabled = p.identify = True
        p.gallery = "gallery"
        p.verifier = type("Reader", (), {"refs": {"Sky": np.array([1.,0.]), "Pat": np.array([0.,1.])}})()
        self.assertIsNone(p.speaker(np.array([.7,.71]), 1))
        a, b = [p.speaker(x, 1) for x in p.verifier.refs.values()]
        self.assertEqual(a.value,"Sky")
        self.assertIsNot(p.tracker(None,[a]), p.tracker(None,[b]))
        self.assertIsNot(p.tracker(None,[a]), p.tracker(None,[]))
        p.gallery = None
        anon = p.speaker(np.array([1.,0.]), 1)
        self.assertFalse(p.anonymous)
        p.commit([anon])
        self.assertEqual(p.speaker(np.array([1.,0.]), 2).value, "Voice1")
        self.assertEqual(p.speaker(np.array([0.,1.]), 2).value, "Voice2")
        self.assertNotIn("vector", str(p.describe("", [anon], 2).observations))
        self.b.forget_call()
        self.assertFalse(p.anonymous)
        self.assertFalse(p.profiles)

    async def test_group_timing_does_not_change_other_calls(self):
        with patch.dict("os.environ", {"SPARKLIVE_GROUP_TIMING": "1", "SPARKLIVE_VAD_EAGER_MS": "140",
                                       "SPARKLIVE_INTERIM_STT": "1"}):
            b = VoiceCallBridge("http://127.0.0.1:1")
            self.addAsyncCleanup(b.close)
            b._set_draft_window()
            self.assertEqual(b.fast_vad.eager_hangover_frames, 7)
            self.assertTrue(b._partial_enabled)
            self.assertFalse(b.perception.enabled)

    async def test_request_repeat_is_limited_to_voiced_shared_turns(self):
        p = self.p
        speech = dict(active_secs=1.25, speech_ratio=.71, voicing_pct=58)
        self.assertFalse(p.missed_speech(speech, ()))
        p.enabled = p.shared = True
        self.assertFalse(p.missed_speech({**speech, "active_secs":.25}, ()))
        self.assertFalse(p.missed_speech(speech, (Cue("audio","event","laugh",.98,time.monotonic()),)))
        self.assertTrue(p.missed_speech(speech, ()))
        self.assertFalse(p.missed_speech(speech, ()))
        self.b.forget_call()
        self.assertTrue(p.missed_speech(speech, ()))

    async def test_rolling_event_window_has_backpressure_and_revocation(self):
        p = self.p
        p.enabled = p.rolling = True
        pending = asyncio.get_running_loop().create_future()
        seen = []
        def schedule(pcm, serial, stamp):
            seen.append((pcm, serial))
            return pending
        for _ in range(8):
            p.next_event = 0.
            p.listen(b"ab"*16000, False, schedule=schedule)
        self.assertEqual(len(seen), 1)
        self.assertLessEqual(len(p.recent), 128000)
        p.listen(b"ab"*160, True)
        self.assertNotEqual(seen[0][1], p.serial)
        self.assertFalse(p.recent)
        pending.cancel()

    async def test_empty_padded_speech_retries_without_changing_good_text(self):
        from bridge.call_session import pcm16k_to_wav
        from unittest.mock import MagicMock
        self.p.enabled = True
        pcm = b"ab" * 16000
        padded = pcm16k_to_wav(bytes(6400) + pcm + bytes(6400))
        response = AsyncMock()
        response.status = 200
        response.json.side_effect = [{"text":""}, {"text":"Back"}, {"text":"First"}]
        with patch.object(self.b, "_session", new_callable=AsyncMock) as session:
            session.return_value = MagicMock()
            post = session.return_value.post
            post.return_value.__aenter__.return_value = response
            self.assertEqual((await self.b._read(padded, 15))["text"], "Back")
            self.assertEqual(post.call_args.kwargs["data"], pcm16k_to_wav(pcm))
            self.assertEqual((await self.b._read(padded, 15))["text"], "First")
            self.assertEqual(post.call_count, 3)
            self.assertEqual(post.call_args.kwargs["params"]["perception"], "1")

    async def test_ambient_onset_survives_vad_but_never_playback(self):
        p = self.p
        p.enabled = p.rolling = True
        p.listen(b"ab"*16000, False)
        p.begin()
        self.assertEqual(len(p.recent), 12800)
        p.listen(b"ab"*160, True)
        self.assertFalse(p.recent)

    async def test_external_adapter_does_not_receive_gallery_names(self):
        p = self.p
        p.enabled = True
        note = p.describe("", (Cue("audio","speaker","Sky",.88,time.monotonic()),))
        system, kw = self.b._split_prompt_context(identity="", social_note=note, bg_ctx="")
        self.assertNotIn("Sky", system + str(kw))

    async def test_conflicting_event_evidence_is_withheld(self):
        self.p.enabled = True
        cues = (Cue("audio", "event", "laugh", .99, 1), Cue("audio", "event", "sigh", 2.5, 1))
        self.assertEqual("", self.p.describe("", cues, 2))
        self.p.event(cues[0])
        self.p.event(Cue("audio", "event", "sigh", 2.5, .5))
        self.assertIn("laugh", self.p.describe("", (), 2))
