# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from bridge.call_contract import Binding
from bridge.people import People, introduction
from bridge.perception import Perception


def axis(n, i):
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.
    return v


a, b = axis(192, 0), axis(192, 1)
x, y = axis(128, 0), axis(128, 1)


def meet(book, voice=a, face=x, name="Robin"):
    for j in range(2):
        book.see(face, 2*j)
        book.see(face, 2*j+.5)
        book.commit(book.encounter(voice, book.snapshot(2*j+1), "Hi, I'm " + name + "." if not j else ""))


class PeopleTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.lite = Binding("lite", "one", "one", self.root, b"")
        self.full = Binding("full", "one", "one", self.root, b"")

    async def test_conference_seats_only_follow_committed_voice(self):
        p = Perception()
        p.people = await People.open(self.root, self.lite)
        p.identify = True

        def sample(voice):
            job = asyncio.get_running_loop().create_future()
            job.set_result(voice)
            p.begin()
            p._sample_voice(job, p.key, time.monotonic())
            return job

        def hear(voice, text):
            job = sample(voice)
            cues = p.finish(p.key, job, {}, time.monotonic(), text)
            p.commit(cues)
            return p.caller(cues)

        sample(a)
        self.assertEqual(p.preview(), {"via": "uncertain"})
        self.assertEqual(p.seats, {})
        self.assertEqual(hear(a, "I have a dog.")["caller"], 1)
        self.assertEqual(hear(b, "Hi, I'm Pat.")["caller"], 2)
        sample(a)
        self.assertEqual(p.preview(), {"caller": 1, "via": "voice"})
        self.assertIsNone(p.preview())
        self.assertEqual(hear(a, "I'm Laura."), dict(caller=1, introduced="Laura", name="Laura", via="voice"))
        self.assertEqual(hear(b, "Laura, hello.")["name"], "Pat")
        sample(a)
        p.mixed = True
        self.assertEqual(p.preview(), {"via": "uncertain"})
        p.reset()
        self.assertFalse(p.seats)
        self.assertIsNone(p.preview())

    async def test_context_before_name_and_conversation_lifetimes(self):
        for binding in [self.lite, self.full]:
            book = await People.open(self.root, binding)
            first = book.encounter(a)
            book.commit(first)
            book.commit(book.encounter(b, text="I am David."))
            self.assertNotEqual(first.track.id, book.encounter(b).track.id)
            later = book.encounter(a, text="My name is Laura.")
            self.assertEqual(later.track.id, first.track.id)
            self.assertEqual(later.name, "Laura")
            book.commit(later)
            reopened = await People.open(self.root, binding)
            if binding.kind == "lite":
                self.assertIsNone(book.path)
                self.assertFalse(reopened.tracks)
            else:
                self.assertEqual(reopened.encounter(a).name, "Laura")

    async def test_soft_cluster_never_exposes_a_notebook_key(self):
        book = People()
        book.commit(book.encounter(a, text="My name is Robin."))
        weak = .58*a + np.sqrt(1-.58**2)*b
        hit = book.encounter(weak)
        self.assertTrue(hit.returning)
        self.assertEqual(hit.public(), {"via":"uncertain"})
        self.assertEqual(book.encounter(a).public()["name"], "Robin")

    async def test_one_bounded_speech_window_preserves_legacy_duration(self):
        from bridge.acoustic_context import Verifier
        verifier = Verifier.__new__(Verifier)
        verifier.fixed_gallery = False
        verifier.vector = lambda x: x
        pcm = np.array([0]*5000 + [3276]*67000 + [0]*5000, dtype="<i2").tobytes()
        clipped = verifier.read(pcm, True)
        self.assertEqual(len(clipped), 64000)
        self.assertEqual(np.count_nonzero(clipped), 63001)
        verifier.fixed_gallery = True
        self.assertEqual(len(verifier.read(pcm, True)), 40000)
        verifier.fixed_gallery = False
        self.assertIsNone(verifier.read(np.array([-32768]+[0]*24000,dtype="<i2").tobytes(), True))

    async def test_borderline_voice_requires_independent_committed_support(self):
        book = People()
        book.commit(book.encounter(a, text="My name is Robin."))
        seed = next(iter(book.tracks.values()))
        weak = .49 * a + np.sqrt(1-.49**2) * b
        other = .49*a + .68*b + np.sqrt(1-.49**2-.68**2)*axis(192, 3)
        preview = book.encounter(weak)
        self.assertEqual(preview.public(), {"via": "uncertain"})
        self.assertEqual(book.provisional, {})
        book.commit(preview)
        book.commit(book.encounter(weak))
        self.assertIs(seed, book.tracks[seed.id])
        self.assertIsNone(book.encounter(other, text="My name is Pat.").provisional)
        with patch("bridge.people.time.monotonic", return_value=time.monotonic()+65):
            self.assertFalse(book.encounter(other).provisional[2])
        confirm = book.encounter(other)
        self.assertEqual(confirm.public(), {"via":"uncertain"})
        book.commit(confirm)
        self.assertEqual(book.tracks[seed.id].count, 3)
        self.assertEqual(book.encounter(other).public()["name"], "Robin")
        book.forget(seed.id)
        book.commit(confirm)
        self.assertFalse(book.tracks)
        self.assertEqual(introduction("And my name is Lily."), "Lily")

    async def test_name_is_not_a_merge_key(self):
        book = People()
        meet(book)
        meet(book, b, y)
        self.assertEqual(len(book.tracks), 2)
        self.assertFalse(book.encounter(a).public()["name"])
        self.assertNotEqual(book.encounter(b).track.id, book.encounter(a).track.id)
        self.assertTrue(book.encounter((a+b)/np.sqrt(2)).conflict)
        for text in ["Bob's here.", "I saw Robin.", "I'm happy.", "I'm Ready.", "I am going.", "I'm bringing the cake."]:
            self.assertFalse(introduction(text))
        self.assertEqual(introduction("My name is Jo-Anne."), "Jo-Anne")
        self.assertEqual(introduction("Hey Vela, it's Robin again."), "Robin")
        self.assertEqual(introduction("Hi, I'm Irene and I brought fruit."), "Irene")

    async def test_restart_no_payload_and_separate_bindings(self):
        book = await People.open(self.root, self.full)
        meet(book)
        other = await People.open(self.root, self.lite)
        self.assertFalse(other.tracks)
        again = await People.open(self.root, self.full)
        self.assertEqual(again.encounter(a).public()["name"], "Robin")
        self.assertEqual(again.encounter(sight=(x, 1)).public()["name"], "Robin")
        self.assertEqual(book.path.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("Hi, I'm", book.path.read_text())
        with patch("bridge.people.time.time", return_value=time.time()+181*86400):
            self.assertFalse((await People.open(self.root, self.full)).tracks)

    async def test_tentative_then_both_and_conflicts(self):
        book = People()
        book.commit(book.encounter(a, (x, 1), "Call me Robin."))
        self.assertIsNone(book.encounter(sight=(x, 2)))
        self.assertIsNone(book.encounter(sight=(y, 2)))
        book.commit(book.encounter(a, (x, 2)))
        meet(book, b, y, "Alex")
        before = dict(book.tracks)
        for event in [book.encounter(a, (y, 3)), book.encounter(b, (x, 3))]:
            self.assertEqual(event.public(), {"via": "uncertain"})
            book.commit(event)
        self.assertEqual(book.tracks, before)
        weaker = .52*a + np.sqrt(1-.52**2)*axis(192, 2)
        self.assertTrue(book.encounter(weaker).conflict)
        self.assertEqual(book.encounter(weaker, (x, 4)).public()["via"], "both")
        book.commit(book.encounter(a, None, "Actually, I'm Casey."))
        self.assertFalse(book.encounter(a).returning)
        self.assertEqual(book.encounter(b).name, "Alex")

    async def test_withdrawal_only_for_matched_track(self):
        book = People()
        meet(book)
        meet(book, b, y, "Alex")
        book.commit(book.encounter(a, (y, 10), "Forget my voice and face."))
        self.assertEqual(len(book.tracks), 2)
        book.commit(book.encounter(a, None, "Please forget my face and voice."))
        self.assertEqual(len(book.tracks), 1)
        self.assertEqual(book.encounter(b).name, "Alex")
        self.assertIsNone(book.encounter(sight=(x, 10)))

    async def test_unspeaking_face_then_paired(self):
        book = People()
        for stamp in range(4):
            book.see(x, stamp)
        self.assertEqual(book.encounter(sight=book.snapshot(4)).via, "face")
        self.assertFalse(book.snapshot(6))
        book.see(None, 4)
        self.assertFalse(book.snapshot(4))
        meet(book)
        self.assertEqual(len(book.tracks), 1)
        self.assertEqual(book.encounter(sight=(x, 5)).name, "Robin")

    async def test_recent_completed_window_never_crosses_turns(self):
        p = Perception()
        p.people = People()
        meet(p.people)
        p.begin()
        ready = asyncio.get_running_loop().create_future()
        ready.set_result(a)
        pending = asyncio.get_running_loop().create_future()
        now = time.monotonic()
        p._sample_voice(ready, p.key, now-.4)
        cues = p.finish(p.key, pending, None, now, "Hello there.")
        self.assertEqual(p.describe("", cues).observations["person"]["name"], "Robin")
        p.begin()
        cues = p.finish(p.key, pending, None, now, "Hello.")
        self.assertEqual(p.describe("", cues).observations["person"], {"via": "uncertain"})
        pending.cancel()

    async def test_drafts_late_results_camera_stop_and_mixed_voices(self):
        p = Perception()
        with patch.dict(os.environ, {"SPARKLIVE_PEOPLE": "", "SPARKLIVE_PERCEPTION": ""}), patch.object(p, "_verify"):
            await p.connect(self.full, self.root)
            await p.voice_job
        self.assertTrue(p.identify)
        p.begin()
        now = time.monotonic()
        future = asyncio.get_running_loop().create_future()
        future.set_result(a)
        cues = p.finish(p.key, future, None, now, "Hi, I'm Robin.")
        self.assertFalse(p.people.tracks)
        preview = p.describe("", cues).observations
        self.assertFalse(preview["person"]["familiar"])
        self.assertEqual(preview["cues"], [])
        self.assertNotIn("vector", json.dumps(preview))
        self.assertEqual(preview, p.describe("", p.finish(p.key, future, None, now, "Hi, I'm Robin.")).observations)
        p.people.clear_camera()
        p.commit(cues)
        self.assertFalse(p.people.tracks)
        p.begin()
        p.first_voice = b
        p.commit(p.finish(p.key, future, None, now, "Hi, I'm Robin."))
        self.assertFalse(p.people.tracks)
        p.begin()
        late = asyncio.get_running_loop().create_future()
        p.commit(p.finish(p.key, late, None, now, "Hi, I'm Robin."))
        late.set_result(a)
        await asyncio.sleep(0)
        self.assertEqual(len(p.people.tracks), 1)
        p.begin()
        late = asyncio.get_running_loop().create_future()
        book = p.people
        p.commit(p.finish(p.key, late, None, now, "I'm Alex."))
        p.reset()
        late.set_result(b)
        await asyncio.sleep(0)
        self.assertEqual(len(book.tracks), 1)
        await asyncio.wrap_future(book.last_save)
