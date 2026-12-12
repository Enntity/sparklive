# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SparkLive embodiment layer (splitter, registers, prosody EMA, vision mirror)."""

import unittest

from bridge.embodiment import (
    EmbodimentDirector,
    HumanProsodyTracker,
    StreamingSentenceSplitter,
    clean_speakable_text,
)


class EmbodimentTests(unittest.TestCase):
    def test_streaming_splitter_handles_abbreviations_and_whisper_isolation(self):
        sp = StreamingSentenceSplitter(first_min_chars=18)
        out = []
        for tok in ["Hey Dr. ", "Smith, ", "it is 3.5 ", "seconds! ", "Now ", "<whisper>", "keep it quiet.", "</whisper>"]:
            out.extend(sp.push(tok))
        out.extend(sp.flush())
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], "Hey Dr. Smith, it is 3.5 seconds!")
        self.assertEqual(out[1], "Now")
        self.assertEqual(out[2], "[whispering] keep it quiet.")

    def test_clean_speakable_strips_markdown_preserves_drama_cues(self):
        txt = clean_speakable_text("[laughs] **Awesome** work on `foo()`! See [docs](https://example.com).")
        self.assertEqual(txt, "[laughs] Awesome work on foo()! See docs.")

    def test_register_steering_priority_hierarchy(self):
        d = EmbodimentDirector()
        # 1. Explicit inline tag wins
        p1 = d.plan_segment("[whispering] Hey, are you awake?", explicit_tone="excited", knee_tone="playful")
        self.assertEqual(p1.voice_register, "soft")
        self.assertEqual(p1.source, "inline-cue")

        # 2. Explicit tone beats knee_tone
        p2 = d.plan_segment("Okay, checking that now.", explicit_tone="thoughtful", knee_tone="excited")
        self.assertEqual(p2.voice_register, "thoughtful")
        self.assertEqual(p2.source, "explicit-tone")

        # 3. Pragmatic exclamation catches short punchy greetings even with neutral knee
        p3 = d.plan_segment("Hey there he is!", knee_tone="neutral")
        self.assertEqual(p3.voice_register, "excited")
        self.assertTrue(p3.text.startswith("[excited]"))

        # 4. SparkScore knee_tone steers neutral prose
        p4 = d.plan_segment("Yeah, I see what you mean.", knee_tone="soft")
        self.assertEqual(p4.voice_register, "soft")
        self.assertEqual(p4.source, "sparkscore-tone")

        # 5. Soft mirror baseline catches resting neutral prose
        p5 = d.plan_segment("Yeah, sounds good.", mirror_register="playful")
        self.assertEqual(p5.voice_register, "playful")
        self.assertEqual(p5.source, "mirror-playful")

    def test_prosody_tracker_calibrates_after_3_turns_and_suppresses_normal_speech_noise(self):
        tr = HumanProsodyTracker()
        t = 1000.0
        for i in range(3):
            t += 5.0
            obs = tr.observe(
                {
                    "rms_db": -23.0,
                    "brightness_db": -6.0,
                    "f0_median_hz": 132.0,
                    "f0_range_st": 9.4,
                    "f0_end_rise_st": -0.5,
                    "voicing_pct": 85.0,
                    "active_secs": 2.0,
                    "words_per_sec": 5.0,
                },
                text="Yeah that looks great to me.",
                now_s=t,
            )
            assert obs is not None
            self.assertFalse(obs.calibrated)
            self.assertEqual(obs.tags, [])
            self.assertEqual(obs.mind_phrases, [])

        # Turn 4: Genuine loud animated burst
        t += 5.0
        burst = tr.observe(
            {
                "rms_db": -17.5,
                "brightness_db": -2.5,
                "f0_median_hz": 172.0,
                "f0_range_st": 15.0,
                "f0_end_rise_st": 4.5,
                "voicing_pct": 88.0,
                "active_secs": 1.8,
                "words_per_sec": 7.6,
            },
            text="Whoa it actually worked on the first try!",
            now_s=t,
        )
        assert burst is not None
        self.assertTrue(burst.calibrated)
        self.assertIn("louder/emphatic", burst.tags)
        self.assertIn("elevated pitch", burst.tags)
        self.assertIn("extra animated pitch", burst.tags)

        # Turn 5: Whisper does not pollute EMA baseline
        prev_samples = tr.samples
        t += 5.0
        wh = tr.observe(
            {
                "rms_db": -32.0,
                "brightness_db": -1.5,
                "f0_median_hz": 0.0,
                "f0_range_st": 0.0,
                "f0_end_rise_st": 0.0,
                "voicing_pct": 12.0,
                "active_secs": 1.3,
                "words_per_sec": 2.2,
            },
            text="hey quiet",
            now_s=t,
        )
        assert wh is not None
        self.assertIn("whispered/breathy", wh.tags)
        self.assertEqual(tr.samples, prev_samples)

    def test_energy_follows_the_scorer_and_is_passed_on_when_it_moves(self):
        from bridge.embodiment import ENERGY_QUESTION

        d = EmbodimentDirector()
        top = len(ENERGY_QUESTION["criteria"]) - 1
        self.assertEqual(d.energy, 0.5)
        # an even moment is no news
        self.assertIsNone(d.observe_energy({"score": top / 2}))
        # a lively one moves the level halfway there, and that is worth telling the engine
        self.assertEqual(d.observe_energy({"score": top}), 0.75)
        self.assertEqual(d.observe_energy({"score": top}), 0.875)
        # a small drift is kept to ourselves until it adds up
        self.assertIsNone(d.observe_energy({"score": top * 0.8}))
        # a quiet stretch brings it down again
        self.assertLess(d.observe_energy({"score": 0}), 0.5)
        # no answer, no change
        before = d.energy
        self.assertIsNone(d.observe_energy(None))
        self.assertIsNone(d.observe_energy({"choice": "warm"}))
        self.assertEqual(d.energy, before)
        d.reset()
        self.assertEqual(d.energy, 0.5)

    def test_vision_mirror_cooldown_and_confidence_gate(self):
        d = EmbodimentDirector()
        # Low-confidence emotion rejected
        self.assertIsNone(d.record_vision({"person_present": True, "emotion": "laughing", "emotion_confidence": 0.25}, now_s=100.0))
        self.assertIsNone(d.fresh_vision_emotion(now_s=101.0))

        # High-confidence smile triggers mirror once, then respects cooldown
        self.assertEqual(d.record_vision({"person_present": True, "emotion": "smiling", "emotion_confidence": 0.78}, now_s=105.0), "smile")
        self.assertIsNone(d.record_vision({"person_present": True, "emotion": "smiling", "emotion_confidence": 0.80}, now_s=110.0))
        self.assertEqual(d.record_vision({"person_present": True, "emotion": "tired", "emotion_confidence": 0.75}, now_s=118.0), "warm")
        note = d.format_bot_context_note(now_s=119.0)
        self.assertIn("without announcing or narrating", note)
        self.assertIn("looks tired", note)


if __name__ == "__main__":
    unittest.main()
