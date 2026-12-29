# SPDX-License-Identifier: Apache-2.0
"""A reaction may carry the previous mood, never the previous action or audio."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bridge.call_session import DraftTone, VoiceCallBridge
from bridge.embodiment import EmbodimentDirector
from studio.delivery import MOODS


class DeliveryContext(unittest.TestCase):
    def setUp(self):
        self.director = EmbodimentDirector()

    def plan(self, previous, text, caller="And that's what happened.", **kw):
        self.director.remember_delivery("alex", previous)
        recent = self.director.recent_delivery("alex", caller)
        return self.director.plan_segment(
            text, recent_tone=recent, caller_text=caller, reply_role=kw.pop("role", "reply"), **kw,
        )

    def test_full_runtime_defaults_to_bank_two_and_respects_the_classifier_switch(self):
        bridge = SimpleNamespace(adapter=SimpleNamespace(name="enntity-runtime", info={}), config={})
        self.assertEqual(VoiceCallBridge._runtime_classifier(bridge), "qwen4-bank2")
        bridge.adapter.info["classifier"] = False
        self.assertIs(VoiceCallBridge._runtime_classifier(bridge), False)
        bridge.adapter.name = "other"
        self.assertIsNone(VoiceCallBridge._runtime_classifier(bridge))

    def test_carry_is_input_only_to_classifier_never_a_rule_for_speaking(self):
        for caller in ("Anyway, something terrible happened.", "It was funny!", "123", "言語"):
            for words in ("He played everyone. Classic.", "You did it!", "Sorry.", "What?", "42."):
                with self.subTest(caller=caller, words=words):
                    plan = self.plan("playful", words, caller)
                    self.assertEqual((plan.text, plan.source), (words, "default-warm"))
                    self.assertEqual(self.director.recent_delivery("alex", caller), "playful")
                    plan = self.plan("playful", words, caller, directed=True, knee_tone="soft")
                    self.assertEqual((plan.text, plan.source), ("[softly] " + words, "q4-tone"))

    def test_expiry_and_avatar_boundary(self):
        with patch("bridge.embodiment.time.monotonic", return_value=10):
            self.director.remember_delivery("alex", "playful")
        with patch("bridge.embodiment.time.monotonic", return_value=21.99):
            self.assertEqual(self.director.recent_delivery("alex", "And then..."), "playful")
            self.assertEqual(self.director.recent_delivery("pat", "And then..."), "")
        with patch("bridge.embodiment.time.monotonic", return_value=22):
            self.assertEqual(self.director.recent_delivery("alex", "And then..."), "")

    def test_frozen_vote_uses_the_model_choice_only_when_ready(self):
        for status, choice, confidence, prior in (("ready", "warm", .9, ""), ("ready", "curious", .4518, "playful"),
                                                  ("pending", "", 0, "playful"), ("busy", "", 0, "playful")):
            d = DraftTone(status=status, choice=choice, confidence=confidence, prior="playful")
            self.assertEqual(d.freeze(), "curious" if choice == "curious" else "")
            self.assertEqual(d.prior, prior)
            d.status, d.choice, d.confidence = "ready", "warm", .99
            self.assertEqual(d.freeze(), "curious" if choice == "curious" else "")
            self.assertEqual(d.prior, prior)

    def test_same_intent_honors_two_different_studio_profiles(self):
        bridge = VoiceCallBridge("http://engine")
        bridge.adapter = SimpleNamespace(is_lite=False, is_local_glitter=True)
        bridge.config["voice_consistency_mode"] = "anchored"
        bridge.voice_profiles = {"alex": (MOODS, set()), "pat": (set(), MOODS)}
        for name, expected in (("alex", "playful"), ("pat", "warm")):
            self.assertTrue(bridge._direction_enabled(name))
            p = self.plan("playful", "He actually did.", knee_tone="playful", directed=True)
            p = bridge._finalize_speech_plan(p, entity=name)
            self.assertEqual((p.voice_register, p.text), (expected, "[smiling] He actually did."))
            self.assertTrue(p.reset_conversation)
            self.assertFalse(p.continue_conversation or p.record_history)

    def test_plain_text_shortcut_keeps_markup_and_unicode_handling(self):
        from bridge.embodiment import clean_speakable_text

        for raw, clean in (
            ("  Well,   there\nwe go. ", "Well, there we go."),
            ("[smiling] That's **wild**.", "[smiling] That's wild."),
            ("<whisper>away</whisper>", "[whispering] away [normal]"),
            ("Here's [that](https://example.org).", "Here's that."),
            ("I’m in! 🎉", "I’m in!"),
        ):
            self.assertEqual(clean_speakable_text(raw), clean)
