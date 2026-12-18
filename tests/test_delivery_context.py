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

    def test_carry_is_semantic_and_never_repeats_a_sound(self):
        for mood, cue, response in (
            ("playful", "[playful]", "He played everyone. Classic."),
            ("playful", "[playful]", "She brought her own trophy. Pure genius."),
            ("excited", "[excited]", "You actually pulled it off."),
            ("thoughtful", "[thoughtful]", "Maybe that was the point."),
            ("curious", "[curious]", "So that was the trick."),
            ("soft", "[softly]", "That tiny sound."),
            ("soft", "[softly]", "That specific little clink, yeah."),
        ):
            with self.subTest(mood=mood, text=response):
                p = self.plan(mood, response)
                self.assertEqual((p.voice_register, p.text, p.source), (mood, f"{cue} {response}", "reply-followup"))
        for mood in ("warm", "whisper", "unknown", ""):
            self.assertEqual(self.plan(mood, "He did.").voice_register, "warm")

    def test_short_facts_subject_changes_actions_and_tool_boundaries(self):
        for mood in MOODS:
            for words in ("It starts at six.", "She opens at noon.", "The price is $12.", "He arrives tomorrow.",
                          "It's on the table.", "I'll check that.", "It's a classic guitar."):
                self.assertEqual(self.plan(mood, words).voice_register, "warm", (mood, words))
            for role in ("research", "result", "workspace_shell", "restyle_chart"):
                self.assertEqual(self.plan(mood, "You actually did.", role=role).voice_register, "warm")
            for caller in ("Anyway, something else.", "By the way, how is the garden?", "Can you check that?"):
                self.assertEqual(self.plan(mood, "He actually did.", caller=caller).voice_register, "warm")
            self.assertEqual(self.plan(mood, "[normal] He actually did.").voice_register, "warm")
            self.assertEqual(self.plan(mood, "[whispering] He actually did.").voice_register, "whisper")
            self.assertEqual(self.plan(mood, "He actually did.", explicit_tone="neutral").voice_register, "warm")
            self.assertEqual(self.plan(mood, "He actually did.", explicit_tone="curious").voice_register, "curious")
        self.assertEqual(self.plan("playful", "He really did.", caller="He was in the hospital.").voice_register, "warm")
        self.assertEqual(self.plan("excited", "She actually lost her job.", caller="She got fired.").voice_register, "warm")
        self.assertEqual(self.plan("playful", "I'm sorry.").voice_register, "soft")
        self.assertEqual(self.plan("soft", "You did it!").voice_register, "excited")
        self.assertEqual(self.plan("thoughtful", "How did they do that?").voice_register, "curious")
        self.assertEqual(self.plan("playful", "He actually did.", knee_tone="soft", directed=True).voice_register, "soft")

    def test_reaction_to_the_same_person_requires_evidence_in_this_turn(self):
        for mood, caller, reply in (
            ("playful", "And she wrote back.", "Oh, she played right along."),
            ("playful", "She had to pay them back.", "She got exposed as a fraud mid-show."),
            ("soft", "I showed him the old picture.", "He kept it all this time."),
            ("thoughtful", "I wrote back to my old teacher.", "You made peace with it."),
            ("curious", "They went inside.", "They took the other door."),
            ("excited", "The judges loved her.", "She won the whole thing."),
        ):
            with self.subTest(mood=mood, reply=reply):
                self.assertEqual(self.plan(mood, reply, caller).source, "reply-followup")
                self.assertNotEqual(self.plan(mood, reply, "The phone rang.").source, "reply-followup")
        for caller, reply in (
            ("She went too.", "She arrived yesterday."),
            ("She left.", "She lost her job."),
            ("I miss them.", "They made the best team."),
            ("How did he get there?", "He took the train."),
            ("He came by bus.", "He took the train at noon."),
        ):
            self.assertNotEqual(self.plan("playful", reply, caller).source, "reply-followup")

    def test_evaluation_of_a_story_differs_from_identifying_an_object(self):
        for mood in MOODS:
            for text in ("Okay that's a whole little universe right there.", "That's a good idea.",
                         "That was a bold move.", "Now that’s the best part.", "It's a lovely thought."):
                self.assertEqual(self.plan(mood, text).source, "reply-followup", (mood, text))
            for text in ("That's a chair.", "That's a whole number, 12.", "It's in the kitchen.",
                         "That was a green house.", "That's a great price.", "That is my answer."):
                self.assertNotEqual(self.plan(mood, text).source, "reply-followup", (mood, text))
        self.assertNotEqual(self.plan("playful", "That's really painful.").source, "reply-followup")

    def test_expiry_and_avatar_boundary(self):
        with patch("bridge.embodiment.time.monotonic", return_value=10):
            self.director.remember_delivery("alex", "playful")
        with patch("bridge.embodiment.time.monotonic", return_value=21.99):
            self.assertEqual(self.director.recent_delivery("alex", "And then..."), "playful")
            self.assertEqual(self.director.recent_delivery("pat", "And then..."), "")
        with patch("bridge.embodiment.time.monotonic", return_value=22):
            self.assertEqual(self.director.recent_delivery("alex", "And then..."), "")

    def test_a_confident_neutral_vote_vetoes_a_carry_but_late_or_weak_does_not(self):
        for status, choice, confidence, prior in (("ready", "warm", .9, ""), ("ready", "curious", .4518, "playful"),
                                                  ("pending", "", 0, "playful"), ("busy", "", 0, "playful")):
            d = DraftTone(status=status, choice=choice, confidence=confidence, prior="playful")
            self.assertEqual(d.freeze(), "")
            self.assertEqual(d.prior, prior)
            d.status, d.choice, d.confidence = "ready", "warm", .99
            self.assertEqual(d.freeze(), "")
            self.assertEqual(d.prior, prior)

    def test_same_intent_honors_two_different_studio_profiles(self):
        bridge = VoiceCallBridge("http://engine")
        bridge.adapter = SimpleNamespace(is_lite=False, is_local_glitter=True)
        bridge.config["voice_consistency_mode"] = "anchored"
        bridge.voice_profiles = {"alex": (MOODS, set()), "pat": (set(), MOODS)}
        for name, expected in (("alex", "playful"), ("pat", "warm")):
            self.assertTrue(bridge._direction_enabled(name))
            p = self.plan("playful", "He actually did.")
            p = bridge._finalize_speech_plan(p, entity=name)
            self.assertEqual((p.voice_register, p.text), (expected, "[playful] He actually did."))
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
