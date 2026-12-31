# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bridge.call_session import VoiceCallBridge
from bridge.embodiment import EmbodimentDirector
from studio.delivery import RECIPE, profile


def _make_bank(
    path: Path,
    *,
    entity: str = "vela",
    conversational: bool = True,
    mood_registers: tuple[str, ...] = ("angry", "curious", "sarcastic", "soft", "upset"),
    warm_cues: tuple[str, ...] = ("excited", "playful", "thoughtful"),
) -> Path:
    ref = {
        "transcript": "It was fine, I think I just built it up in my head.",
        "sample_rate": 44100,
        "num_frames": 3,
        "codes": [[1, 2, 3] for _ in range(10)],
    }
    registers = {"warm": ref, **{reg: ref for reg in mood_registers}}
    bank = {
        "entity": entity,
        **ref,
        "registers": registers,
        "delivery": {
            "recipe": RECIPE,
            "registers": list(mood_registers),
            "warm_cues": list(warm_cues),
            "conversational": conversational,
        },
    }
    out = path / f"{entity}_voice_ref.json"
    out.write_text(json.dumps(bank))
    return out


class ConversationalVoiceTests(unittest.TestCase):
    def test_profile_reads_conversational_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = _make_bank(Path(td), entity="vela", conversational=True)
            prof = profile(f)
            self.assertIsNotNone(prof)
            self.assertTrue(prof.conversational)

            f2 = _make_bank(Path(td), entity="mira", conversational=False)
            prof2 = profile(f2)
            self.assertIsNotNone(prof2)
            self.assertFalse(prof2.conversational)

    def test_conversational_single_turn_caller_conditioning_and_mood_clips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = profile(_make_bank(Path(td), entity="vela", conversational=True))
            assert prof is not None
            sess = VoiceCallBridge.__new__(VoiceCallBridge)
            sess.config = {"max_history_frames": 80}
            sess._explicit_max_history_frames = False
            sess.voice_profiles = {"vela": prof}
            sess._drama_has_history = False
            sess._drama_last_entity = ""
            sess._drama_last_register = ""
            sess._anchored_cfg = 1.0
            sess.embodiment = EmbodimentDirector()
            sess.adapter = type("A", (), {"name": "lite", "info": {}})()

            self.assertEqual(sess._voice_consistency_mode("vela"), "conversational")
            self.assertEqual(sess._voice_consistency_mode("mira"), "single_reference")
            self.assertEqual(sess._max_history_frames("vela"), 120)
            self.assertEqual(sess._max_history_frames("mira"), 80)

            # Before hear_turn runs: warm starts cleanly without recording into history.
            plan0 = sess.embodiment.plan_segment(
                "Hey, yeah, I'm here. What are we jumping into?",
                explicit_tone="warm",
                reply_role="reply",
            )
            final0 = sess._finalize_speech_plan(plan0, entity="vela")
            self.assertEqual(final0.text, "Hey, yeah, I'm here. What are we jumping into?")
            self.assertEqual(final0.voice_register, "warm")
            self.assertAlmostEqual(final0.temperature, 0.92)
            self.assertAlmostEqual(final0.tower_temperature, 0.84)
            self.assertFalse(final0.reset_conversation)
            self.assertFalse(final0.continue_conversation)
            self.assertFalse(final0.record_history)
            self.assertEqual(final0.max_history_frames, 120)

            # Once _hear_caller_turn populates caller audio, warm turns condition on caller audio
            # without self-recording (preventing tempo rushing or slow lock-in).
            sess._drama_has_history = True
            sess._drama_last_entity = "vela"
            plan_w2 = sess.embodiment.plan_segment("Yeah, totally makes sense.", explicit_tone="warm", reply_role="reply")
            final_w2 = sess._finalize_speech_plan(plan_w2, entity="vela")
            self.assertEqual(final_w2.voice_register, "warm")
            self.assertFalse(final_w2.reset_conversation)
            self.assertTrue(final_w2.continue_conversation)
            self.assertFalse(final_w2.record_history)
            sess._note_drama_spoken("vela", final_w2)
            self.assertTrue(sess._drama_has_history)

            # Thoughtful stays on the 10.5s warm conversational ref with [thoughtful] cue (not the slow 2.4s clip).
            plan_th = sess.embodiment.plan_segment(
                "Honestly, I would look at what breaks under load first.",
                explicit_tone="thoughtful",
                reply_role="reply",
            )
            final_th = sess._finalize_speech_plan(plan_th, entity="vela")
            self.assertEqual(final_th.text, "[thoughtful] Honestly, I would look at what breaks under load first.")
            self.assertEqual(final_th.voice_register, "warm")
            self.assertFalse(final_th.reset_conversation)
            self.assertFalse(final_th.continue_conversation)
            self.assertFalse(final_th.record_history)

            # Curious, soft, sarcastic, angry, upset use their calibrated warmed clips cleanly.
            for tone, exp_reg, exp_prefix in (
                ("curious", "curious", "[curious] "),
                ("concerned", "soft", "[gently] "),
                ("sarcastic", "sarcastic", "[sarcastic] "),
            ):
                p = sess.embodiment.plan_segment("Test line.", explicit_tone=tone, reply_role="reply")
                f = sess._finalize_speech_plan(p, entity="vela")
                self.assertEqual(f.voice_register, exp_reg)
                self.assertEqual(f.text, f"{exp_prefix}Test line.")
                self.assertFalse(f.reset_conversation)
                self.assertFalse(f.continue_conversation)
                self.assertFalse(f.record_history)

            # Playful & excited use cues over warm chatref cleanly.
            plan_play = sess.embodiment.plan_segment(
                "No way you told them that.",
                knee_tone="playful",
                directed=True,
                reply_role="reply",
            )
            final_play = sess._finalize_speech_plan(plan_play, entity="vela")
            self.assertEqual(final_play.text, "[smiling] No way you told them that.")
            self.assertEqual(final_play.mood, "smile")
            self.assertEqual(final_play.voice_register, "warm")
            self.assertFalse(final_play.continue_conversation)

            plan_exc = sess.embodiment.plan_segment(
                "Wait, you got it? That's huge!",
                explicit_tone="excited",
                reply_role="reply",
            )
            final_exc = sess._finalize_speech_plan(plan_exc, entity="vela")
            self.assertEqual(final_exc.text, "[excited] Wait, you got it? That's huge!")
            self.assertEqual(final_exc.voice_register, "warm")
            self.assertFalse(final_exc.continue_conversation)

            # Conversational splitter keeps a normal 2-sentence reply cohesive while staying snappy.
            sp = sess._sentence_splitter("vela")
            self.assertEqual(sp.push("Okay, so they have three hearts."), [])
            self.assertEqual(sp.flush(), ["Okay, so they have three hearts."])

            # Whisper keeps clean start without wiping history.
            plan_w = sess.embodiment.plan_segment("[whispering] Don't tell anyone.", reply_role="reply")
            final_w = sess._finalize_speech_plan(plan_w, entity="vela")
            self.assertEqual(final_w.voice_register, "whisper")
            self.assertFalse(final_w.reset_conversation)
            self.assertFalse(final_w.continue_conversation)
            self.assertFalse(final_w.record_history)

            # Explicit override still wins if operator sets SPARKLIVE_MAX_HISTORY_FRAMES.
            sess._explicit_max_history_frames = True
            sess.config["max_history_frames"] = 400
            self.assertEqual(sess._max_history_frames("vela"), 400)

    def test_conversational_respects_full_bank_mood_registers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = profile(
                _make_bank(
                    Path(td),
                    entity="mira",
                    conversational=True,
                    mood_registers=("angry", "curious", "excited", "playful", "sarcastic", "soft", "thoughtful", "upset"),
                    warm_cues=(),
                )
            )
            assert prof is not None
            sess = VoiceCallBridge.__new__(VoiceCallBridge)
            sess.config = {"max_history_frames": 80}
            sess._explicit_max_history_frames = False
            sess.voice_profiles = {"mira": prof}
            sess._drama_has_history = False
            sess._drama_last_entity = ""
            sess._drama_last_register = ""
            sess._anchored_cfg = 1.0
            sess.embodiment = EmbodimentDirector()
            sess.adapter = type("A", (), {"name": "lite", "info": {}})()

            for tone, exp_reg in (("playful", "playful"), ("excited", "excited"), ("thoughtful", "thoughtful")):
                p = sess.embodiment.plan_segment("Test line.", explicit_tone=tone, reply_role="reply")
                f = sess._finalize_speech_plan(p, entity="mira")
                self.assertEqual(f.voice_register, exp_reg)
                self.assertFalse(f.continue_conversation)
                self.assertFalse(f.record_history)


if __name__ == "__main__":
    unittest.main()
