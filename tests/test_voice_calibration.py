# SPDX-License-Identifier: Apache-2.0
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from bridge.call_session import VoiceCallBridge
from studio import builder
from studio.calibration import PERFORMED, SCRIPTS, calibrate, contour, mint_bank, score
from bridge.embodiment import OWN_TONES
from studio.delivery import Profile, MOODS, RECIPE, SAMPLER, profile


def tone(notes):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        for hz in notes:
            f.writeframes((np.sin(2 * np.pi * hz * np.arange(6400) / 16000) * 6000).astype("<i2").tobytes())
    return out.getvalue()


def codes(n):
    return [[n] * 6 for _ in range(10)]


class Calibration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.bank = root / "alex_voice_ref.json"
        self.seed = root / "voice" / "reference.wav"
        self.out = self.seed.parent / "registers"
        self.seed.parent.mkdir()
        self.seed.write_bytes(tone([160] * 5))
        builder._write_voice_ref_json(self.bank, entity="alex", transcript="A warm voice.", codes=codes(2))
        self.original = self.bank.read_bytes()
        self.loads = []
        self.samples = []

    def engine(self):
        def load(base, slug, file, root):
            self.loads.append(json.loads(file.read_bytes()))

        def synth(base, payload, expected_key):
            self.samples.append(payload)
            key = payload["voice_register"]
            self.assertEqual(expected_key, f"alex:{key}")
            self.assertFalse(payload["continue_conversation"] or payload["record_history"])
            self.assertTrue(payload["reset_conversation"])
            self.assertIn({k: payload[k] for k in SAMPLER}, (SAMPLER, {**SAMPLER, **PERFORMED}))
            self.words = payload["input"].split("] ")[-1]
            # The first source wins alone. Only the other carries its stress into both new lines.
            lively = key == "audition1" or payload["seed"] == 9903
            return tone([190, 235 if lively else 180, 230 if lively else 176, 191, 153]), codes(4)

        def heard(base, wav):
            return {"text": getattr(self, "words", "A warm voice."), "words_per_sec": 3.5}

        for target, func in (("studio.calibration._load", load), ("studio.builder._hears", heard),
                             ("studio.builder._synth_drama3_with_codes", synth),
                             ("studio.builder.encode_voice", lambda url, wav: codes(88))):
            patcher = patch(target, func)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_stressed_syllable_beats_flat_with_same_landing_for_different_speakers(self):
        for base in (120, 210):
            def value(peak):
                m = contour(tone([base, base * peak, base * peak, base, base * 0.75]))
                return score("excited", {**m, "said": 1, "dur": 2, "rms": -20, "pace": 3},
                             {"hz": base, "pace": 3})
            self.assertGreater(value(1.26), value(0.95))

    def test_brief_exclamation_can_lift_nearly_an_octave_without_moving_the_anchor(self):
        main = {"hz": 200, "pace": 4}
        m = dict(dur=1.45, rms=-17, said=1, voiced=.55, hz=355, span=5, accent=3, pace=3.6)
        self.assertGreater(score("excited", m, main), 0)
        self.assertIsNone(score("excited", {**m, "dur": 4}, main))
        self.assertIsNone(score("excited", {**m, "hz": 410}, main))
        self.assertIsNone(score("excited", {**m, "said": .5}, main))

    def test_studio_default_new_avatar_runs_every_listening_test(self):
        self.engine()
        root = self.bank.parent
        def face(*a, **kw):
            (root / "alex_wander_bank.safetensors").touch()
        with patch.object(builder, "compile_minimal_bank_via_glitter", face), patch.object(
            builder, "_http_json", return_value={"ok": True}
        ), patch("studio.motions.MotionForgeManager.give_speech", return_value=False):
            result = builder.build_avatar_pack(
                name="Alex", packs_root=root, banks_dir=root, portrait_bytes=b"sample",
                voice_wav_bytes=tone([160] * 12), voice_ref_text="A warm voice.", activate=True,
            )
        self.assertTrue(result.activated)
        self.assertEqual(result.warnings, [])
        manifest = json.loads((root / "alex-avatar/voice/registers/registers.json").read_bytes())
        self.assertEqual(set(manifest["calibration"]["moods"]), MOODS)
        self.assertEqual(profile(self.bank)[0] | profile(self.bank)[1], MOODS)
        self.assertEqual(json.loads(self.bank.read_bytes())["codes"], codes(88))

    def test_a_new_portrait_gets_its_own_painted_faces_and_a_face_to_speak_with(self):
        self.engine()
        root, asked = self.bank.parent, []
        faces = root / "alex-avatar/identity/faces"
        faces.mkdir(parents=True)
        (faces / "soft.png").write_bytes(b"somebody else")

        def face(*a, **kw):
            (root / "alex_wander_bank.safetensors").touch()

        def speech(manager, slug):
            asked.append((slug, faces.exists()))
            raise RuntimeError("no painting showed the mouth open")

        with patch.object(builder, "compile_minimal_bank_via_glitter", face), patch.object(
            builder, "_http_json", return_value={"ok": True}
        ), patch("studio.motions.MotionForgeManager.give_speech", speech):
            result = builder.build_avatar_pack(
                name="Alex", packs_root=root, banks_dir=root, portrait_bytes=b"sample",
                voice_wav_bytes=tone([160] * 12), voice_ref_text="A warm voice.", activate=True,
            )
        self.assertEqual(asked, [("alex", False)])
        self.assertTrue(result.activated)  # it still has a face and a voice
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("own mouth", result.warnings[0])

    def test_transfer_wins_and_reloads_the_tested_codes(self):
        self.engine()
        result = mint_bank("http://engine", "alex", self.bank, self.seed, self.out, moods=["excited"])
        bank = json.loads(self.bank.read_bytes())
        manifest = json.loads((self.out / "registers.json").read_bytes())
        row = manifest["calibration"]["moods"]["excited"]
        self.assertEqual(row["winner"], "9956")
        self.assertEqual(self.loads[-2], json.loads(self.original))
        self.assertEqual(self.loads[-1], bank)
        self.assertEqual(bank["codes"], bank["registers"]["warm"]["codes"])
        self.assertEqual(bank["registers"]["excited"]["codes"], codes(88))
        self.assertEqual(bank["registers"]["excited"]["transcript"], SCRIPTS["excited"][1])
        self.assertNotIn(str(self.seed.parent), json.dumps(manifest))
        self.assertNotIn("codes", manifest["registers"]["excited"])
        self.assertEqual(result["delivery"], bank["delivery"])
        self.assertEqual(profile(self.bank), ({"excited"}, set()))
        self.assertEqual(len(self.samples), 12)

    def test_standalone_export_does_not_write_to_parent(self):
        self.engine()
        sibling = self.bank.parent / "reference.wav"
        sibling.write_bytes(b"unrelated")
        dest = self.bank.parent / "samples"
        builder.mint_expressive_voice_registers("http://engine", "alex", self.seed, "A warm voice.",
                                               dest, bank_path=self.bank)
        self.assertEqual(sibling.read_bytes(), b"unrelated")
        self.assertEqual((dest / "warm.wav").read_bytes(), self.seed.read_bytes())
        self.assertEqual(self.bank.read_bytes(), self.original)

    def test_wrong_words_are_disqualified_and_warm_is_available(self):
        self.engine()
        with patch("studio.builder._hears", return_value={"text": "Some other sentence"}):
            bank, _, report = calibrate("http://engine", "alex", self.bank, self.seed, moods=["soft"])
        self.assertEqual(report["moods"]["soft"]["winner"], "fallback")
        self.assertEqual(bank["delivery"]["registers"], [])
        self.assertEqual(bank["registers"]["soft"], bank["registers"]["warm"])

    def test_cancelled_audition_restores_installed_voice_and_removes_scratch(self):
        self.engine()
        with patch("studio.builder._synth_drama3_with_codes", side_effect=RuntimeError("cancelled")):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                mint_bank("http://engine", "alex", self.bank, self.seed, self.out)
        self.assertEqual(self.loads[-1], json.loads(self.original))
        self.assertEqual(self.bank.read_bytes(), self.original)
        self.assertFalse(list(self.bank.parent.glob(".audition-*")))
        self.assertFalse(self.out.exists())

    def test_failed_publication_rolls_back_and_does_not_lose_approved_voice(self):
        self.engine()
        loads = []
        def load(base, slug, file, root):
            obj = json.loads(file.read_bytes())
            loads.append(obj)
            if "delivery" in obj:
                raise RuntimeError("engine unavailable")
        with patch("studio.calibration._load", load):
            with self.assertRaisesRegex(RuntimeError, "engine unavailable"):
                mint_bank("http://engine", "alex", self.bank, self.seed, self.out, moods=["excited"])
        self.assertEqual(loads[-1], json.loads(self.original))
        self.assertEqual(self.bank.read_bytes(), self.original)
        self.assertFalse((self.out / "registers.json").exists())

    def test_legacy_unknown_or_incomplete_policy_stays_anchored(self):
        self.assertIsNone(profile(self.bank))
        bank = json.loads(self.original)
        bank["registers"] = {"warm": bank.copy()}
        for recipe in ("other", RECIPE):
            bank["delivery"] = {"recipe": recipe, "registers": ["missing", "soft", "warm"]}
            self.bank.write_text(json.dumps(bank))
            self.assertIsNone(profile(self.bank))


class PackDirection(unittest.TestCase):
    def setUp(self):
        self.b = VoiceCallBridge("http://127.0.0.1:1")
        self.b.adapter = SimpleNamespace(is_lite=False, is_local_glitter=True)
        self.b.config["voice_consistency_mode"] = "anchored"
        self.b.voice_profiles["alex"] = (MOODS - {"soft"}, {"soft"})

    def plan(self, entity, text, **kw):
        p = self.b.embodiment.plan_segment(text, reply_role="reply" if self.b._direction_enabled(entity) else "", **kw)
        return self.b._finalize_speech_plan(p, entity=entity)

    def test_calibration_is_per_avatar_and_cue_only_is_clean(self):
        self.assertEqual(self.plan("legacy", "You did it!").voice_register, "warm")
        self.assertEqual(self.plan("alex", "You did it!", knee_tone="excited", directed=True).voice_register, "excited")
        self.b._note_drama_spoken("alex", self.plan("alex", "I'll see you there."))
        plan = self.plan("alex", "I'm sorry.", knee_tone="soft", directed=True)
        self.assertEqual((plan.voice_register, plan.text), ("warm", "[softly] I'm sorry."))
        self.assertFalse(plan.record_history or plan.continue_conversation)
        self.assertTrue(plan.reset_conversation)
        self.assertEqual({k: getattr(plan, k) for k in SAMPLER}, SAMPLER)
        self.assertEqual(self.plan("alex", "[normal] You did it!").voice_register, "warm")
        self.assertEqual(self.plan("alex", "[whispering] Wait.").voice_register, "whisper")

    def test_an_avatar_whose_bank_asks_for_it_speaks_its_moods_from_their_own_clips(self):
        self.b.config["voice_consistency_mode"] = ""
        own = Profile((MOODS, frozenset()))
        own.mood_clips = True
        self.b.voice_profiles.update(mira=own, vela=Profile((MOODS, frozenset())))
        for entity, register, text in (("mira", "excited", "[excited] You did it!"), ("vela", "warm", "[thrilled] You did it!")):
            plan = self.plan(entity, "You did it!", knee_tone="excited", directed=True)
            self.assertEqual((plan.voice_register, plan.text), (register, text))
        self.b.config["voice_consistency_mode"] = "single_reference"  # the gateway's own setting is for everybody
        self.assertEqual(self.plan("mira", "You did it!", knee_tone="excited", directed=True).voice_register, "warm")

    def test_single_reference_keeps_the_speaker_and_directs_automatic_cues(self):
        self.b.config["voice_consistency_mode"] = "single_reference"
        self.assertEqual(self.b._voice_policy("alex"), (OWN_TONES.keys(), MOODS))
        self.b.voice_profiles["old"] = Profile((frozenset({"soft"}), frozenset()))  # calibrated before there were these
        for tone in OWN_TONES:  # a cue barely changes the main voice for these, so they have recordings
            plan = self.plan("alex", "Oh, great.", explicit_tone=tone)
            self.assertEqual((plan.voice_register, plan.text), (tone, f"[{tone}] Oh, great."))
            plan = self.plan("old", "Oh, great.", explicit_tone=tone)
            self.assertEqual((plan.voice_register, plan.text), ("warm", f"[{tone}] Oh, great."))
        self.b._drama_has_history = True
        self.b._drama_last_register = "warm"
        self.b._drama_last_entity = "alex"
        for words, cue in (("You did it!", "[thrilled] "), ("I'm sorry.", "[gently] "),
                           ("[normal] The train left.", ""), ("[excited] Yes!", "[excited] ")):
            plan = self.plan("alex", words, knee_tone="excited" if cue == "[thrilled] " else "soft", directed=True)
            self.assertEqual(plan.voice_register, "warm")
            self.assertEqual(plan.text, cue + words.split("] ")[-1])
            self.assertTrue(plan.reset_conversation)
            self.assertFalse(plan.record_history or plan.continue_conversation)
        self.assertEqual(self.plan("alex", "Hey.", explicit_tone="soft").text, "[softly] Hey.")
        self.assertEqual(self.plan("alex", "[whispering] Wait.").voice_register, "whisper")
        smile = self.plan("alex", "Of course.", knee_tone="playful", directed=True)
        follow = self.plan("alex", "Very funny.", previous=smile)
        self.assertEqual((smile.mood, follow.mood), ("smile", "smile"))
        self.assertEqual(follow.text, "[smiling] Very funny.")
        held = self.plan("alex", "You did it!", knee_tone="excited", directed=True)
        self.assertEqual(self.plan("alex", "Really.", previous=held).text, "[thrilled] Really.")

    def test_director_uses_audition_cues_and_classifier_provenance(self):
        for mood, text in (("excited", "You did it!"), ("curious", "Did it work?"), ("soft", "I'm sorry."),
                           ("playful", "Good call."), ("thoughtful", "I've been thinking about it.")):
            self.assertEqual(self.plan("alex", text, knee_tone=mood, directed=True).text, f"{SCRIPTS[mood][0]} {text}")
        plan = self.plan("alex", "That's a first.", knee_tone="playful", directed=True)
        self.assertEqual(plan.source, "q4-tone")

    def test_held_tone_repeats_direction_once_and_explicit_neutral_clears_it(self):
        plan = self.plan("alex", "You did it!", knee_tone="excited", directed=True)
        follow = self.plan("alex", "That's incredible.", previous=plan)
        self.assertEqual(follow.text, "[excited] That's incredible.")
        neutral = self.plan("alex", "The package arrived.", previous=follow, explicit_tone="neutral")
        self.assertEqual((neutral.voice_register, neutral.text), ("warm", "The package arrived."))

    def test_lite_explicit_override_and_unavailable_classifier(self):
        self.b.adapter = SimpleNamespace(is_lite=True, is_local_glitter=True, autonomic=True, casual=True,
                                         expressive_registers={"excited"})
        self.assertEqual(self.plan("alex", "Did it work?", knee_tone="curious", directed=True).voice_register, "curious")
        with patch.dict("os.environ", {"SPARKLIVE_LITE_REGISTERS": "excited"}):
            self.assertEqual(self.plan("alex", "Did it work?", knee_tone="curious", directed=True).voice_register, "warm")
        self.b.hub = SimpleNamespace(telemetry={"capabilities": {"scorer_backend": "none"}})
        self.assertFalse(self.b._can_direct_draft("alex"))
