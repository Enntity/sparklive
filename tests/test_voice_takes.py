# SPDX-License-Identifier: Apache-2.0
"""A voice clip is the best of several takes, judged by what the engine's listener hears, and is kept
at one level. A rolled voice's main clip is read again in that voice before its moods are made."""

import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import unittest.mock
import wave

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from studio import builder
from studio.builder import (
    DEFAULT_VOICE_SEED_TEXT,
    REGISTER_SCRIPTS,
    VOICE_STYLE_PRESETS,
    _fit,
    _said,
    mint_expressive_voice_registers,
    reread_main_voice,
    roll_voice_seed,
)


def wav(seconds: float, amp: float = 0.1) -> bytes:
    n = int(8000 * seconds)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(struct.pack(f"<{n}h", *(int(amp * 32767 * math.sin(i / 5.0)) for i in range(n))))
    return out.getvalue()


ENCODED = [[900 + cb] * 6 for cb in range(10)]  # the codes the audio encoder gives a clip
SEED = {"dur": 10.0, "rms": -20.0, "pitch": 200.0, "range": 12.0, "pace": 4.0, "said": 1.0}


def take(**changed) -> dict:
    return {**SEED, **changed}


class WhatIsSaid(unittest.TestCase):
    def test_the_texts_are_plain_speech_long_enough_to_hold_a_voice(self):
        texts = [DEFAULT_VOICE_SEED_TEXT, *(s["text"] for s in REGISTER_SCRIPTS.values())]
        texts += [p["text"] for p in VOICE_STYLE_PRESETS.values()]
        for text in texts:
            self.assertNotIn("[", text, text)  # a direction is a cue: it is never part of what was said
            # A clip is cloned with its delivery. A greeting or an exclamation is read as a performance,
            # and the avatar then performs every line: these are lines from the middle of a conversation.
            self.assertNotIn("!", text, text)
            self.assertNotRegex(text.lower(), r"meet you|welcome|hey there", text)
            self.assertTrue(24 <= len(text.split()) <= 38, (len(text.split()), text))  # about ten seconds

    def test_a_take_that_loses_words_is_heard_as_such(self):
        script = "Wait, hold on. How did you get that working? Tell me what changed."
        self.assertEqual(_said(script, "wait hold on how did you get that working tell me what changed"), 1.0)
        self.assertEqual(_said(f"[curious] {script}", "Wait, hold on. How did you get that working? Tell me what changed."), 1.0)
        self.assertLess(_said(script, "Wait, hold on. Tell me."), 0.5)
        self.assertEqual(_said(script, ""), 0.0)


class TheBestTake(unittest.TestCase):
    def test_a_lively_take_beats_a_flat_one(self):
        self.assertGreater(_fit(take(range=12.0), SEED), _fit(take(range=5.5), SEED))
        self.assertEqual(_fit(take(range=30.0), SEED), _fit(take(range=14.0), SEED))  # past lively is only odd

    def test_a_take_must_still_be_the_same_voice_at_the_same_pace_and_level(self):
        good = _fit(take(), SEED)
        self.assertLess(_fit(take(pitch=260.0), SEED), good - 4)  # someone else
        self.assertLess(_fit(take(pace=5.2), SEED), good - 3)  # the voice would lurch from sentence to sentence
        self.assertLess(_fit(take(rms=-12.0), SEED), good - 3)
        self.assertLess(_fit(take(dur=4.0), SEED), good - 9)  # too short to hold a voice
        self.assertLess(_fit(take(said=0.6), SEED), good - 19)  # lost words
        self.assertEqual(_fit(take(pitch=205.0, pace=4.6, rms=-21.0), SEED), good)  # ordinary variation costs nothing

    def test_an_excited_voice_may_sit_higher(self):
        high = take(pitch=200.0 * 2 ** (3 / 12))
        self.assertGreater(_fit(high, SEED, lift=3.0), _fit(high, SEED))

    def test_what_the_listener_cannot_measure_is_not_held_against_a_take(self):
        deaf = take(pitch=0.0, range=0.0, pace=0.0)
        self.assertEqual(_fit(deaf, SEED), 0.0)


class Takes(unittest.TestCase):
    """An engine that speaks takes of known liveliness, and hears them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed_wav = Path(self.tmp.name) / "reference.wav"
        self.seed_wav.write_bytes(wav(10.0))
        self.spoken: list[dict] = []
        self.ranges = [5.0, 12.0, 8.0, 3.0]  # how lively each take of a mood comes out, in turn
        self.pitches = [200.0] * 4  # and how high
        self.words_lost = False  # whether the listener hears none of what a take was meant to say
        self.encoded: list[bytes] | None = None  # what the audio encoder was given; None: the engine has none

        def speak(_base, payload, **_kw):
            self.spoken.append(payload)
            n = len(self.spoken) - 1
            return wav(8.0 + (n % 4) / 10), [[n] * 4 for _ in range(10)]  # each take a little longer: tell them apart

        def hear(_base, wav_bytes):
            if not self.spoken:  # the seed itself
                return {"text": DEFAULT_VOICE_SEED_TEXT, "f0_median_hz": 200.0, "f0_range_st": 12.0, "words_per_sec": 4.0}
            with wave.open(io.BytesIO(wav_bytes)) as w:
                which = round((w.getnframes() / w.getframerate() - 8.0) * 10)
            text = "" if self.words_lost else self.spoken[-1]["input"]
            return {"text": text, "f0_median_hz": self.pitches[which], "f0_range_st": self.ranges[which], "words_per_sec": 4.0}

        def encode(_base, wav_bytes):
            if self.encoded is None:
                raise ValueError("no audio encoder: the voice pack carries no dac_enc_plan")
            self.encoded.append(wav_bytes)
            return ENCODED

        for name, fake in (("_synth_drama3_with_codes", speak), ("_hears", hear), ("encode_voice", encode)):
            patch = unittest.mock.patch.object(builder, name, fake)
            patch.start()
            self.addCleanup(patch.stop)


class Minting(Takes):
    def mint(self, **kw):
        return mint_expressive_voice_registers(
            "http://engine", "nova", self.seed_wav, DEFAULT_VOICE_SEED_TEXT, Path(self.tmp.name) / "registers", **kw
        )

    def test_each_mood_keeps_its_liveliest_take(self):
        res = self.mint()
        self.assertEqual(res["warnings"], [])
        self.assertEqual(len(self.spoken), 4 * len(REGISTER_SCRIPTS))
        self.assertEqual(len({p["seed"] for p in self.spoken}), len(self.spoken))  # every take is a different one
        for i, mood in enumerate(REGISTER_SCRIPTS):
            reg = res["registers"][mood]
            self.assertEqual(reg["codes"][0][0], 4 * i + 1, mood)  # the second take, the lively one
            self.assertEqual(reg["pitch_range_st"], 12.0)
            self.assertEqual(reg["takes"], 4)
            # the transcript is what was said, and only that: the cue that directed the take is not in it
            self.assertEqual(reg["text"], REGISTER_SCRIPTS[mood]["text"])
        self.assertTrue(self.spoken[4 * list(REGISTER_SCRIPTS).index("excited")]["input"].startswith("[excited] "))
        self.assertEqual(res["registers"]["warm"]["source"], "seed")
        on_disk = json.loads((Path(self.tmp.name) / "registers" / "registers.json").read_text())
        self.assertNotIn("codes", on_disk["registers"]["curious"])

    def test_a_kept_take_is_levelled_and_carries_the_codes_of_what_it_now_sounds_like(self):
        """Clips at one level keep an avatar from getting louder and quieter as it changes mood. Only
        the take that is kept is levelled, and its codes are those of the levelled clip."""
        self.encoded = []
        res = self.mint()
        self.assertEqual(len(self.encoded), len(REGISTER_SCRIPTS))
        for mood in REGISTER_SCRIPTS:
            reg = res["registers"][mood]
            self.assertEqual(reg["codes"], ENCODED)
            kept = Path(reg["wav"]).read_bytes()
            self.assertIn(kept, self.encoded)
            dur, rms = builder._wav_stats(kept)
            self.assertAlmostEqual(dur, 8.1, delta=0.2)  # still the lively take
            self.assertAlmostEqual(rms, -22.0, delta=1.0)
            self.assertEqual((reg["duration_s"], reg["rms_db"]), (round(dur, 2), round(rms, 1)))

    def test_a_seed_that_cannot_be_measured_still_gets_its_moods(self):
        self.seed_wav.write_bytes(b"an upload that is no PCM WAV")
        res = self.mint()
        self.assertEqual(res["warnings"], [])
        self.assertEqual(res["registers"]["soft"]["pitch_range_st"], 12.0)
        self.assertEqual(res["registers"]["soft"]["fit"], 12.0)  # its loudness is unknown, so nothing is held against a take

    def test_one_take_is_still_a_voice(self):
        res = self.mint(takes=1)
        self.assertEqual(len(self.spoken), len(REGISTER_SCRIPTS))
        self.assertEqual(res["registers"]["curious"]["pitch_range_st"], 5.0)

    def test_a_build_with_no_ear_to_choose_rolls_several_voices_and_keeps_the_best(self):
        out = Path(self.tmp.name) / "seed.wav"
        res = roll_voice_seed("http://engine", out, takes=3)
        self.assertEqual(len(self.spoken), 3)
        self.assertEqual(res["codes"][0][0], 1)  # the lively one
        self.assertEqual(res["seed"], self.spoken[1]["seed"])
        self.assertEqual(res["text"], DEFAULT_VOICE_SEED_TEXT)
        self.assertEqual(out.read_bytes(), wav(8.1))

        self.spoken.clear()  # one take that fails does not lose the ones already made
        real, calls = builder._synth_drama3_with_codes, []

        def second_fails(*a, **kw):
            calls.append(1)
            if len(calls) == 2:
                raise OSError("engine busy")
            return real(*a, **kw)

        with unittest.mock.patch.object(builder, "_synth_drama3_with_codes", second_fails):
            self.assertEqual(roll_voice_seed("http://engine", out, takes=3)["codes"][0][0], 1)  # of the two that worked
        self.assertEqual(len(calls), 3)

        self.spoken.clear()
        roll_voice_seed("http://engine", out, cue="[soft]", seed_text="Hello there.")  # asked for by ear: one take
        self.assertEqual([p["input"] for p in self.spoken], ["[soft] Hello there."])


class ReadingTheMainVoiceAgain(Takes):
    """The first sample of a rolled voice is the model inventing a speaker as it reads, and it is often
    stiff. Every mood is a take in that voice, so the stiffness went into all of them."""

    def reread(self, **kw):
        return reread_main_voice("http://engine", "nova", wav(10.0), **kw)

    def test_the_line_is_spoken_again_in_the_voice_and_the_best_take_kept(self):
        got = self.reread()
        self.assertEqual([p["input"] for p in self.spoken], [DEFAULT_VOICE_SEED_TEXT] * 4)
        self.assertTrue(all(p["voice"] == "nova" for p in self.spoken))
        self.assertEqual(len({p["seed"] for p in self.spoken}), 4)
        self.assertEqual(got, (wav(8.1), [[1] * 4 for _ in range(10)]))  # the lively one, as it came

    def test_a_take_in_another_voice_loses_to_one_in_the_same_voice(self):
        self.pitches = [200.0, 300.0, 200.0, 200.0]  # the lively take is seven semitones off the first sample
        self.assertEqual(self.reread()[1][0][0], 2)

    def test_no_take_that_says_the_line_means_the_first_sample_stays(self):
        self.words_lost = True
        self.assertIsNone(self.reread())
        self.spoken.clear()
        with unittest.mock.patch.object(builder, "_synth_drama3_with_codes", side_effect=OSError("engine busy")):
            self.assertIsNone(self.reread())


if __name__ == "__main__":
    unittest.main()
