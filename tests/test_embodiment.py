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
    def test_whisper_keeps_opening_clause_and_normalizes_cue(self):
        sp = StreamingSentenceSplitter(first_min_chars=16, first_clause_chars=28)
        self.assertEqual(sp.push("[hushed whis"), [])
        self.assertEqual(sp.push("per] That's genius, honestly — "), [])
        self.assertEqual(sp.push("let them sweat for a few more minutes."), [])
        self.assertEqual(sp.flush(), ["[whispering] That's genius, honestly — let them sweat for a few more minutes."])

    def test_cue_length_does_not_trigger_an_early_split(self):
        sp = StreamingSentenceSplitter(first_min_chars=16, first_clause_chars=28)
        self.assertEqual(sp.push("[deep dramatic voice] In a world where "), [])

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

    def test_code_is_never_said_however_it_arrives(self):
        reply = "Here's the program, and it ran clean:\n\n```python\nif n < 2: return False.\n\nprint(n)\n```\n\nTen primes, `2` to 29."
        for size in (1, 2, 3, 7, len(reply)):
            with self.subTest(size=size):
                sp = StreamingSentenceSplitter(first_min_chars=18)
                said = [p for i in range(0, len(reply), size) for p in sp.push(reply[i:i + size])] + sp.flush()
                self.assertEqual(said, ["Here's the program, and it ran clean:", "Ten primes, 2 to 29."])
        sp = StreamingSentenceSplitter(first_min_chars=18)  # cut off before the code ended
        self.assertEqual(sp.push("Like this. ```js\nlet a = 1; ") + sp.flush(), ["Like this."])

    def test_a_list_in_brackets_is_said_and_a_footnote_is_not(self):
        for written, said in (
            ("It printed [2, 3, 5, 7, 11, 13, 17, 19, 23, 29], saved as primes.py.", "It printed 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, saved as primes.py."),
            ("[curious] The answer is [42].", "[curious] The answer is 42."),
            ("It has ['tea', \"milk\"] in it.", "It has 'tea', \"milk\" in it."),
            ("It opened in 2025.[1] It is tall[2][13].", "It opened in 2025. It is tall."),
            ("[laughs softly] Sure. [it's a secret] Come closer.", "[laughs softly] Sure. [it's a secret] Come closer."),
        ):
            self.assertEqual(clean_speakable_text(written), said)

    def test_register_steering_priority_hierarchy(self):
        d = EmbodimentDirector()
        # 1. Explicit inline tag wins
        p1 = d.plan_segment("[whispering] Hey, are you awake?", explicit_tone="excited", knee_tone="playful")
        self.assertEqual(p1.voice_register, "whisper")
        self.assertEqual(p1.source, "inline-cue")

        # 2. Explicit tone beats knee_tone
        p2 = d.plan_segment("Okay, checking that now.", explicit_tone="thoughtful", knee_tone="excited")
        self.assertEqual(p2.voice_register, "thoughtful")
        self.assertEqual(p2.source, "explicit-tone")

        # 3. Punctuation cannot override a neutral classifier
        p3 = d.plan_segment("Hey there he is!", knee_tone="neutral")
        self.assertEqual(p3.voice_register, "warm")
        self.assertEqual(p3.text, "Hey there he is!")

        # 4. SparkScore knee_tone steers neutral prose
        p4 = d.plan_segment("Yeah, I see what you mean.", knee_tone="soft")
        self.assertEqual(p4.voice_register, "soft")
        self.assertEqual(p4.source, "sparkscore-tone")

        # 5. Soft mirror baseline catches resting neutral prose
        p5 = d.plan_segment("Yeah, sounds good.", mirror_register="playful")
        self.assertEqual(p5.voice_register, "playful")
        self.assertEqual(p5.source, "mirror-playful")

    def _reply(self, *sentences: str, **how):
        """Plan a reply sentence by sentence, the way a call does: each plan is handed to the next."""
        director, plans = EmbodimentDirector(), []
        for sentence in sentences:
            plans.append(director.plan_segment(sentence, previous=plans[-1] if plans else None, **how))
        return plans

    def test_a_tone_the_mind_writes_holds_until_it_writes_another(self):
        # It used to reach only the sentence it was written in: she whispered one sentence and spoke
        # the next out loud.
        a, b, c, d = self._reply(
            "[whispering] Okay, come closer.", "It's about the party on Friday.", "Nobody else knows yet!", "[normal] Anyway, how was your day?"
        )
        self.assertEqual([p.text for p in (a, b, c)], [
            "[whispering] Okay, come closer.", "[whispering] It's about the party on Friday.", "[whispering] Nobody else knows yet!",
        ])
        self.assertEqual(len({p.voice_register for p in (a, b, c)}), 1)
        # [normal] ends it, and is a direction, not a word to say
        self.assertEqual((d.text, d.voice_register), ("Anyway, how was your day?", "warm"))
        # another tone replaces the one before it
        _, _, after = self._reply("[whispering] Come here.", "[excited] We got the house!", "They said yes this morning.")
        self.assertEqual((after.text, after.voice_register), ("[excited] They said yes this morning.", "excited"))
        # a tone the mind made up is carried just the same, in the voice the reply is in
        _, after = self._reply("[sternly] I told you twice.", "Do not make me say it again.")
        self.assertEqual(after.text, "[sternly] Do not make me say it again.")
        _, stern = self._reply("[whispering] Shh.", "[sternly] I mean it.")
        self.assertEqual(stern.voice_register, "warm")
        # a footnote or a number in brackets is no tone
        _, after = self._reply("It is in the second report [2], as they wrote it [sic].", "You can read it there.")
        self.assertEqual(after.text, "You can read it there.")
        # a tone written with nothing to say is not spoken, and holds for what comes next
        alone, after = self._reply("[whispering]", "Are you still awake?")
        self.assertEqual((alone.text, after.text), ("", "[whispering] Are you still awake?"))

    def test_a_whisper_is_spoken_in_the_main_voice_and_never_joined_to_speech(self):
        # Measured on a built avatar: whispered in 12 of 16 takes on the main voice, 5 of 16 on the
        # soft mood's voice, which pulls it back to speech. "whisper" is a register no avatar has a
        # reference for, so the engine speaks it on the main voice; and as the engine joins queued
        # sentences that share a register into one pass, the name keeps a whisper and speech apart.
        from bridge.embodiment import REGISTER_PROFILES, VOICE_REGISTERS

        before, whispered, after = self._reply("Sure, I can tell you.", "[whispering] It is a secret, though.", "[normal] So keep it quiet.")
        self.assertEqual([p.voice_register for p in (before, whispered, after)], ["warm", "whisper", "warm"])
        self.assertNotIn("whisper", VOICE_REGISTERS)  # nothing is minted for it
        warm, whisper = REGISTER_PROFILES["warm"], REGISTER_PROFILES["whisper"]
        self.assertEqual(*({k: p[k] for k in ("temperature", "top_p", "top_k", "tower_temperature", "mood")} for p in (warm, whisper)))
        first, then = self._reply("Come closer.", "I have a secret.", explicit_tone="whisper")
        self.assertEqual((first.voice_register, then.voice_register), ("whisper", "whisper"))
        self.assertTrue(first.text.startswith("[whispering]") and then.text.startswith("[whispering]"))

    def test_a_sound_or_a_movement_happens_once(self):
        # a laugh is not laughed again on every sentence after it, nor a wave waved again
        first, then = self._reply("[laughs] That is so like you.", "I can't believe you did it.")
        self.assertEqual((then.text, then.voice_register), ("I can't believe you did it.", first.voice_register))
        _, then = self._reply("[waves] Hey, you made it.", "Come on in.")
        self.assertEqual(then.text, "Come on in.")
        # and neither ends a tone that is held
        _, then, after = self._reply("[whispering] Listen.", "[sighs] I know it is late.", "But this matters.")
        self.assertEqual(then.text, "[whispering] [sighs] I know it is late.")
        self.assertEqual(after.text, "[whispering] But this matters.")

    def test_a_reply_nobody_directed_keeps_one_voice(self):
        # Each sentence used to be given a tone of its own from its wording: a greeting excited, a
        # question curious, the rest warm, each on another voice reference and at another loudness.
        plans = self._reply("Oh, hey! I was just thinking about you.", "How did the interview go this morning?", "Honestly, I hope it went well.")
        self.assertEqual([p.voice_register for p in plans], ["warm"] * 3)
        self.assertEqual(plans[0].text, "Oh, hey! I was just thinking about you.")
        self.assertEqual([p.text for p in plans[1:]], ["How did the interview go this morning?", "Honestly, I hope it went well."])
        # the caller's tone goes on as before: its cue on every sentence
        first, then = self._reply("Come and look at this.", "It is right over here.", explicit_tone="curious")
        self.assertEqual((first.text, then.text), ("[curious] Come and look at this.", "[curious] It is right over here."))
        # a tone the mind writes itself outranks it, for as long as it holds
        _, then = self._reply("[whispering] Not so loud.", "They are asleep.", explicit_tone="excited")
        self.assertEqual(then.text, "[whispering] They are asleep.")

    def test_the_splitter_starts_a_new_piece_where_a_tone_ends(self):
        sp = StreamingSentenceSplitter(first_min_chars=18)
        out = sp.push("Now <whisper>keep it quiet.</whisper> And then we all sang along. ") + sp.flush()
        self.assertEqual(out, ["Now", "[whispering] keep it quiet.", "[normal] And then we all sang along."])
        # an end written on its own goes with what comes next, and is dropped when nothing does
        sp = StreamingSentenceSplitter(first_min_chars=18)
        out = sp.push("[whispering] They are all asleep [normal]. So, what is the plan for today? ") + sp.flush()
        self.assertEqual(out, ["[whispering] They are all asleep", "[normal] So, what is the plan for today?"])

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
        for tone, mood in (("angry", None), ("upset", None), ("playful", "smile")):  # who is hurt is not smiled out of it
            d.remember_delivery("nova", tone)
            d._last_mirror_at = 0.0
            self.assertEqual(d.record_vision({"person_present": True, "emotion": "smiling", "emotion_confidence": 0.8}, now_s=200.0), mood)
            self.assertTrue(d.lets_go("soft"))


if __name__ == "__main__":
    unittest.main()
