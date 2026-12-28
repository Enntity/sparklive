# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from studio import manner


class MannerTests(unittest.TestCase):
    def test_a_pack_can_say_anything_and_only_what_is_usable_is_used(self):
        self.assertEqual(manner.clean({
            "like": "  a gruff\nold skipper ", "talk": "You grumble.\nThen you help.", "surprises": 1e9, "pause": -3, "other": 1}),
            {"like": "a gruff old skipper", "talk": "You grumble.\nThen you help.", "surprises": 3600.0, "pause": 0.0})
        self.assertEqual(manner.clean({"surprises": 0}), {"surprises": 0})  # never is an answer
        for bad in (None, [], "x", {"like": 3, "talk": " ", "surprises": float("nan"), "pause": True}, {"surprises": "120"}):
            self.assertEqual(manner.clean(bad), {}, bad)
        self.assertEqual({k: len(v) for k, v in manner.clean({"like": "a" * 999, "talk": "b" * 9999}).items()}, {"like": 80, "talk": 4000})

    def test_the_mind_writes_one_from_who_the_avatar_is(self):
        persona = "You are Brann, a \"gruff\" {old} skipper."
        self.assertIn('\\"gruff\\" {old} skipper', manner.question(persona))
        self.assertNotIn("good news", manner.question(persona))  # a sample of that is said back to news nobody gave
        answer = {"like": "a gruff old skipper", "surprises": "Rarely", "pause": "never", "talk": "You grumble.\n\"Hi.\" \"Aye.\""}
        made = manner.parse("```json\n" + json.dumps(answer).replace("\\n", "\n") + "\n```", persona)
        self.assertEqual(manner.clean(made), {"like": answer["like"], "talk": answer["talk"], "surprises": 300, "pause": 0})
        self.assertFalse(manner.is_stale(made, persona))
        self.assertTrue(manner.is_stale(made, persona + " He is shy now."))
        self.assertEqual(manner.parse(json.dumps({**answer, "pause": "at noon"}), persona).keys(), {"like", "talk", "surprises", "from"})
        for nothing in ("", "I cannot.", "{broken", "[1]", json.dumps({"like": "a cook"})):
            self.assertEqual(manner.parse(nothing, persona), {}, nothing)

    def test_what_somebody_wrote_themselves_stays(self):
        self.assertFalse(manner.is_stale({"like": "a close friend"}, "You are Vela."))
        self.assertTrue(manner.is_stale(None, "You are Vela."))
        self.assertTrue(manner.is_stale({}, "You are Vela."))
        self.assertFalse(manner.is_stale(None, " "))  # nothing to write it from


if __name__ == "__main__":
    unittest.main()
