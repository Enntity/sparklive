# SPDX-License-Identifier: Apache-2.0
"""Which take the scorer's answers make the best one."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import take_judge  # noqa: E402


class TakeJudgeTests(unittest.TestCase):
    def judge(self, cid, votes, talks=0.0, natural=0.9):
        """`votes` and `talks`: one for every look, or a list with one for each."""
        asked = []

        def ask(url, request, wait_s):
            i = len(asked)
            asked.append(request)
            one = votes[i % len(votes)] if isinstance(votes, list) else votes
            return {"answers": {"shows": {"probabilities": one}, "natural": {"noul": natural},
                                "talks": {"noul": talks[i % len(talks)] if isinstance(talks, list) else talks}}}

        with patch.object(take_judge, "_ask", ask), patch.object(take_judge, "_looks", return_value=[["p"]] * 4):
            return take_judge.judge("http://e", Path("x.mp4"), cid, "waves hello"), asked

    def test_a_reaction_is_weighed_against_its_opposite(self):
        verdict, asked = self.judge("nod", {"agrees": 0.3, "doubts": 0.6, "neutral": 0.1})
        self.assertIn("doubts", verdict["wrong"])
        self.assertLessEqual({"agrees", "doubts"}, set(asked[0]["questions"]["shows"]["criteria"]))
        self.assertEqual(self.judge("mild-disagreement", {"agrees": 0.3, "doubts": 0.6, "neutral": 0.1})[0]["wrong"], "")

    def test_one_odd_look_does_not_decide(self):
        good, odd = {"agrees": 0.9, "doubts": 0.1, "neutral": 0.0}, {"agrees": 0.2, "doubts": 0.8, "neutral": 0.0}
        verdict, asked = self.judge("nod", [good, good, odd, good])
        self.assertEqual((verdict["wrong"], len(asked)), ("", 4))
        self.assertAlmostEqual(verdict["shows"], 0.725)

    def test_a_mouth_that_talks_spoils_a_silent_clip_but_not_a_laugh(self):
        self.assertEqual(self.judge("idle-warm", {"listens": 0.9, "busy": 0.1}, talks=0.9)[0]["wrong"], "seemed to talk")
        shown = {"yes": 0.9, "something_else": 0.1, "nothing": 0.0}
        shut, talking = self.judge("wave", shown)[0], self.judge("wave", shown, talks=0.9)[0]
        self.assertEqual(talking["wrong"], "")  # an open smile
        self.assertGreater(shut["score"], talking["score"])
        self.assertEqual(*(self.judge("laugh", shown, talks=t)[0]["score"] for t in (0, 0.9)))

    def test_a_calmer_take_ranks_higher_and_is_no_reason_to_film_again(self):
        votes = {"agrees": 0.8, "doubts": 0.1, "neutral": 0.1}
        calm, loud = self.judge("nod", votes, natural=0.9)[0], self.judge("nod", votes, natural=0.3)[0]
        self.assertGreater(calm["score"], loud["score"])
        self.assertEqual(loud["wrong"], "")

    def test_a_faint_mood_is_still_an_idle_but_busy_hands_are_not(self):
        rest = {"listens": 0.7, "thinks": 0.2, "busy": 0.1}
        self.assertEqual(self.judge("idle-think", rest)[0]["wrong"], "")
        self.assertIn("busy", self.judge("idle-warm", {"listens": 0.3, "busy": 0.7})[0]["wrong"])

    def test_a_gesture_that_is_hardly_there_is_filmed_again(self):
        self.assertIn("wave", self.judge("wave", {"yes": 0.1, "something_else": 0.2, "nothing": 0.7})[0]["wrong"])


if __name__ == "__main__":
    unittest.main()
