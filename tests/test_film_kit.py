# SPDX-License-Identifier: Apache-2.0
"""Filming a pack offline: what is asked for, and that a clip is filmed until it is good."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import film_kit as kit  # noqa: E402
from tools import film_pack  # noqa: E402

AVATAR = {"look": "A static webcam shot of a robot.", "who": "It", "portrait": "home.png", "faces": {"soft": "soft.png"}}


class FilmKitTests(unittest.TestCase):
    def ask(self, cid, **more):
        return kit.film_request(cid, kit.ACTS[cid], look=AVATAR["look"], who="It", home="h.png", out="o.mp4", seed=7, **more)

    def test_a_gesture_is_over_on_the_way_home_and_an_idle_goes_on(self):
        wave, rest = self.ask("wave"), self.ask("idle-warm")
        self.assertEqual(wave["prompt"], "A static webcam shot of a robot. It waves hello, one open palm going from side to side.")
        self.assertNotIn("wave", wave["return_prompt"])
        self.assertEqual(rest["prompt"], rest["return_prompt"])
        self.assertEqual((wave["one_shot"], rest["one_shot"]), (True, False))

    def test_only_a_painted_pose_is_filmed_through(self):
        self.assertNotIn("pose_path", self.ask("wave"))
        self.assertEqual(self.ask("crossed-fingers", pose="p.png")["pose_path"], "p.png")

    def film(self, wrongs, avatar=AVATAR, **how):
        asked = []

        def engine(url, payload, timeout):
            asked.append(payload)
            Path(payload["export_mp4_path"]).write_bytes(b"film")

        with tempfile.TemporaryDirectory() as tmp, patch.object(film_pack, "_http_json", engine), \
                patch.object(film_pack, "review", side_effect=wrongs):
            record = film_pack.film("http://e", avatar, Path(tmp), Path(tmp) / "out", **{"takes": 3, **how})
            self.assertEqual(json.loads((Path(tmp) / "out/takes.json").read_text()), record)
        return asked, record

    def test_films_again_on_the_next_seed_until_one_is_good(self):
        asked, record = self.film(["stayed quiet", ""], {**AVATAR, "seeds": {"nod": 818}}, only=["nod"])
        self.assertEqual([a["seed"] for a in asked], [818, 819])
        self.assertEqual([t["wrong"] for t in record["nod"]], ["stayed quiet", ""])

    def test_gives_up_after_the_last_take(self):
        asked, record = self.film(["bad"] * 3, only=["wave"])
        self.assertEqual(len(asked), 3)
        self.assertTrue(record["wave"][-1]["wrong"])
        asked, _ = self.film(["bad"] * 20, only=["nod"])
        self.assertEqual(len(asked), kit.TAKES["nod"])

    def test_clips_with_the_same_words_are_different_films_and_concern_starts_on_its_own_face(self):
        asked, _ = self.film([""] * 2, only=["idle-warm", "idle-soft"])
        self.assertNotEqual(asked[0]["seed"], asked[1]["seed"])
        self.assertEqual([Path(a["image_path"]).name for a in asked], ["home.png", "soft.png"])

    def test_refuses_a_clip_it_does_not_know(self):
        with self.assertRaises(SystemExit):
            self.film([], only=["nodd"])


if __name__ == "__main__":
    unittest.main()
