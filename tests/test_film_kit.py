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

    def film(self, wrongs, avatar=AVATAR, scores=(), **how):
        asked, scores = [], iter(scores)

        def engine(url, payload, timeout):
            asked.append(payload)
            Path(payload["export_mp4_path"]).write_bytes(str(payload["seed"]).encode())

        def review(raw, finished, home, cid):
            finished.write_bytes(raw.read_bytes())
            return next(wrongs)

        wrongs = iter(wrongs)
        with tempfile.TemporaryDirectory() as tmp, patch.object(film_pack, "_http_json", engine), \
                patch.object(film_pack, "review", review), \
                patch.object(film_pack, "judge", lambda *_: {"wrong": "", **next(scores, {"score": 0.5})}):
            out = Path(tmp) / "out"
            record = film_pack.film("http://e", "http://e", avatar, out, **{"takes": 3, **how})
            self.assertEqual(json.loads((out / "takes.json").read_text()), record)
            self.kept = {f.stem: f.read_text() for f in out.glob("*.mp4")}
        return asked, record

    def test_films_a_round_and_keeps_the_take_the_judge_likes_best(self):
        asked, record = self.film(["", "stayed quiet", ""], {**AVATAR, "seeds": {"nod": 818}}, [{"score": 0.4}, {"score": 0.7}], only=["nod"])
        self.assertEqual([a["seed"] for a in asked], [818, 819, 820])
        self.assertEqual(self.kept, {"nod": "820"})

    def test_films_another_round_when_no_take_is_good_and_then_leaves_the_clip_out(self):
        asked, _ = self.film(["bad"] * 3 + [""] * 3, only=["wave"])
        self.assertEqual((len(asked), len(self.kept)), (6, 1))
        asked, record = self.film(["bad"] * 3 + [""] * 3, scores=[{"score": 0.1, "wrong": "seemed to talk"}] * 3, only=["wave"])
        self.assertEqual((len(asked), self.kept), (6, {}))
        self.assertFalse(any(t.get("best") for t in record["wave"]))

    def test_the_judge_decides_what_a_nod_means(self):
        self.film([film_pack.WEAK_NOD] * 3, only=["nod"])
        self.assertIn("nod", self.kept)

    def test_stops_when_the_engine_only_says_it_filmed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(film_pack, "_http_json", lambda *a, **k: {"ok": True}):
            with self.assertRaises(SystemExit):
                film_pack.film("http://e", "http://e", AVATAR, Path(tmp), ["wave"], 1)

    def test_a_portrait_is_enough(self):
        said = {"choices": [{"message": {"content": "A static webcam shot of a man in a red coat, by a window.\nHe"}}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(film_pack, "_ask", lambda *a: said), \
                patch.object(film_pack, "concerned") as paint:
            (Path(tmp) / "home.png").write_bytes(b"picture")
            avatar = film_pack.prepare("http://e", "http://e", {"portrait": "home.png"}, Path(tmp), Path(tmp) / "out")
        self.assertEqual((avatar["look"], avatar["who"]), ("A static webcam shot of a man in a red coat, by a window.", "He"))
        paint.assert_called_once()
        self.assertEqual(kit.says(avatar["look"], "He", kit.ACTS["nod"]).split(". ")[1], "He nods his head yes in agreement.")
        self.assertEqual(kit.says("", "The person", kit.ACTS["doubtful-look"]), "The person hears something they disagree with.")

    def test_clips_with_the_same_words_are_different_films_and_concern_starts_on_its_own_face(self):
        asked, _ = self.film([""] * 2, only=["idle-warm", "idle-soft"], takes=1)
        self.assertNotEqual(asked[0]["seed"], asked[1]["seed"])
        self.assertEqual([Path(a["image_path"]).name for a in asked], ["home.png", "soft.png"])

    def test_refuses_a_clip_it_does_not_know(self):
        with self.assertRaises(SystemExit):
            self.film([], only=["nodd"])


if __name__ == "__main__":
    unittest.main()
