# SPDX-License-Identifier: Apache-2.0
"""Motion regressions without shipping reference portraits or using the GPU."""

from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio.motion_review import clip_is_natural, clip_quality, motion_miss  # noqa: E402


class MotionReviewTests(unittest.TestCase):
    def film(self, *, dx=0, dy=0, blink=False, noise=0, camera=False, hold=False, light=1.0):
        """Encode a textured head above a stationary collar, including a real landing."""
        yy, xx = np.mgrid[:160, :160]
        rng = np.random.default_rng(992)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "motion.mp4"
            with av.open(str(path), "w") as out:
                stream = out.add_stream("mpeg4", rate=25)
                stream.width = stream.height = 160
                stream.pix_fmt = "yuv420p"
                stream.bit_rate = 3_000_000
                for i in range(96):
                    t = min(1, i / 48)
                    x = xx - 80 - dx * np.sin(t * np.pi * 2)
                    down = dy * np.sin(t * np.pi) ** 2
                    y = yy - 61 - down
                    collar = yy - (down if camera else 0)
                    frame = np.where((collar > 116) & (abs(x if camera else xx - 80) < 59), 95, 25)
                    face = (x / 28) ** 2 + (y / 36) ** 2 < 1
                    frame = np.where(face, 164 + 23 * np.cos(y / 4) + 13 * np.sin(x / 4), frame)
                    lid = 0.4 if blink and 9 <= i % 23 <= 13 else 3
                    frame[(abs(abs(x) - 12) < 7) & (abs(y + 8) < lid)] = 37
                    frame[(abs(x) < 9) & (abs(y - 15) < 2)] = 65
                    if not hold:
                        frame += 1.5 * np.sin(xx / 3 + i / 2) + noise * rng.standard_normal(frame.shape)
                    rgb = np.repeat(np.clip(110 + light * (frame - 110), 0, 255).astype(np.uint8)[:, :, None], 3, 2)
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
                out.mux(stream.encode())
            q = clip_quality(path)
            self.assertIsNotNone(q)
            return q

    def test_blinking_and_noise_are_not_posture(self):
        for contrast in (1, 0.55):
            q = self.film(blink=True, noise=2, light=contrast)
            self.assertGreater(q["motion"], 0.008)
            self.assertLess(q["posture"], 0.008)
            self.assertFalse(clip_is_natural(q))
            self.assertFalse(clip_is_natural(q, clip_id="nod", one_shot=True))

    def test_head_motion_has_direction_and_is_relative_to_the_shoulders(self):
        for contrast in (1, 0.55):
            dip = self.film(dy=9, light=contrast)
            turn = self.film(dx=7, light=contrast)
            camera = self.film(dy=9, camera=True, light=contrast)
            self.assertTrue(clip_is_natural(dip, clip_id="nod", one_shot=True), dip)
            self.assertTrue(clip_is_natural(turn, clip_id="head-shake", one_shot=True), turn)
            self.assertFalse(clip_is_natural(dip, clip_id="head-shake", one_shot=True))
            self.assertFalse(clip_is_natural(turn, clip_id="nod", one_shot=True))
            self.assertFalse(clip_is_natural(camera, clip_id="nod", one_shot=True))

    def test_a_second_frozen_after_a_real_beat_is_reported(self):
        q = self.film(dy=9, hold=True)
        self.assertTrue(q["held"])
        self.assertIn("moving", motion_miss(q, one_shot=True, clip_id="nod"))

    def test_a_landing_cannot_complete_the_gesture(self):
        from studio.motion_review import portrait_motion

        # The subject looks down and stays there until the forced blend.
        grid = np.random.default_rng(42).normal(100, 12, (80, 80))
        frames = np.stack([np.roll(grid, min(6, i), axis=0) for i in range(40)] + [grid] * 10)
        frames[:, 53:] = grid[53:]
        self.assertAlmostEqual(portrait_motion(frames, 10)["dip"], 0, delta=0.001)
