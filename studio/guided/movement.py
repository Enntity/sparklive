# SPDX-License-Identifier: Apache-2.0
"""Portable, identity-free animation tracks and depth-only portrait rendering."""

from __future__ import annotations

import numpy as np

from . import IDLES


def frame_count(clip):
    return 121 if clip in IDLES else 89


FPS = 25
CHANNELS = ("pitch", "yaw", "roll", "breath", "weight", "shoulder", "balance", "lift")


def motion(clip: str, variant: int = 0) -> np.ndarray:
    """Return head rotation vector (degrees) and chest rise, shift and shoulder difference in 256px units."""
    t = np.arange(frame_count(clip)) / FPS

    def beat(at, width):
        return np.exp(-0.5 * ((t - at) / width) ** 2)

    keys = np.zeros((len(t), len(CHANNELS)))
    if clip == "nod":
        keys[:, 0] = (
            15 * beat(0.83, 0.165) - 2 * beat(1.19, 0.13) + 10.5 * beat(1.53, 0.16) - 1.5 * beat(1.97, 0.16)
        )
        keys[:, 1] = 1.4 * beat(1.43, 0.47)
        keys[:, 2] = 3 * beat(1.2, 0.55)
    elif clip == "head-shake":
        yaw = 16 * beat(0.69, 0.17) - 17 * beat(1.14, 0.17) + 13 * beat(1.58, 0.17) - 9 * beat(2.01, 0.19)
        keys[:, 0] = 2 * beat(1.24, 0.72)
        keys[:, 1] = yaw
        keys[:, 2] = -0.075 * yaw + 3 * beat(1.3, 0.67)
    elif clip in IDLES:
        from .tracks import presence

        keys = presence(IDLES.index(clip), t, variant)
    else:
        raise ValueError(f"Unknown motion {clip}")
    keys -= keys[0].copy()
    keys -= keys[-1] * (t / t[-1])[:, None]
    return keys


class Portrait:
    """A centered head-and-shoulders surface. Project only depth, never portrait pixels."""

    def __init__(self, normalized_depth: np.ndarray):
        import cv2 as cv

        if normalized_depth.ndim != 2 or not np.isfinite(normalized_depth).all():
            raise ValueError("Expected a finite depth map")
        depth = cv.resize(normalized_depth.astype("f"), (768, 768))
        y, x = np.mgrid[:768, :768].astype("f") / 3
        fg = depth > 0.39
        if not 0.1 < fg.mean() < 0.85 or not fg[320, 384]:
            raise ValueError("Use a centered head-and-shoulders portrait against a clear background")
        # Find the neck at the narrowest point below the face.
        spans = fg[480:630, :].sum(axis=1)
        neck = (480 + int(np.argmin(np.convolve(spans, np.ones(9), mode="valid"))) + 4) / 3
        left, right = np.percentile(x[fg & (y > 54) & (y < 136)], (1, 99))
        self.cx = float((left + right) / 2)
        radius = float((right - left) / 2)
        if not 42 < radius < 120 or not 90 < self.cx < 166:
            raise ValueError("Center and crop the head so shoulders and both sides of the face are visible")
        self.pivot = np.array([self.cx, neck - radius, 0], "f")
        self.scale = 2 * radius
        head = (
            fg
            & (y < neck)
            & ~((abs(x - self.cx) < 0.38 * radius) & (y > neck - 0.39 * radius) & (depth < 0.79))
        )
        self.xyz = np.column_stack((x[head], y[head], (0.56 - depth[head]) * self.scale)) - self.pivot
        # Continue the neck behind the jaw. Shoulder seams move independently
        # of the skull, with displacement falling away toward the bottom.
        torso = fg & (y >= neck)
        torso |= (y >= neck - 0.60 * radius) & (y < neck) & (abs(x - self.cx) < 0.46 * radius)
        top = np.maximum(np.rint(y[torso] * 3).astype(int), round(3 * neck))
        z = depth[top, np.rint(x[torso] * 3).astype(int)]
        self.torso = (x[torso], y[torso], z)
        # The neck moves independently of the jaw. Keep a continuous
        # surface under it even when the two layers move in opposite directions.
        self.throat = np.s_[
            round(neck - 0.47 * radius) : round(neck + 0.09 * radius),
            round(self.cx - 0.50 * radius) : round(self.cx + 0.50 * radius),
        ]
        self.neck = neck
        self.bg = np.minimum(cv.resize(normalized_depth, (256, 256)), 0.12).astype("f")

    @staticmethod
    def project(d, x, y, z):
        x, y = np.rint(x).astype(int), np.rint(y).astype(int)
        valid = (x >= 0) & (y >= 0) & (x < 256) & (y < 256)
        np.maximum.at(d.ravel(), y[valid] * 256 + x[valid], z[valid])

    def render(self, row: np.ndarray) -> np.ndarray:
        import cv2 as cv

        rise, shift, lean, balance, lift_head = row[3:]
        rot = cv.Rodrigues(np.deg2rad(row[:3]))[0].astype("f")
        points = self.xyz @ rot.T + self.pivot
        out = self.bg.copy()
        x, y, z = self.torso
        arm = np.clip((x - self.cx) / 78, -1, 1)
        lift = rise * (0.56 + 0.44 * abs(arm)) + arm * lean
        self.project(
            out,
            x + shift * 0.72 + arm * 0.22 * rise,
            y - lift * np.clip((256 - y) / 35, 0, 1),
            z + 0.006 * rise * (1 - 0.55 * abs(arm)),
        )
        self.project(
            out,
            points[:, 0] + shift + balance,
            points[:, 1] - 0.33 * rise - lift_head,
            0.56 - points[:, 2] / self.scale,
        )
        out = cv.morphologyEx(out, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        throat = out[self.throat]
        closed = cv.morphologyEx(
            throat, cv.MORPH_CLOSE, np.ones((17, 17), np.uint8), borderType=cv.BORDER_REPLICATE
        )
        gaps = (throat < 0.30) & (closed > 0.39)
        if gaps.any():
            throat[gaps] = cv.inpaint(throat, gaps.astype("u1"), 3, cv.INPAINT_NS)[gaps]
        return np.clip(cv.GaussianBlur(out, (5, 5), 0.8) * 255, 0, 255).astype("u1")
