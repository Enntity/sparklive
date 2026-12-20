# SPDX-License-Identifier: Apache-2.0
"""Offline portrait joins. Use the generated motion, including its last beat."""

from __future__ import annotations

import numpy as np


def still_steps(frames):
    """Count near-identical intervals from one end, ignoring codec noise."""
    n = 0
    previous = None
    for frame in frames[:25]:
        # Use the subject, not an expanse of flat background.
        h, w = frame.shape[:2]
        face = frame[h // 6:2 * h // 3:3, w // 4:3 * w // 4:3].astype("f")
        gray = (face[..., 0] + 2 * face[..., 1] + face[..., 2]) / 4
        if previous is not None:
            if np.abs(gray - previous).mean() > max(0.24, gray.std() * 0.006):
                break
            n += 1
        previous = gray
    return n


def _registered(a, b, t, *, check=False):
    """Sample both at the same intermediate pose before correcting texture.

    Estimate subpixel displacement on the portrait, smooth over small features
    and use cubic sampling so eyes, hair and clothing retain their detail.
    """
    import cv2 as cv

    h, w = a.shape[:2]
    if t <= 0 or np.array_equal(a, b):
        return a
    if t >= 1:
        return b

    def gray(frame):
        return cv.resize(cv.cvtColor(frame, cv.COLOR_RGB2GRAY), (256, 256), interpolation=cv.INTER_AREA)

    x, y = gray(a), gray(b)
    flow = cv.calcOpticalFlowFarneback(x, y, None, 0.5, 3, 21, 4, 7, 1.5, 0)
    flow = cv.GaussianBlur(flow, (0, 0), 3)
    if check:
        # Never use a dissolve to hide an unrelated pose, blink or occlusion.
        face = np.s_[44:170, 64:192]
        if np.percentile(np.linalg.norm(flow[face], axis=2), 95) > 6:
            raise ValueError("Face too far from the portrait for a clean return")
    flow = cv.resize(flow, (w, h)) * np.array([w / 256, h / 256], np.float32)
    grid = np.indices((h, w), dtype="f")[::-1].transpose(1, 2, 0)

    def sample(frame, offset):
        return cv.remap(frame, grid + offset * flow, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)

    left = sample(a, -t)
    right = sample(b, 1 - t)
    if check:
        diff = cv.absdiff(gray(left), gray(right))[face]
        if np.percentile(diff, 95) > 26:
            raise ValueError("Face detail did not align at the portrait")
    return cv.addWeighted(left, 1 - t, right, t, 0)


def aligned(frames, home, *, directed=False, imported=False, landing_span=3):
    """Fit whole playback chunks without padding the portrait or slowing the action."""
    if len(frames) < 24:
        raise ValueError("Clip shorter than one chunk")
    if directed and len(frames) == 89:
        # The authored nod and shake have finished at sample 63. Reserve
        # nine more samples for the return, never stretch their quiet tail.
        frames = frames[:72]
    elif len(frames) % 24 == 1:
        frames = frames[:-1]
    target = (len(frames) + 23) // 24 * 24
    start, stop = still_steps(frames), still_steps(frames[::-1])
    if start + stop >= len(frames) - 12:
        raise ValueError("No moving performance between portrait holds")
    # Old Studio exports used a six-frame entry and a six- or ten-frame
    # return. Remove the likely fade only on an edge showing a hold.
    intro = outro = 0
    if imported and len(frames) >= 48:
        if start:
            start = max(5, start + 1)
            intro = 3
        if stop:
            stop = max(10 if stop >= 2 else 6, stop + 1)
            outro = 6
    frames = frames[start:len(frames) - stop]
    if len(frames) < 12:
        raise ValueError("Too little motion after removing holds")
    for j in range(intro):
        yield _registered(home, frames[0], j / intro, check=True)
    # Keep the center at 1x. Spread missing samples over the moving
    # edges using motion interpolation. Never pad with the portrait.
    padding = target - len(frames) - start - stop
    target -= intro + outro
    lead = start - intro + padding // 2
    tail = stop - outro + padding - padding // 2
    span = min(24, len(frames) // 3)
    # Leave a fraction of a frame of movement at the end. Using 100%
    # portrait here and again on entry would repeat the same sample.
    for i in range(target):
        remaining = target - i - 1
        if i < span + lead:
            t = i * span / (span + lead)
        elif remaining < span + tail:
            t = len(frames) - 1 - remaining * span / (span + tail)
        else:
            t = i - lead
        lo = int(t)
        pixels = frames[lo]
        if t > lo:
            pixels = _registered(pixels, frames[lo + 1], t - lo)
        if not intro and i < 4:
            pixels = _registered(home, pixels, i / 4, check=True)
        elif not outro and remaining < landing_span:
            t = 1 - (remaining + 0.4) / (landing_span + 0.4)
            pixels = _registered(pixels, home, t ** 1.5 if landing_span > 3 else t, check=True)
        yield pixels
    for j in range(outro):
        yield _registered(frames[-1], home, (j + 1) / (outro + 0.5), check=True)
