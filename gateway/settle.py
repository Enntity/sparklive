# SPDX-License-Identifier: Apache-2.0
"""Bound a residual pose discontinuity at the start of a silent FlashHead settle."""

import numpy as np

try:
    import cv2 as cv
except (ImportError, OSError):
    cv = None


def correction(last, first):
    """Estimate a coherent change of pose, ignoring local mouth/eye motion."""
    if cv is None or last.shape != first.shape or last.shape != (512, 512, 3):
        return None

    def gray(frame):
        return cv.resize(cv.cvtColor(frame, cv.COLOR_RGB2GRAY), (256, 256), interpolation=cv.INTER_AREA)

    a, b = gray(last), gray(first)
    mask = np.zeros_like(a)
    mask[24:203, 46:210] = 255
    points = cv.goodFeaturesToTrack(a, 128, .008, 7, mask=mask)
    if points is None or len(points) < 18:
        return None
    moved, valid, error = cv.calcOpticalFlowPyrLK(a, b, points, None, winSize=(25, 25), maxLevel=3)
    keep = (valid == 1) & (error < 18)
    if keep.sum() < 18:
        return None
    src, dst = points[keep] * 2, moved[keep] * 2
    delta = dst - src
    speed = np.median(np.linalg.norm(delta, axis=1))
    if not 4 < speed < 40:
        return None
    # Check forward/backward consistency to discard occluded features.
    back, status, _ = cv.calcOpticalFlowPyrLK(b, a, dst / 2, None, winSize=(25, 25), maxLevel=3)
    good = (status.ravel() == 1) & (np.linalg.norm(back.reshape(-1, 2) * 2 - src, axis=1) < 3)
    good &= np.linalg.norm(delta, axis=1) < 55
    if good.sum() < max(15, len(src) * .60) or min(np.ptp(src[good], axis=0)) < 80:
        return None
    # Smooth nearby tracks together on a coarse grid to preserve expressions.
    src, delta = src[good], delta[good]
    plane = np.indices((32, 32), dtype=np.float32)[::-1].transpose(1, 2, 0) * 16 + 7.5
    dist = ((plane[:, :, None] - src) ** 2).sum(axis=3)
    weights = np.exp(-dist / (2 * 32**2))
    coarse = (weights @ delta) / (weights.sum(axis=2, keepdims=True) + .015)
    # Inverse sampling map from the outgoing pose into each generated frame.
    # Taper at the portrait edges so a stationary backdrop stays stationary.
    y, x = np.indices((512, 512), dtype=np.float32)
    grid = np.stack((x, y), -1)
    field = cv.resize(coarse, (512, 512), interpolation=cv.INTER_CUBIC)
    weight = np.clip(np.minimum(np.minimum(x, 511-x), np.minimum(y, 511-y)) / 94, 0, 1)
    field *= (weight * weight * (3 - 2 * weight))[..., None]
    return grid, field, 0


def settle_slice(previous, carry, frames):
    """Adjust only the entering pose over 9 frames. No dissolve or extra playout time."""
    if cv is None or not len(frames):
        return frames, None
    try:
        if previous is not None:
            carry = correction(previous, frames[0])
        if carry is None:
            return frames, None
        grid, field, index = carry
        result = frames.copy()
        for i in range(min(9-index, len(frames))):
            index += 1
            t = index / 10
            offset = 1 - t*t*(3 - 2*t)
            result[i] = cv.remap(frames[i], grid + offset * field, None,
                                 cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        return result, (grid, field, index) if index < 9 else None
    except cv.error:
        return frames, None
