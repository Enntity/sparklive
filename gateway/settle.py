# SPDX-License-Identifier: Apache-2.0
"""Bound a residual pose discontinuity at a FlashHead speech boundary."""

import numpy as np

try:
    import cv2 as cv
except (ImportError, OSError):
    cv = None


def correction(last, first, minimum=4):
    """Estimate a coherent change of pose, ignoring local mouth/eye motion."""
    if cv is None or last.shape != first.shape or last.shape not in ((512, 512, 3), (1024, 1024, 3)):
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
    if not minimum < speed < 40:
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
    side = last.shape[0]
    scale = side / 512
    y, x = np.indices((side, side), dtype=np.float32)
    grid = np.stack((x, y), -1)
    field = cv.resize(coarse, (side, side), interpolation=cv.INTER_CUBIC) * scale
    weight = np.clip(np.minimum(np.minimum(x, side-1-x), np.minimum(y, side-1-y)) / (94*scale), 0, 1)
    field *= (weight * weight * (3 - 2 * weight))[..., None]
    return grid, field, 0


def settle_slice(previous, carry, frames):
    """Adjust only the entering pose over 9 frames. No dissolve or extra playout time."""
    if cv is None or not len(frames):
        return frames, None
    try:
        if previous is not None:
            carry = correction(previous, frames[0])
        if carry is None or carry[0].shape[:2] != frames.shape[1:3]:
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


def align_onset(last_idle, frames):
    """Smooth one abrupt pose change in the opening 120 ms of speech.

    A generated opening may follow the idle for a frame or two before
    snapping to a new pose. Never borrow a frame from the next block or
    apply a second correction on top of the first.
    """
    return align_head(last_idle, frames, len(frames))[0]


def align_head(last_idle, frames, total_frames):
    """Allow a three-frame head, carrying the same correction into the tail."""
    if cv is None or last_idle is None or total_frames < 11 or len(frames) < 3:
        return frames, None
    try:
        for i in range(3):
            prev = frames[i-1] if i else last_idle
            carry = correction(prev, frames[i], minimum=6)
            if carry is not None:
                adjusted, carry = settle_slice(None, carry, frames[i:i+9])
                result = frames.copy()
                result[i:i+9] = adjusted
                return result, carry
    except cv.error:
        pass
    return frames, None


def release_expression(previous, frames):
    """Resolve the last phoneme into the incoming listening expression.

    A global pose fit alone misses a twitch in the lips, eyes or cheeks.
    Follow local motion on the first three silent frames only. A small
    inverse flow puts both faces in the same coordinates before mixing.
    No hold, lookahead or change to the audio timeline.
    """
    if cv is None or previous is None or not len(frames) or previous.shape != frames[0].shape:
        return frames
    side = previous.shape[0]
    if side not in (512, 1024) or previous.shape != (side, side, 3):
        return frames

    def luma(rgb):
        return cv.cvtColor(cv.resize(rgb, (192, 192), interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY)

    before = luma(previous)
    result = None
    grid = None
    for i, mix in enumerate((.24, .55, .84)[:len(frames)]):
        after = luma(frames[i])
        if not 1.2 < cv.mean(cv.absdiff(before, after))[0] < 24:
            break
        back = cv.calcOpticalFlowFarneback(after, before, None, .5, 3, 15, 3, 5, 1.1, 0)
        if np.percentile(np.linalg.norm(back, axis=2), 95) > 11:
            break
        if result is None:
            result = frames.copy()
            y, x = np.indices((side, side), dtype=np.float32)
            grid = np.stack((x, y), axis=-1)
        delta = cv.resize(back * (side / 192), (side, side))
        src = cv.remap(previous, cv.addWeighted(grid, 1, delta, mix, 0), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        dst = cv.remap(frames[i], cv.addWeighted(grid, 1, delta, mix - 1, 0), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        result[i] = cv.addWeighted(src, 1 - mix, dst, mix, 0)
    return frames if result is None else result


def release_slice(previous, carry, frames):
    """Pose continues across slices. Expression release is confined to the first idle slice."""
    aligned, carry = settle_slice(previous, carry, frames)
    if previous is not None and cv is not None:
        try:
            aligned = release_expression(previous, aligned)
        except cv.error:
            pass
    return aligned, carry
