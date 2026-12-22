# SPDX-License-Identifier: Apache-2.0
"""Bound a residual pose discontinuity at a FlashHead speech boundary."""

import numpy as np

try:
    import cv2 as cv
except (ImportError, OSError):
    cv = None


def _dense_pose(a, b):
    """Recover a larger tilt when sparse tracks lose the turning cheek.

    Work at low resolution, require a photometric improvement on the
    subject, and smooth the field so it follows pose rather than phonemes.
    """
    if not hasattr(cv, "DISOpticalFlow_create"):
        return None
    size = 192
    prev, cur = (cv.resize(im, (size, size), interpolation=cv.INTER_AREA) for im in (a, b))
    solver = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = cv.GaussianBlur(solver.calc(prev, cur, None), (0, 0), 5)
    face = np.s_[24:152, 40:152]
    travel = np.linalg.norm(flow[face], axis=2)
    if not 3 < np.median(travel) < 17 or np.max(travel) > 24:
        return None
    y, x = np.indices(prev.shape, dtype=np.float32)
    aligned = cv.remap(cur, np.stack((x, y), -1) + flow, None, cv.INTER_LINEAR)
    before, after = (cv.mean(cv.absdiff(prev[face], im[face]))[0] for im in (cur, aligned))
    if after > 17 or after > .80 * before:
        return None
    return flow * (512 / size)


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
        if speed < 10 or good.sum() < 12:
            return None
        coarse = _dense_pose(a, b)
        if coarse is None:
            return None
    else:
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


def align_continuation(last, frames, total_frames):
    """Catch an abrupt pose reset between separately generated speech blocks."""
    if cv is None or last is None or not len(frames) or total_frames < 9 or last.shape != frames[0].shape:
        return frames, None
    # Ordinary speech bypasses tracking. Only inspect the block boundary.
    if cv.mean(cv.absdiff(last[::8, ::8], frames[0, ::8, ::8]))[0] < 5:
        return frames, None
    try:
        return settle_slice(None, correction(last, frames[0], minimum=9), frames)
    except cv.error:
        return frames, None


def align_delayed_onset(previous, frames, remaining):
    """A pose reset can first appear after the three frames sent immediately.

    Only inspect the next batch when the opening batch needed no correction.
    Skip ordinary motion and never withhold audio or reprocess delivered frames.
    """
    if cv is None or previous is None or remaining < 9:
        return frames, None
    for i in range(min(len(frames), 4, remaining - 8)):
        last = frames[i - 1] if i else previous
        if last.shape != frames[i].shape:
            return frames, None
        if cv.mean(cv.absdiff(last[::8, ::8], frames[i, ::8, ::8]))[0] < 6:
            continue
        try:
            field = correction(last, frames[i], minimum=9)
        except cv.error:
            continue
        if field is None:
            continue
        section = frames[i:]
        aligned, carry = settle_slice(None, field, section)
        if aligned is section:
            return frames, None
        return (np.concatenate((frames[:i], aligned)) if i else aligned), carry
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
                opening = frames[i:i+9]
                adjusted, carry = settle_slice(None, carry, opening)
                if adjusted is opening:
                    return frames, None
                # Very large pitch changes can still leave a visible seam
                # around the eyes and hair. Use only the already delivered
                # opening batch, with the current articulation kept live.
                count = min(3-i, len(adjusted))
                if cv.mean(cv.absdiff(prev[::8, ::8], adjusted[0, ::8, ::8]))[0] > 6:
                    adjusted[:count] = release_expression(prev, adjusted[:count], onset=True)
                result = frames.copy()
                result[i:i+9] = adjusted
                return result, carry
    except cv.error:
        pass
    return frames, None


def release_expression(previous, frames, *, onset=False):
    """Resolve the last phoneme into the incoming listening expression.

    A global pose fit alone misses a twitch in the lips, eyes or cheeks.
    Follow local motion on at most three boundary frames. A small
    inverse flow puts both faces in the same coordinates before mixing.
    No hold, lookahead or change to the audio timeline.
    """
    if cv is None or previous is None or not len(frames) or previous.shape != frames[0].shape:
        return frames
    side = previous.shape[0]
    if side not in (512, 1024) or previous.shape != (side, side, 3):
        return frames

    def luma(rgb):
        mode = cv.INTER_LINEAR if onset else cv.INTER_AREA
        return cv.cvtColor(cv.resize(rgb, (192, 192), interpolation=mode), cv.COLOR_RGB2GRAY)

    before = luma(previous)
    result = None
    grid = None
    # At speech onset only ease the upper face. A second warp of the
    # registered jaw or torso can shift articulation and bend clothing.
    height = int(.58 * side) if onset else side
    for i, mix in enumerate((.24, .55, .84)[:len(frames)]):
        after = luma(frames[i])
        if not 1.2 < cv.mean(cv.absdiff(before, after))[0] < 24:
            break
        back = cv.calcOpticalFlowFarneback(after, before, None, .5, 3, 15, 3, 5, 1.1, 0)
        if np.percentile(np.linalg.norm(back, axis=2), 95) > 11:
            break
        if result is None:
            result = frames.copy()
            y, x = np.indices((height, side), dtype=np.float32)
            grid = np.stack((x, y), axis=-1)
        delta = cv.resize(back * (side / 192), (side, side))[:height]

        def sample(rgb, factor):
            coords = cv.addWeighted(grid, 1, delta, factor, 0)
            return cv.remap(rgb, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

        src = sample(previous, mix)
        dst = sample(frames[i], mix - 1)
        cv.addWeighted(src, 1 - mix, dst, mix, 0, dst=result[i, :height])
        if onset:
            lo = int(.48 * side)
            for row in range(lo, height):
                w = (row - lo) / (height - lo)
                cv.addWeighted(result[i, row], 1 - w, frames[i, row], w, 0, dst=result[i, row])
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
