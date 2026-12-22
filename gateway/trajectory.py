# SPDX-License-Identifier: Apache-2.0
"""Carry pose and velocity through a decoded portrait cut, without a dissolve."""

import numpy as np

try:
    import cv2 as cv
except (ImportError, OSError):
    cv = None


def _luma(image):
    return cv.cvtColor(cv.resize(image, (160, 160), interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY)


def _flow(a, b):
    # Model broad movement, not individual phonemes or blinking eyelids.
    raw = cv.calcOpticalFlowFarneback(a, b, None, .5, 3, 19, 3, 5, 1.1, 0)
    return cv.GaussianBlur(raw, (0, 0), 5)


def _speed(flow):
    face = flow[22:130:3, 29:131:3]
    return float(np.median(np.linalg.norm(face, axis=2))) * (512 / 160)


def _limit(vector, norm):
    return vector * np.minimum(1., norm / np.maximum(.001, np.linalg.norm(vector, axis=2, keepdims=True)))


def fit(before, last, first, second):
    """Fit an inertial offset in the coordinates of the incoming performance.

    Require intra-subject correspondence. A cut or occlusion should not drag
    one scene into another. All thresholds are on a 512px reference grid.
    """
    if cv is None or before is None or last is None or first.shape not in ((512, 512, 3), (1024, 1024, 3)):
        return None
    if any(x.shape != first.shape for x in (before, last, second)):
        return None
    a, b = _luma(last), _luma(first)
    region = np.s_[22:130, 29:131]
    residual = cv.mean(cv.absdiff(a[region], b[region]))[0]
    if residual > 45:
        return None
    # Flow is measured backwards at the incoming pixels. Reproject the
    # previous velocity into that same coordinate system.
    back = _flow(b, a)
    y, x = np.indices(a.shape, dtype=np.float32)
    coords = np.stack((x, y), axis=-1) + back
    def into_first(frame):
        return cv.remap(frame, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    error = cv.mean(cv.absdiff(into_first(a)[region], b[region]))[0]
    if error > 10 and hasattr(cv, "DISOpticalFlow_create"):
        # A turned head can leave the local search window. Recover a wider
        # correspondence only if it explains more of the incoming picture.
        dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        wide = cv.GaussianBlur(dis.calc(b, a, None), (0, 0), 5)
        trial = np.stack((x, y), axis=-1) + wide
        moved = cv.remap(a, trial, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        loss = cv.mean(cv.absdiff(moved[region], b[region]))[0]
        if loss < error and loss < .7 * residual:
            back, coords, error = wide, trial, loss
    if error > 14 or error > .91 * residual + .6 or _speed(back) > 36:
        return None
    preceding = -into_first(_flow(a, _luma(before)))
    following = _flow(b, _luma(second))
    velocity = _limit(preceding, 2.3)
    jump = -back - velocity
    slope = following - velocity
    if _speed(jump) < 1.65 and _speed(slope) < 2.4:
        # A tilt can leave the nose still. Also measure the change across
        # the cheeks and shoulders, requiring support over a broad area.
        local = np.maximum(np.linalg.norm(jump[region], axis=2),
                           np.linalg.norm((jump - slope)[region], axis=2))
        if np.percentile(local, 85) * (512 / 160) < 1.4:
            return None
    # A local facial expression or incoherent patch is not a camera move.
    if np.percentile(np.linalg.norm(back[region], axis=2), 95) > 14:
        return None
    # For a tilt, preserve the geometry of the head instead of letting
    # independent cheek, hair and collar tracks shear away from the face.
    if _speed(jump) > 8:
        mask = np.zeros_like(a)
        mask[30:106, 44:116] = 255
        try:
            seed = np.eye(2, 3, dtype=np.float32)
            seed[:, 2] = -np.median(back[34:96:3, 49:111:3], axis=(0, 1))
            quality, transform = cv.findTransformECC(
                a, b, seed, cv.MOTION_EUCLIDEAN,
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 20, 1e-4), mask, 5)
        except cv.error:
            return None
        if quality < .65 or abs(transform[0, 1]) > .4:
            return None
        grid = np.stack((x, y), axis=-1)
        rigid = cv.transform(grid, transform) - grid
        if np.median(np.linalg.norm((rigid + back)[34:96:3, 49:111:3], axis=2)) > 4.5:
            return None
        # Transition from a rigid cranium to broad torso movement below the jaw.
        neck = np.clip((y - 78) / 35, 0, 1)[..., None]
        body = cv.GaussianBlur(-back, (0, 0), 13)
        body = _limit(body, 2.6)
        pose = rigid + _limit(-back - rigid, .9)
        jump = pose + (body - pose) * neck - velocity
    # Hermite decay joins both position and first derivative at the end.
    # Limit extrapolation so a fast nod cannot pull the next clip backward.
    edge = np.clip(np.minimum.reduce((x, 159-x, y, 159-y)) / 26, 0, 1)
    scale = edge[..., None] * edge[..., None] * (3 - 2 * edge[..., None]) * (first.shape[0] / 160)
    return (_limit(jump, 9.) * scale, _limit(slope, 1.4) * scale, 0, first.shape)


def apply(frames, state):
    """Consume as many frames as have arrived, leaving PCM and length alone."""
    if state is None or not len(frames):
        return frames, state
    offset, slope, index, shape = state
    side = frames.shape[1]
    if shape != frames.shape[1:]:
        return frames, None
    count = min(8 - index, len(frames))
    output = frames.copy()
    y, x = np.indices((side, side), dtype=np.float32)
    for i in range(count):
        t = (index + i) / 8
        small = ((1 + 2*t) * offset + (8*t) * slope) * (1 - t)**2
        field = cv.resize(small, (side, side), interpolation=cv.INTER_LINEAR)
        field[..., 0] += x
        field[..., 1] += y
        cv.remap(frames[i], field, None, cv.INTER_CUBIC, dst=output[i], borderMode=cv.BORDER_REPLICATE)
    index += count
    return output, ((offset, slope, index, shape) if index < 8 else None)


def join(before, last, frames, state=None):
    if cv is None or not len(frames):
        return frames, None
    try:
        if state is None and len(frames) >= 2:
            state = fit(before, last, frames[0], frames[1])
        return apply(frames, state)
    except cv.error:
        return frames, None


def join_speech(before, last, frames, state=None):
    """Register a large pose change inside the already available opening batch.

    The first generated picture may still follow the idle. Fitting only the
    first pair in that case treats the discontinuity as incoming velocity.
    Use the largest step in the first three frames, with no audio lookahead.
    """
    if (cv is None or not hasattr(cv, "DISOpticalFlow_create") or state is not None
            or before is None or last is None or len(frames) < 3
            or last.shape not in ((512, 512, 3), (1024, 1024, 3))
            or before.shape != last.shape or frames.shape[1:] != last.shape):
        return join(before, last, frames, state)

    def preview(image):
        # First reduce by a power of two on both supported canvas sizes.
        small = cv.resize(image, (256, 256), interpolation=cv.INTER_AREA)
        return cv.cvtColor(cv.resize(small, (160, 160)), cv.COLOR_RGB2GRAY)

    try:
        images = [preview(last), *map(preview, frames[:3])]
        region = np.s_[22:140, 30:130]
        steps = [cv.mean(cv.absdiff(a[region], b[region]))[0] for a, b in zip(images, images[1:])]
        i = int(np.argmax(steps))
        if 10 < steps[i] < 45:
            a, b = images[i:i+2]
            # Sample the incoming image on the *outgoing* grid. Inverting
            # a backward field by sign alone distorts large head rotations.
            solver = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
            pose = cv.GaussianBlur(solver.calc(a, b, None), (0, 0), 4)
            y, x = np.indices(a.shape, dtype=np.float32)
            grid = np.stack((x, y), axis=-1)
            # A collar moves with the torso. Use one translation across
            # its central seam, tapering into the shoulders and jaw.
            neck = np.clip((y - 96) / 24, 0, 1)[..., None]
            torso = np.median(pose[126:154, 68:92], axis=(0, 1))
            body = cv.GaussianBlur(pose, (0, 0), 11)
            body += np.exp(-((x - 80) / 36)**4)[..., None] * (torso - body)
            pose += neck**2 * (3 - 2 * neck) * (body - pose)
            aligned = cv.remap(b, grid + pose, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            error = cv.mean(cv.absdiff(a[region], aligned[region]))[0]
            if error < min(14, .8 * steps[i]) and 2 < _speed(pose) < 36:
                velocity = _limit(-_flow(images[0], preview(before)), 1.8)
                following = (_flow(b, images[i+2]) if i < 2 else np.zeros_like(pose))
                following = cv.remap(following, grid + pose, None, cv.INTER_LINEAR)
                # Clothing can cross the bottom of the crop.
                edge = np.clip(np.minimum.reduce((x, 159-x, y)) / 18, 0, 1)
                scale = (edge**2 * (3 - 2 * edge) * (last.shape[0] / 160))[..., None]
                field = (_limit(pose - velocity, 13.) * scale,
                         _limit(following - velocity, 1.6) * scale, 0, last.shape)
                result, carry = apply(frames[i:], field)
                if cv.mean(cv.absdiff(a[region], preview(result[0])[region]))[0] > 6:
                    from gateway.settle import release_expression
                    prior = frames[i-1] if i else last
                    result[:3-i] = release_expression(prior, result[:3-i], onset=True)
                if i:
                    result = np.concatenate((frames[:i], result))
                return result, carry
    except cv.error:
        pass
    return join(before, last, frames, state)
