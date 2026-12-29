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


def _retime(a, b, t):
    """Interpolate only neighboring samples of one take during offline retiming."""
    import cv2 as cv

    if t <= 0 or np.array_equal(a, b):
        return a
    h, w = a.shape[:2]
    def gray(frame):
        small = cv.resize(frame, (256, 256), interpolation=cv.INTER_AREA)
        return cv.cvtColor(small, cv.COLOR_RGB2GRAY)
    flow = cv.calcOpticalFlowFarneback(gray(a), gray(b), None, .5, 3, 21, 4, 7, 1.5, 0)
    flow = cv.resize(cv.GaussianBlur(flow, (0, 0), 3), (w, h)) * np.array([w / 256, h / 256], np.float32)
    grid = np.indices((h, w), dtype="f")[::-1].transpose(1, 2, 0)
    def sample(frame, offset):
        return cv.remap(frame, grid + offset * flow, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    return cv.addWeighted(sample(a, -t), 1 - t, sample(b, 1 - t), t, 0)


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
    # Each cycle owns its opening sample. The last source sample belongs
    # to the next cycle if it is already home. Never interpolate to or
    # from an independent photograph. Check the actual cut after encoding.
    for edge in (frames[0], frames[-1]):
        if np.mean((edge.astype("f") - home) ** 2) > 255**2 * 10**(-2.5):
            raise ValueError("Face detail too far from the home portrait")
    if still_steps([frames[len(frames) - stop - 1], home]):
        stop += 1
    frames = frames[start:len(frames) - stop]
    if len(frames) < 12:
        raise ValueError("Too little motion after removing holds")
    padding = target - len(frames) - start - stop
    lead = start + padding // 2
    tail = stop + padding - padding // 2
    # Keep the middle at 1x. Only distribute trimmed holds or fractional
    # playback chunks across adjacent samples of the original performance.
    span = min(max(24, landing_span * 6), len(frames) // 3)
    yield home
    for i in range(1, target):
        remaining = target - i - 1
        if i < span + lead:
            t = i * span / (span + lead)
        elif remaining < span + tail:
            t = len(frames) - 1 - remaining * span / (span + tail)
        else:
            t = i - lead
        lo = int(t)
        yield frames[lo] if t == lo else _retime(frames[lo], frames[lo + 1], t - lo)


def _edge_cost(edge, *, stop=True):
    """Peak velocity change on approach to rest, in 512px pixels/frame²."""
    from gateway.trajectory import _flow, _luma

    images = [_luma(frame) for frame in edge]
    velocity = [_flow(a, b)[22:130:3, 29:131:3] for a, b in zip(images, images[1:])]
    if stop:
        velocity.append(np.zeros_like(velocity[0]))
    return float(max(np.percentile(np.linalg.norm(b-a, axis=2), 85)
                     for a, b in zip(velocity, velocity[1:])) * 512 / 160)


def _glide(frames, home, span):
    """The last `span` frames played at an even, easing pace that is still slightly moving at the
    portrait, where the next clip carries on. A full stop there shows as a pause."""
    from gateway.trajectory import _flow, _luma

    path = [*frames[-span - 1:], home]
    images = [_luma(frame) for frame in path]
    def change(i):
        """How far a step goes, in 512px pixels, or how much the picture changes where nothing moves."""
        moved = np.percentile(np.linalg.norm(_flow(images[i], images[i + 1])[22:130:3, 29:131:3], axis=2), 85) * 3.2
        return max(.12, float(moved), float(np.sqrt(np.mean((path[i][::2, ::2].astype("f") - path[i + 1][::2, ::2]) ** 2))) / 4)

    steps = [change(i) for i in range(len(path) - 1)]  # a held frame still takes a little of the time
    covered = np.concatenate([[0], np.cumsum(steps)])
    total, count = covered[-1], len(steps)
    pace = min(steps[0] * count, 2.5 * total)  # carry on at the speed of the frame before
    arrive = .6 * total
    x = np.arange(1, count) / count
    at = np.interp(pace * (x**3 - 2 * x**2 + x) + total * (3 * x**2 - 2 * x**3) + arrive * (x**3 - x**2),
                   covered, np.arange(count + 1))
    return [*frames[:-span], *(_retime(path[int(t)], path[min(int(t) + 1, count)], float(t - int(t))) for t in at)]


def paced(frames, home, *, opening=True):
    """A take that hurries to or from the portrait, or waits just short of it, given its time back.
    The return keeps its own frames and its length: the pause is spent on the journey. An opening
    that was right as it was filmed is better left alone."""
    out = _glide(list(frames)[::-1], home, 24)[::-1] if opening else list(frames)
    out = _glide(out, home, min(48, len(frames) // 2))
    return [home, *out[1:]]


def finish_edges(frames, home, **options):
    """Choose the least abrupt landing from the same take, before encoding."""
    # Keep the original gate and fallback. This pass never requests new video.
    standard = list(aligned(frames, home, **options))
    if home.shape != (512, 512, 3) or options.get("imported"):
        return standard, 3

    def loss(seq):
        return _edge_cost([*seq[-9:], home])

    baseline = loss(standard)
    best, chosen = standard, 3
    if baseline > 1.1:
        for span in (6, 8):
            try:
                candidate = list(aligned(frames, home, landing_span=span, **options))
            except ValueError:
                continue
            if still_steps(candidate[::-1]):
                continue
            cost = loss(candidate)
            # Ignore codec-scale improvements. Keep the shortest good fit.
            if cost < baseline * .85:
                best, baseline, chosen = candidate, cost, span
    return best, chosen


def matched_reel(paths, decode, report, *, home=None):
    """Play half-open cycles [home, next home). Measure cuts without modifying motion."""
    from itertools import islice

    previous = last = prior_name = None
    for name, path in paths:
        stream = iter(decode(path))
        head = list(islice(stream, 2))
        if len(head) < 2:
            raise ValueError(f"Missing entry frames for {name}")
        if home is not None:
            head[0] = home
        if last is not None:
            change = round(_edge_cost([previous, last, *head], stop=False), 3)
            report.append({"from": prior_name, "to": name, "matched": False,
                           "shared_home": home is not None,
                           "raw_acceleration": change, "entry_acceleration": change})
        yield from head
        previous, last = head[-2:]
        for frame in stream:
            previous, last = last, frame
            yield frame
        prior_name = name
