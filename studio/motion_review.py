# SPDX-License-Identifier: Apache-2.0
"""Review movement in decoded, centered Studio portraits. No detector or model download."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any


LANDING_FRAMES = 10  # legacy engine portrait fade
HOME_RESIDUAL_OK = 0.15  # how far from the portrait an idle may be when its landing starts
# A gesture is still settling then (0.25-0.35 lands well); one whose hands are still up is at 0.7.
GESTURE_RESIDUAL_OK = 0.45
# A hand can still be coming to rest when a gesture lands. For a head
# gesture a displacement over 3% of the frame can leave two sets of eyes.
HEAD_OFFSET_OK = 0.03
# Those that a still picture shows. A nod or a wink is told by its movement alone.
LARGE_GESTURES = frozenset({"wave", "thumbs-up", "peace", "shrug", "laugh"})
MIN_MOTION = 0.008  # weak pixel change needs corroboration across the head
# Appearance change above this threshold needs additional motion checks.
# A textured portrait can easily exceed it while barely turning.
REST_REACH_OK = 0.30
# Allow three cells on the 80 x 80 review grid in a quarter second.
REST_FACE_STEP_OK = 3 / 80
# The video model sometimes pushes its camera in, 6-7%, and pulls back as the clip comes home. The
# clips of hand-made packs zoom under 3%, a lean towards the camera included, and a take that pushes
# in goes past that. A clip to rest on is held closer than an accent.
ZOOM_OK = 0.045
REST_ZOOM_OK = 0.03


def _tracks(small: Any) -> Any:
    """Track the brow, lower face and shoulders independently in frame units.

    A small Lucas-Kanade solve per band between adjacent blurred frames avoids
    matching a large excursion directly to the starting pose. Center each
    band to suppress uniform exposure changes. Weak textures vote less.
    """
    import numpy as np

    gy, gx = np.gradient(small, axis=(1, 2))
    delta = small[:-1] - small[1:]

    def band(top: int, bottom: int, left: int, right: int) -> Any:
        region = np.s_[:, top:bottom, left:right]

        def centered(field: Any) -> Any:
            v = (field[:-1][region] + field[1:][region]) * 0.5
            # Ignore gradients below the codec noise floor. A faint moving
            # pattern across a plain shirt can otherwise dominate a whole band.
            v = np.where(np.abs(v) >= 1.5, v, 0)
            return v - v.mean(axis=(1, 2), keepdims=True)

        def dot(a: Any, b: Any) -> Any:
            return (a * b).mean(axis=(1, 2))

        x, y = centered(gx), centered(gy)
        diff = delta[region] - delta[region].mean(axis=(1, 2), keepdims=True)
        xx, xy, yy = dot(x, x) + 0.1, dot(x, y), dot(y, y) + 0.1
        dx, dy = dot(x, diff), dot(y, diff)
        step = np.stack([yy * dx - xy * dy, xx * dy - xy * dx]) / (xx * yy - xy * xy)
        path = np.cumsum(step, axis=1) / small.shape[1]
        return np.pad(path, ((0, 0), (1, 0)))

    # Studio decodes every aspect ratio on the same normalized 80 x 80 grid.
    return np.stack([
        band(16, 37, 24, 56), band(35, 54, 24, 56), band(53, 75, 14, 66),
        band(23, 45, 21, 39), band(23, 45, 41, 59),
        # Outer clavicles, below the hair and away from the moving jaw.
        band(60, 78, 3, 25), band(60, 78, 55, 77),
    ])


def _beat(path: Any) -> Any:
    """At each frame, how far did the feature go and come back within a beat?"""
    import numpy as np

    # Up to one second each way at Studio's 25 fps. A slow drift back to the
    # portrait, or a held pose at the end, cannot complete a quick gesture.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(path, 25, mode="edge"), 26)
    return path - np.maximum(windows[:len(path)].min(axis=1), windows[25:].min(axis=1))


def portrait_motion(small: Any, landing: int) -> dict[str, float]:
    """Measure the performance before the forced landing can supply any movement."""
    import numpy as np

    tracks = _tracks(small[:max(2, len(small) - landing)])
    # A short median removes isolated decoder glitches and one-frame jumps.
    padded = np.pad(tracks, ((0, 0), (0, 0), (2, 2)), mode="edge")
    tracks = np.median(np.lib.stride_tricks.sliding_window_view(padded, 5, axis=2), axis=-1)
    brow, jaw, shoulders, left_face, right_face, left_arm, right_arm = tracks
    # Both shoulders must rise and settle before the landing. A tilt or
    # one-sided shrug alone does not count as a complete breath.
    arms = np.maximum(left_arm[1], right_arm[1])
    shoulder_lift = min(float(arms[0]), float(arms[-1])) - float(arms.min())
    x, y = (brow + jaw) / 2
    # Maximum displacement in a quarter second (Studio runs at 25 fps).
    # Include both cheeks so rotating around the nose cannot hide a quick turn.
    face = np.stack([(brow + jaw) / 2, left_face, right_face])
    speed = np.linalg.norm(face[..., 6:] - face[..., :-6], axis=1)
    # Integrated flow can drift several pixels over a ten-second shot.
    # For a loop we can also measure displacement from the known home
    # pose backwards across just the final easing interval. Corroborate
    # that with a direct two-frame measurement against the opening pose.
    before = max(1, len(small) - landing - 1)
    back = _tracks(small[before:][::-1])[:, :, -1]
    direct = _tracks(small[[0, before]])[:, :, -1]
    ends = np.stack([back, direct])
    center = (ends[:, 0] + ends[:, 1]) / 2
    cheeks = ends[:, 3:5]
    # Blinks can spike either cheek track for a frame. Bound sustained
    # motion and the largest simultaneous step on both sides separately.
    both = np.minimum(speed[1], speed[2])
    # Count a dip only when both parts of the head participate. A blink
    # moves the upper region alone. A glance can move much farther sideways.
    # Require relative movement against the shoulders so an entire picture
    # sliding down and up cannot pass. Allow for a smaller motion of the jaw.
    # A tilt can pull the middle of the face down while lifting one side.
    # Measure both sides at the same instant so a tilt cannot supply the beat.
    dip = np.minimum.reduce([
        _beat(y), 2 * _beat(brow[1]), 2 * _beat(jaw[1]), 2 * _beat(y - shoulders[1]),
        _beat(left_face[1]), _beat(right_face[1]),
    ])
    # A head shake reverses direction. A turn to one side and a return
    # through the landing alone do not provide both beats.
    right, left = _beat(x).max(), _beat(-x).max()
    relative = x - shoulders[0]
    turn = min(max(right, left), 2 * min(right, left), 2 * _beat(relative).max(), 2 * _beat(-relative).max())
    # A flat-colour illustration can move several pixels while changing very
    # little texture. Subtract disagreement between the two tracks, so a
    # blink in one band alone contributes nothing.
    common = (np.linalg.norm(brow + jaw, axis=0) - np.linalg.norm(brow - jaw, axis=0)) / 2
    return {
        "face_step_p95": float(np.percentile(speed, 95)) if speed.size else 0.0,
        "both_step_6": float(both.max(initial=0)),
        "end_center": float(np.linalg.norm(center, axis=-1).max()),
        "end_cheeks": float(np.linalg.norm(cheeks, axis=-1).max()),
        "face_step_6": float(speed.max(initial=0)),
        "head_travel": float(common.max()),
        "shoulder_lift": shoulder_lift,
        "posture": float(np.linalg.norm(tracks[1:3], axis=1).max()),
        "dip": float(dip.max()),
        "tilt": float(np.ptp(left_face[1] - right_face[1])),
        "landing_offset": float(np.hypot(x[-1], y[-1])),
        "face_return": float(np.linalg.norm(face[:, :, -1], axis=1).max()),
        "sway": float(np.ptp(x)),
        "from_center": float(np.hypot(x, y).max()),
        "turn": float(turn),
        "vertical": float(np.ptp(y)),
    }


def _review_grid(gray: Any) -> Any:
    """A common low-pass portrait for camera and body tracking."""
    import numpy as np

    n = gray.shape[1] // 2
    small = gray.reshape(len(gray), n, 2, n, 2).mean(axis=(2, 4))
    for axis in (1, 2):
        pad = np.pad(small, [(0, 0) if a != axis else (2, 2) for a in range(3)], mode="edge")
        small = sum(
            w * np.take(pad, range(k, k + n), axis=axis) for k, w in enumerate((1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16))
        )
    return small


def _peak_zoom(small: Any) -> float:
    """The most a clip's picture grows or shrinks against its first frame, as a fraction: for each
    frame, the least-squares scale and shift that carry the first frame onto it. A camera takes the
    head and the shoulders along together. In a nod or a tilt the head alone grows or shrinks."""
    import numpy as np

    n = small.shape[1]
    first = small[0]
    gy, gx = np.gradient(first)
    yy, xx = np.mgrid[0:n, 0:n] - (n - 1) / 2

    def scale(top: int, bottom: int) -> Any:
        part = (slice(top, bottom), slice(5, n - 5))
        basis = np.stack([(gx * xx + gy * yy)[part].ravel(), gx[part].ravel(), gy[part].ravel()], axis=1)
        change = (small - first)[(slice(None), *part)].reshape(len(small), -1).T
        return np.linalg.lstsq(basis, change, rcond=None)[0][0]

    whole, head, body = scale(5, n - 5), scale(5, n * 9 // 16), scale(n * 13 // 20, n - 5)
    return float(np.where(head * body > 0, np.abs([whole, head, body]).min(axis=0), 0).max())


def zoomed(home: bytes, painted: bytes) -> float:
    """How much larger or smaller a painting shows what the portrait shows."""
    import numpy as np
    from PIL import Image

    return _peak_zoom(_review_grid(np.stack([
        np.asarray(Image.open(io.BytesIO(png)).convert("L").resize((160, 160)), dtype=np.float32) for png in (home, painted)])))


def _margins(gray: Any) -> Any:
    """Side strips above shoulder height on the 160px review grid."""
    import numpy as np

    return np.stack((gray[..., 10:91, :19], gray[..., 10:91, -19:]), axis=-3).astype("f", copy=False)


def backdrop_detail(frame: Any) -> float:
    """Texture on the quieter side, so hair along one edge can pass."""
    import numpy as np

    sides = _margins(frame)
    return float(min(sum(np.abs(np.diff(sides, axis=i)).mean(axis=(1, 2)) for i in (1, 2))))


def backdrop_drift(gray: Any) -> float:
    """Persistent side detail changing relative to home, ignoring exposure shifts."""
    import numpy as np

    sides = _margins(gray)
    delta = sides - sides[0]
    delta -= np.median(delta, axis=(2, 3), keepdims=True)
    return float(np.percentile(np.abs(delta).mean(axis=(2, 3)), 90, axis=0).min())


def review_landing(entry: dict) -> int:
    """Match the review window to the recorded authoring recipe."""
    history = entry.get("review")
    takes = history.get("takes") if isinstance(history, dict) else None
    if isinstance(takes, list) and takes and isinstance(takes[-1], dict) and "raw_endpoint_db" in takes[-1]:
        # This source already passed its pre-correction review on the raw return.
        return 1
    if entry.get("transition") == "registered-return":
        return 6
    return LANDING_FRAMES


def clip_quality(mp4_path: Path, *, landing: int = LANDING_FRAMES) -> dict[str, Any] | None:
    """How a filmed clip moves, how far its camera zooms, and how nearly it is back on its first
    frame when its landing starts. None when the file cannot be read."""
    try:
        import av
        import numpy as np

        with av.open(str(mp4_path)) as container:
            gray = np.stack(
                [
                    frame.reformat(width=160, height=160, format="gray").to_ndarray().astype(np.float32)
                    for frame in container.decode(video=0)
                ]
            )
    except Exception:
        return None
    if len(gray) < 2:
        return None
    contrast = max(24.0, float(gray[0].std()))  # as in the engine: less is a dark or foggy picture, whose noise is no move
    from_home = np.abs(gray - gray[0]).mean(axis=(1, 2)) / contrast
    small = _review_grid(gray)
    mse = float(np.mean((gray[-1] - gray[0]) ** 2))
    # The smallest change over any full second catches a clip which freezes
    # for a stretch even if a large movement elsewhere lifts its mean.
    steps = np.abs(small[1:] - small[:-1]).mean(axis=(1, 2)) / contrast
    held = len(steps) >= 25 and np.convolve(steps, np.ones(25) / 25, mode="valid").min() < 0.001
    return {
        "held": bool(held),
        "backdrop_detail": backdrop_detail(gray[0]),
        "backdrop_drift": backdrop_drift(gray),
        **portrait_motion(small, landing),
        "seam_db": float(10 * np.log10(255 ** 2 / max(1e-6, mse))),
        "frames": len(gray),
        "motion": float(np.abs(gray[1:] - gray[:-1]).mean() / contrast),
        "reach": float(from_home.max()),
        "zoom": _peak_zoom(small),
        "residual": float(from_home[max(0, len(gray) - 1 - landing)]),
    }


WEAK_NOD = "dipped the chin and lifted it again"


def motion_miss(
    quality: dict[str, Any], *, one_shot: bool = False, rest: bool = False, clip_id: str = ""
) -> str:
    """The beat that was missing, for both the retry policy and Studio's progress line."""
    if quality["seam_db"] < 35:
        return "closed the loop"
    if quality["residual"] > (GESTURE_RESIDUAL_OK if one_shot else HOME_RESIDUAL_OK):
        return "came back to the portrait"
    # A hand may still be moving as a gesture ends. In a facial performance
    # that tolerance can produce two sets of eyes during the final blend.
    # Check both cheeks independently: a tilt can cancel in the mean.
    if clip_id in {"laugh", "smile"}:
        returned = quality.get("face_return", quality.get("landing_offset", 1.0))
        if quality.get("frames", 0) >= 192 and "end_cheeks" in quality:
            returned = max(quality["end_center"], quality["end_cheeks"])
        if quality["residual"] > HOME_RESIDUAL_OK or returned > 0.018:
            return "settled the expression before the final blend"
        if quality["zoom"] > ZOOM_OK:
            return "held its framing"
    if clip_id in {"nod", "head-shake"}:
        if quality["landing_offset"] > HEAD_OFFSET_OK:
            return "returned the face before the final blend"
        if quality["zoom"] > ZOOM_OK:
            return "held its framing"
    # A face can blink while its jaw and shoulders remain perfectly still.
    # Posture and direction use fractions of the frame, independent of contrast.
    if quality["held"]:
        return "kept moving throughout"
    # A full cell of corroborated head travel on the 80x80 review grid
    # supplies independent evidence for a quiet, low-texture performance.
    weak = quality["motion"] < MIN_MOTION and quality["head_travel"] < 1 / 80
    if not one_shot and (weak or quality["posture"] < 0.008):
        return "moved beyond a blink"
    if not one_shot and quality["zoom"] > (REST_ZOOM_OK if rest else ZOOM_OK):
        return "held its framing"
    if rest and quality["reach"] > REST_REACH_OK:
        # Bright hair and detailed clothing can change many pixels even
        # in a slow breath. Require evidence from the full performance and
        # both sides of the face before admitting a larger appearance change.
        travel = max(quality[k] for k in ("head_travel", "posture", "sway", "vertical", "tilt"))
        small = (
            quality["reach"] < 0.40 and travel <= 0.035
            and quality["zoom"] <= 0.01 and quality["residual"] <= 0.12
        )
        # A slow change of head angle can move both cheeks a long way
        # over five seconds. Check the speed and actual gesture beats
        # separately from the total excursion and the final landing.
        quiet = (
            quality.get("frames", 0) >= 120
            and quality["reach"] <= 0.56
            and quality.get("face_step_6", 1) <= REST_FACE_STEP_OK
            and max(quality["dip"], quality["turn"]) < 0.02
            and max(quality["sway"], quality["vertical"], quality["head_travel"]) <= 0.065
            and travel <= 0.098
            and quality["landing_offset"] <= 0.012
            and quality.get("face_return", 1) <= 0.018
            and quality["motion"] <= 0.036
        )
        # For a long idle, avoid treating accumulated tracking error as
        # failure to come home. Keep the same framing and residual gates.
        # A lateral beat must be large relative to the entire movement
        # to read as a shake, as in the head-shake test below.
        listening = (
            quality.get("frames", 0) >= 192
            and quality.get("end_center", 1) <= 0.012
            and quality.get("end_cheeks", 1) <= 0.018
            and quality["reach"] <= 0.56 and quality["motion"] <= 0.036
            and quality["face_step_6"] <= 4 / 80
            and quality["both_step_6"] <= REST_FACE_STEP_OK
            and quality["face_step_p95"] <= 2.5 / 80
            # A slow lean to either side can span twice the departure
            # from home. Limit displacement from home throughout the take.
            and quality["from_center"] <= 0.065
            and quality["tilt"] <= 0.098 and quality["posture"] <= 0.12
            and quality["dip"] < 0.02
            and quality["turn"] < max(0.02, 0.7 * quality["vertical"], 0.4 * quality["sway"])
        )
        if not (small or quiet or listening):
            return "stayed quiet"
    if clip_id in LARGE_GESTURES and quality["posture"] < 0.008:
        return "moved beyond a blink"
    if clip_id == "nod" and quality["dip"] < max(0.02, quality["sway"], quality["tilt"]):
        return WEAK_NOD
    # A centered nod can be more emphatic. Combining a deep dip with
    # large sideways movement or tilt reads as a bow much sooner.
    if clip_id == "nod" and quality["dip"] + max(quality["sway"], quality["tilt"]) > 0.15:
        return "kept the nod small enough for conversation"
    # A small wobble on the way into profile can produce two local
    # extrema. A centered sweep from rest scores half the full range.
    # Leave some tolerance for natural asymmetry and tracking noise.
    if clip_id == "head-shake" and quality["turn"] < max(0.015, 0.7 * quality["vertical"], 0.4 * quality["sway"]):
        return "shook the head from side to side"
    return ""


def clip_is_natural(
    quality: dict[str, Any] | None, *, one_shot: bool = False, rest: bool = False, clip_id: str = ""
) -> bool:
    return quality is not None and not motion_miss(quality, one_shot=one_shot, rest=rest, clip_id=clip_id)
