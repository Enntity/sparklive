# SPDX-License-Identifier: Apache-2.0
"""Audit a captured paired /ws/stream for discontinuities, without re-encoding.

Input: concatenated JPEGs and a headerless CSV with one row per packet:
arrival_ms,sequence,flags,pcm_bytes,jpeg_bytes. Times are receive times,
not presentation times. Measurements are in pixels at a 512px image width.
Requires numpy and opencv-python. No frames or audio leave the machine.
"""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np


def flow(prev, image):
    # Track features across the whole head and shoulders. A moving mouth or
    # blink alone should not qualify as a pose jump.
    mask = np.zeros_like(prev)
    mask[24:232, 35:221] = 255
    points = cv.goodFeaturesToTrack(prev, 180, .006, 6, mask=mask)
    if points is None:
        raise ValueError("No trackable features")
    nxt, valid, _ = cv.calcOpticalFlowPyrLK(prev, image, points, None, winSize=(25, 25), maxLevel=3)
    delta = (nxt - points)[valid == 1] * 2
    if len(delta) < 8:
        raise ValueError("Insufficient feature coverage")
    return float(np.median(np.linalg.norm(delta, axis=1)))


def read_pairs(stem):
    last = None
    with stem.with_suffix(".csv").open() as log, stem.with_suffix(".mjpg").open("rb") as source:
        for ms, seq, flags, pcm, size in csv.reader(log):
            if last is not None and int(seq) != (last + 1) % (1 << 32):
                raise ValueError(f"Sequence discontinuity at {seq}")
            last = int(seq)
            speaking = bool(int(flags) & 1)
            if speaking and int(pcm) != 3528:
                raise ValueError(f"Invalid speech pair at {seq}")
            data = source.read(int(size))
            if not data.endswith(b'\xff\xd9'):
                raise ValueError(f"Truncated JPEG at {seq}")
            img = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Cannot decode frame {seq}")
            yield int(ms), speaking, cv.resize(img, (256, 256), interpolation=cv.INTER_AREA)
        if source.read(1):
            raise ValueError("Trailing frames")


def listening_motion(images, flags):
    """Measure movement over 480 ms, omitting the 24-frame return from speech.

    Short adjacent-frame differences overemphasize codec noise. A median over
    intervals also prevents one emphatic nod from passing a frozen recording.
    """
    start = 0
    for i, speaking in enumerate(flags):
        if speaking:
            start = i + 25
        elif i - start == 12:
            yield flow(images[start], images[i])
            start = i


def audit(pairs, limit, sheet=None, idle_floor=1.5, frozen_frames=18):
    images, flags, times, moves = [], [], [], []
    for ms, spk, gray in pairs:
        moves.append(flow(images[-1], gray) if images else 0.)
        images.append(gray)
        times.append(ms)
        flags.append(spk)
    edges = [i for i in range(1, len(flags)) if flags[i] != flags[i-1]]
    if not edges:
        raise ValueError("Need both speech and idle frames")
    bad = [i for i, value in enumerate(moves) if value > limit]
    print(len(images), "pairs, peak", round(max(moves), 2), "px, above limit", len(bad))
    for i in edges:
        print(i, times[i], 'on' if flags[i] else 'off',
              'peak -2..+6', round(max(moves[max(0,i-2):i+7]), 2),
              'next', ' '.join('%.1f' % v for v in moves[i:i+6]))
    print('largest', [(int(i), times[i], round(moves[i], 1)) for i in np.argsort(moves)[-6:]])
    if sheet:
        rows = []
        for i in sorted(set(edges + sorted(bad, key=moves.__getitem__, reverse=True)[:8])):
            cells = []
            for j in range(i-2, i+5):
                k = min(len(images)-1, max(0, j))
                cell = cv.resize(images[k], (132,132))
                cv.putText(cell, str(k), (3,125), 0, .45, 255, 1, cv.LINE_AA)
                cells.append(cell)
            rows.append(np.hstack(cells))
        cv.imwrite(str(sheet), np.vstack(rows))
    # A stalled decoder can keep delivering distinct JPEGs and correctly
    # sized packets of room tone. Check for a sustained still pose while
    # the engine is actually claiming speech, separately from idle motion.
    if frozen_frames > 0:
        run = 0
        for i, movement in enumerate(moves):
            run = run + 1 if flags[i] and movement < .20 else 0
            if run == frozen_frames:
                raise ValueError(f"Near-static speech from frame {i-run+1} for at least {run} frames. "
                                 "Check the audio and silent_decodes counter.")
    if idle_floor > 0:
        windows = list(listening_motion(images, flags))
        if len(windows) >= 6:
            movement = float(np.median(windows))
            print("listening median", round(movement, 2), "px per 480 ms over", len(windows), "windows")
            if movement < idle_floor:
                raise ValueError(f"Listening motion below {idle_floor:g} px: check for a static portrait")
        else:
            print("Listening check skipped: fewer than six complete windows")
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem", type=Path)
    parser.add_argument("--limit", type=float, default=8.)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--idle-floor", type=float, default=1.5,
                        help="Minimum median displacement over 12 idle intervals. Zero disables this check.")
    parser.add_argument("--frozen-frames", type=int, default=18,
                        help="Flag this many near-static speaking frames in a row. Zero disables.")
    args = parser.parse_args()
    try:
        failures = audit(read_pairs(args.stem), args.limit, args.sheet, args.idle_floor, args.frozen_frames)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    raise SystemExit(int(bool(failures)))
