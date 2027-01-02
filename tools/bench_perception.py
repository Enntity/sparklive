#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired foreground timing, with identical ASR cache predecessors. No transcripts are written."""
import argparse
import json
from pathlib import Path
import statistics
import time
import urllib.request


def read(base, pcm, on):
    req = urllib.request.Request(base + "/v1/audio/transcriptions" + ("?perception=1" if on else ""),
                                 pcm, headers={"Content-Type": "audio/wav"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.load(r)
    elapsed = (time.perf_counter() - start) * 1000
    if not data.get("ok") or on != ("perception" in data):
        raise RuntimeError("unexpected response, confirm plan or probe is active")
    return data, elapsed


def run(base, wavs, repeats):
    clips = [path.read_bytes() for path in wavs]
    if len(clips) < 2:
        raise ValueError("need at least two WAVs")
    rows = []
    for n in range(repeats + 1):
        a, b = bool(n % 2), not bool(n % 2)
        blocks = {}
        for enabled in (a, b):
            read(base, clips[-1], enabled)
            blocks[enabled] = [read(base, x, enabled) for x in clips]
        for i, ((off, t0), (on, t1)) in enumerate(zip(blocks[False], blocks[True])):
            if off["text"] != on["text"] or off["prosody"] != on["prosody"]:
                raise RuntimeError(f"recognition changed on clip {i} pass {n}")
            if n:
                rows.append(dict(clip=i, cycle=n, off=t0, on=t1, delta=t1-t0,
                                 engine_off=off["total_ms"], engine_on=on["total_ms"]))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", type=Path, nargs="+")
    cli.add_argument("--base", default="http://127.0.0.1:8791")
    cli.add_argument("--repeats", type=int, default=10)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    rows = run(args.base, args.files, args.repeats)
    args.output.write_text(json.dumps(rows, indent=2))
    print(len(rows), "equal pairs")
    for key in ("off", "on", "delta", "engine_off", "engine_on"):
        values = [r[key] for r in rows]
        print(key, "median", round(statistics.median(values), 3),
              "p95", round(statistics.quantiles(values, n=100, method="inclusive")[94], 3))
