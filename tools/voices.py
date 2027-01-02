#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline administration of a private SparkLive voice gallery. Stop the gateway before changes."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gallery", type=Path)
    commands = cli.add_subparsers(dest="action", required=True)
    enroll = commands.add_parser("enroll")
    enroll.add_argument("name")
    enroll.add_argument("wav", nargs="+", type=Path)
    enroll.add_argument("--consent", required=True, action="store_true",
                        help="confirm the speaker has opted in to voice recognition")
    enroll.add_argument("--models", type=Path, required=True)
    commands.add_parser("list")
    commands.add_parser("forget").add_argument("name")
    args = cli.parse_args()
    path = args.gallery
    data = json.loads(path.read_text()) if path.exists() else {"version": 1, "voices": {}}
    if data.get("version") != 1 or not isinstance(data.get("voices"), dict):
        cli.error("incompatible gallery")
    voices = data["voices"]
    if args.action == "list":
        for name in sorted(voices):
            print(name)
        return
    if args.action == "forget":
        if args.name not in voices:
            cli.error("unknown label")
        del voices[args.name]
    else:
        if args.name in voices or len(voices) >= 32 or not re.fullmatch("[A-Za-z]{1,24}", args.name):
            cli.error("choose a new label (1-24 letters, 32 voices maximum)")
        if not 3 <= len(set(args.wav)) == len(args.wav) <= 8:
            cli.error("provide 3 to 8 distinct mono PCM16 16 kHz WAV files")
        import numpy as np
        from bridge.acoustic_context import Verifier, samples, unit
        reader = Verifier(args.models)
        vectors = []
        for wav in args.wav:
            if wav.stat().st_size > 1024 * 1024:
                cli.error("use short references under 1 MiB")
            x = samples(wav.read_bytes())
            if len(x) < 16000:
                cli.error("need at least one second of speech per file")
            vectors.append(reader.vector(x))
        voices[args.name] = unit(np.mean(vectors, axis=0)).tolist()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False)
    os.replace(f.name, path)


if __name__ == "__main__":
    main()
