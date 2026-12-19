#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CLI tool to mint a 6-register expressive Drama 3 voice bank from a single seed WAV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from studio.builder import DEFAULT_VOICE_SEED_TEXT, mint_expressive_voice_registers, slugify_avatar


def main() -> int:
    ap = argparse.ArgumentParser(description="Mint a 6-register Drama 3 expressive voice bank from one seed WAV.")
    ap.add_argument("--bank", type=Path, help="Installed voice bank for calibration")
    ap.add_argument("--entity", required=True, help="Registered avatar slug on the live Glitter server")
    ap.add_argument("--seed-wav", type=Path, required=True, help="Path to the 5-15 s seed WAV file")
    ap.add_argument("--seed-text", default=DEFAULT_VOICE_SEED_TEXT, help="Transcript of the seed WAV")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for register WAVs + registers.json")
    ap.add_argument("--glitter-url", default="http://127.0.0.1:8791", help="Live Glitter HTTP base URL")
    args = ap.parse_args()

    slug = slugify_avatar(args.entity)
    res = mint_expressive_voice_registers(
        args.glitter_url, slug, args.seed_wav, args.seed_text, args.out_dir, bank_path=args.bank
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
