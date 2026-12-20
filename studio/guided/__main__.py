# SPDX-License-Identifier: Apache-2.0
import argparse

from . import configure

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build guided portrait animation packs locally.")
    configure(parser)
    args = parser.parse_args()
    raise SystemExit(args.func(args))
