# SPDX-License-Identifier: Apache-2.0
"""Local motion pack authoring. Keep optional dependencies out of CLI startup."""

from pathlib import Path

IDLES = ("idle-warm", "idle-warm-b", "idle-warm-c", "idle-warm-d")
GESTURES = ("nod", "head-shake")
DEFAULTS = (*IDLES, *GESTURES)


def configure(parser):
    sub = parser.add_subparsers(dest="guided_action", required=True)
    for command in ("setup", "prepare", "render", "finish"):
        p = sub.add_parser(command)
        if command in ("setup", "prepare"):
            p.add_argument("--models", type=Path, required=True)
        if command != "setup":
            p.add_argument("--work", type=Path, required=True)
        if command in ("prepare", "finish"):
            p.add_argument("--glitter-url", default="http://127.0.0.1:8791")
        if command == "prepare":
            p.add_argument("--pack", type=Path, required=True)
            prompt = p.add_mutually_exclusive_group(required=True)
            prompt.add_argument("--prompt-cache", type=Path)
            prompt.add_argument("--prompt", type=Path)
            p.add_argument(
                "--idle-prompt", type=Path, help="Optional separate cached prompt for idle performances"
            )
            p.add_argument("--clips", nargs="+", choices=DEFAULTS, default=DEFAULTS)
            p.add_argument("--seed", type=int, default=12917)
        if command == "render":
            p.add_argument(
                "--attempts",
                type=int,
                default=3,
                choices=range(1, 6),
                help="Bounded takes per motion, including the first",
            )
            p.add_argument(
                "--resume", action="store_true", help="Recheck the last render and retry rejected clips only"
            )
            p.add_argument("--renderer", default="glitter-guided-motion")
            p.add_argument("--ltx-pack", type=Path, required=True)
        if command == "finish":
            p.add_argument(
                "--source-only",
                action="store_true",
                help="Export a checked source pack without a running engine",
            )
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--skip-rejected-imports", action="store_true")
    parser.set_defaults(func=execute)


def execute(args):
    from .pipeline import run

    run(args)
    return 0
