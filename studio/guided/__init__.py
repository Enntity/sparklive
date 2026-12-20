# SPDX-License-Identifier: Apache-2.0
"""Local motion pack authoring. Keep optional dependencies out of CLI startup."""

from pathlib import Path

IDLES = ("idle-warm", "idle-warm-b", "idle-warm-c", "idle-warm-d")
FILMED = (*IDLES, "laugh")
GESTURES = ("nod", "head-shake")
DEFAULTS = (*IDLES, *GESTURES)


def configure(parser):
    sub = parser.add_subparsers(dest="guided_action", required=True)
    bundle = sub.add_parser("bundle", help="Export compiled Studio packs as one installable ZIP")
    bundle.add_argument("packs", type=Path, nargs="+", help="Finished directories with source/ and banks/")
    bundle.add_argument("--output", required=True, type=Path)
    bundle.add_argument("--minds", type=Path, help="Include only the selected avatars' persona text")
    ref = sub.add_parser("reference", help="Prepare a fresh source from an LTX frame or one VAE round trip")
    ref.add_argument("--pack", type=Path, required=True)
    ref.add_argument("--output", type=Path, required=True)
    mode = ref.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video", type=Path, help="Select a sharp interior frame from an existing listening take")
    mode.add_argument("--ltx-pack", type=Path, help="Use this LTX pack's video encoder and decoder")
    ref.add_argument("--renderer", default="glitter-guided-motion")
    for command in ("setup", "prepare", "render", "finish", "repair"):
        p = sub.add_parser(command)
        if command in ("setup", "prepare"):
            p.add_argument("--models", type=Path, required=command == "setup")
        if command not in ("setup", "repair"):
            p.add_argument("--work", type=Path, required=True)
        if command in ("prepare", "finish", "repair"):
            p.add_argument("--glitter-url", default="http://127.0.0.1:8791")
        if command == "prepare":
            p.add_argument("--pack", type=Path, required=True)
            prompt = p.add_mutually_exclusive_group()
            prompt.add_argument("--prompt-cache", type=Path)
            prompt.add_argument("--prompt", type=Path)
            p.add_argument("--resume", action="store_true",
                           help="Resume interrupted filming, keeping verified references and completed takes")
            selection = p.add_mutually_exclusive_group()
            selection.add_argument("--clips", nargs="+", choices=(*FILMED, *GESTURES), default=DEFAULTS)
            p.add_argument("--seed", type=int, default=12917)
            p.add_argument(
                "--reference", choices=("auto", "source"), default="auto",
                help="Select an LTX frame for fresh listening builds, or keep the source portrait",
            )
            selection.add_argument(
                "--audition", action="store_true",
                help="One compact idle and one nod, no retries, preview only",
            )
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
        if command == "repair":
            p.add_argument("--pack", type=Path, required=True)
            p.set_defaults(clips=[], seed=0)
        if command in ("finish", "repair"):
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
