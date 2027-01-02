#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build matched local images without sending .git, models or deploy state to Docker."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def stage(src, dest, names):
    dest.mkdir(exist_ok=True)
    for name in names:
        path = src / name
        if path.is_dir():
            shutil.copytree(path, dest / name, symlinks=True, ignore=shutil.ignore_patterns(
                "__pycache__", ".git", "node_modules", "*.plan", "*.onnx", "*.wav", "*.glit",
                "*.safetensors", ".env*", "*.npz", "*.npy", "*.bin", ".pytest_cache"))
        else:
            shutil.copyfile(path, dest / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glitter", type=Path, required=True)
    parser.add_argument("--lite", type=Path, required=True)
    parser.add_argument("--tag", default="perception")
    parser.add_argument("--only", choices=["gateway", "glitter"])
    args = parser.parse_args()
    if not (args.glitter / "sparkles/parakeet/perception.hpp").is_file():
        parser.error("missing Glitter perception source")
    if (not (args.lite / "src/familiarity.js").is_file()
            or "sparklive/perception" not in (args.lite / "src/cli.js").read_text()):
        parser.error("missing Runtime Lite perception support")
    for name in [args.only] if args.only else ["gateway", "glitter"]:
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            if name == "gateway":
                stage(ROOT, dest, ["bridge", "gateway", "studio", "sdk", "web", "bin", "tools"])
                stage(args.lite, dest / "local-lite", ["src", "packages", "sandbox", "LICENSE", "package.json"])
                flags = ["--build-arg", "LITE_SOURCE=local-lite/", "--build-arg", "PERCEPTION_CPU=1"]
            else:
                stage(args.glitter, dest / "local-glitter",
                      ["CMakeLists.txt", "cmake", "src", "include", "tools", "sparkles", "tests", "LICENSE", "CREDITS.md"])
                flags = ["--build-arg", "GLITTER_SOURCE=checkout"]
            subprocess.run(["docker", "build", "-f", str(ROOT / "deploy" / ("Dockerfile." + name)),
                            *flags, "-t", "sparklive-" + name + ":" + args.tag, folder], check=True)


if __name__ == "__main__":
    main()
