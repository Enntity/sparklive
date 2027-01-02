#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Provision the CPU encoders at install time. Runtime never downloads anything."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
RCS = "https://huggingface.co/isocue/isocue-voice-rcs/resolve/v0.2.0/"
MODELS = {
    "laugh.onnx": (RCS + "voice_rcs_v1.int8.onnx",
                   "60074f352e2dda8abdf8a5d9838174de1b59f34bc2336acddd28ea234387d78b"),
    "RCS-LICENSE": (RCS + "LICENSE",
                    "db889abb2c1823bcda9d5743f8188ff3edaea880afb5768002446c6c461b2273"),
    "RCS-ATTRIBUTION.tsv": (RCS + "ATTRIBUTION.tsv",
                            "c9fe8edb404ad7be8ebc0f7caadb09f4d55f980d252d9b07763c0b5c1b74f222"),
    "voice.onnx": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"),
    "face_detection_yunet_2023mar.onnx": (
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (
        ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def install(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in MODELS.items():
        path = folder / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            target = Path(tmp) / name
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=90) as src, target.open("wb") as dst:
                while block := src.read(1 << 18):
                    digest.update(block)
                    dst.write(block)
            if digest.hexdigest() != expected:
                raise ValueError("Unexpected model digest for " + name)
            os.replace(target, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    install(parser.parse_args().directory)
