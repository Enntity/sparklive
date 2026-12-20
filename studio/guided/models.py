# SPDX-License-Identifier: Apache-2.0
"""Optional local Studio models. Verify immutable bytes before parsing any metadata."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from .movement import Portrait, motion

BASE = "Lightricks/LTX-2.3/resolve/main/ltx-2.3-22b-distilled.safetensors"
FILES = {
    "depth.onnx": (
        "onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
        None,
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
    "union.safetensors": (
        "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control/resolve/main/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        None,
        "a1b888a87f661d27f08b394ae559e8e1050be33900bcc36a5cdf659e48f88d18",
    ),
    # Only the header and the contiguous VAE encoder span are needed.
    "vae.hdr": (BASE, (0, 8388607), "4048e832b8a4a36afe3c729fc8381ca246154bf7dd75afcbdc2974fef4d0b4fb"),
    "enc.bytes": (
        BASE + "?download=true",
        (45253300668, 45891174973),
        "70ba8bde1163151b11c08e5f42c65035f4443c18f1c306fbf87ac60787682293",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(models: Path, download=False):
    for name, (url, span, expected) in FILES.items():
        path = models / name
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Checksum mismatch for {path}")
            continue
        if not download:
            raise ValueError(f"Missing {path}. Run setup first.")
        models.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request("https://huggingface.co/" + url)
        if span:
            request.add_header("Range", "bytes={}-{}".format(*span))
        print("Fetching", name, flush=True)
        with tempfile.TemporaryDirectory(dir=models) as tmp:
            part = Path(tmp) / name
            with urllib.request.urlopen(request, timeout=180) as reply, part.open("wb") as f:
                if span and (
                    reply.status != 206
                    or not reply.headers.get("Content-Range", "").startswith("bytes {}-{}/".format(*span))
                ):
                    raise ValueError("Server did not honor the byte range")
                shutil.copyfileobj(reply, f)
            if digest(part) != expected:
                raise ValueError(f"Unexpected model revision for {name}")
            part.rename(path)


def header(f):
    return json.loads(f.read(int.from_bytes(f.read(8), "little")))


def project_weights(models, work):
    # Order matches glitter-guided-motion. Validate both factors and rank.
    layers = (
        "attn1.to_q",
        "attn1.to_k",
        "attn1.to_v",
        "attn1.to_out.0",
        "attn2.to_q",
        "attn2.to_k",
        "attn2.to_v",
        "attn2.to_out.0",
        "ff.net.0.proj",
        "ff.net.2",
    )
    with (models / "union.safetensors").open("rb") as src, (work / "union.bin").open("wb") as out:
        table = header(src)
        base = src.tell()
        for i in range(48):
            for layer in layers:
                k = 16384 if layer == "ff.net.2" else 4096
                n = 16384 if layer == "ff.net.0.proj" else 4096
                for suffix, shape in (("A", [64, k]), ("B", [n, 64])):
                    t = table[f"diffusion_model.transformer_blocks.{i}.{layer}.lora_{suffix}.weight"]
                    start, end = t["data_offsets"]
                    if t["shape"] != shape or t["dtype"] != "BF16" or end - start != 2 * shape[0] * shape[1]:
                        raise ValueError(f"Unexpected Union projection {layer}")
                    src.seek(base + start)
                    out.write(src.read(end - start))


def video_encoder(models):
    import torch
    from ltx_core.model.video_vae import VideoEncoderConfigurator

    with (models / "vae.hdr").open("rb") as f:
        table = header(f)
        offset = FILES["enc.bytes"][1][0] - f.tell()
    with torch.device("meta"):
        model = VideoEncoderConfigurator.from_metadata(
            {"config": json.loads(table["__metadata__"]["config"])}
        )
    data = bytearray((models / "enc.bytes").read_bytes())
    state = {}
    for key, v in table.items():
        if key.startswith(("vae.encoder.", "vae.per_channel_statistics.")):
            dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[v["dtype"]]
            start, end = v["data_offsets"]
            state[key.removeprefix("vae.").removeprefix("encoder.")] = torch.frombuffer(
                data, dtype=dtype, offset=start - offset, count=(end - start) // dtype.itemsize
            ).reshape(v["shape"])
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device="cuda", dtype=torch.bfloat16).eval()


def encode(models, work, home, clips):
    import cv2 as cv
    import onnxruntime as ort
    import torch

    cv.setNumThreads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(models / "depth.onnx"), options, providers=["CPUExecutionProvider"])
    x = (cv.resize(home, (392, 392)).astype("f") / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    d = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype("f")})[0].squeeze()
    if np.ptp(d) <= 0:
        raise ValueError("No foreground depth")
    portrait = Portrait((d - d.min()) / np.ptp(d))
    torch.cuda.set_per_process_memory_fraction(0.14)
    model = video_encoder(models)
    with torch.inference_mode():
        for name in [*clips, *(["nod-clear"] if "nod" in clips else [])]:
            track = motion("nod", emphatic=True) if name == "nod-clear" else motion(name)
            frames = np.stack([portrait.render(row) for row in track])
            x = torch.tensor(frames, device="cuda", dtype=torch.bfloat16) / 127.5 - 1
            out = model(x[None, None].expand(1, 3, -1, -1, -1).contiguous())
            if out.shape != (1, 128, 1 + (len(frames) - 1) // 8, 8, 8) or not out.isfinite().all():
                raise ValueError(f"Bad guide for {name}")
            out.permute(0, 2, 3, 4, 1).contiguous().cpu().view(torch.int16).numpy().tofile(
                work / (name + ".latent")
            )
            print("Prepared", name, flush=True)
