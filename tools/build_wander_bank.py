#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile a Studio or legacy avatar pack into a 1.0x native-speed,
bookend-exact SparkLive LTX-VAE Wander-Gesture Latent Bank
(`.safetensors` + `manifest.json`).

At 25 fps a Studio cycle owns its opening home and returns over the
remaining samples. The next cycle supplies home once. The nine copies
of frame zero are encoder history, never extra playback frames. A legacy
partial chunk still pads with its last sample to fill the VAE window.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch
    from flash_head.ltx_video.ltx_vae import LtxVAE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio.builder import _encode_anchor, _write_safetensors
from studio.source_pack import face_crop, home_image, idle_families, read_manifest, source_videos

FLASHHEAD_ROOT = os.environ.get(
    "FLASHHEAD_ROOT", "/workspace/sparklive/eval/SoulX-FlashHead"
)


def crop_frame(arr: np.ndarray, box: tuple[float, float, float, float], size: int = 512) -> np.ndarray:
    h, w, _ = arr.shape
    x0, y0, x1, y1 = int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3])
    im = Image.fromarray(arr[y0:y1, x0:x1]).resize((size, size), Image.LANCZOS)
    return np.array(im, dtype=np.uint8)


def decode_mp4_exact_25fps(
    mp4_path: Path, box: tuple[float, float, float, float], size: int = 512
) -> tuple[np.ndarray, float]:
    """Decode MP4 resampled cleanly to EXACT 1.0x native duration at 25 fps."""
    import av

    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        src_fps = float(stream.average_rate or 24.0)
        raw_frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not raw_frames:
        return np.zeros((0, size, size, 3), dtype=np.uint8), 0.0

    dur = len(raw_frames) / src_fps
    n_out = max(24, int(round(dur * 25.0)))
    idxs = np.linspace(0, len(raw_frames) - 1, n_out).round().astype(int)
    out = np.stack([crop_frame(raw_frames[i], box, size) for i in idxs], axis=0)
    return out, dur


def encode_clip_latents(vae: LtxVAE, frames_u8: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """Encode [T, H, W, 3] uint8 (T = 8k+1) into normalized LTX latents [128, k+1, 16, 16] BF16."""
    import torch

    t = torch.from_numpy(frames_u8).to(device=device, dtype=torch.bfloat16)
    t = (t / 127.5 - 1.0).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    with torch.no_grad():
        lat = vae.encode(t)
    return lat.to(torch.bfloat16).cpu().contiguous()


def encode_bookended_chunks(vae: LtxVAE, frames_u8: np.ndarray, device: str = "cuda") -> tuple[torch.Tensor, int]:
    """Encode a full-length 1.0x clip into exact 24-frame causal LTX chunks `[128, 5*N, 16, 16]`.

    Prepends 9 copies of `frames_u8[0]` (shared home keyframe) and pads the end with
    `frames_u8[-1]` when needed to reach a multiple of 24 frames, then encodes
    each 33-frame window `[24*k : 24*k + 33]` so `ltx_vae_dec_fp16.plan` (`[-24:]`)
    reproduces every frame from `frame[0]` through `frame[-1]` with exact causal context.
    """
    import torch

    n_real = len(frames_u8)
    n_chunks = max(1, math.ceil(n_real / 24))
    pad_tail = n_chunks * 24 - n_real
    prefix = np.repeat(frames_u8[0:1], 9, axis=0)
    parts = [prefix, frames_u8]
    if pad_tail > 0:
        parts.append(np.repeat(frames_u8[-1:], pad_tail, axis=0))
    padded = np.concatenate(parts, axis=0)  # 9 + 24 * n_chunks frames

    chunk_lats = []
    for k in range(n_chunks):
        win = padded[k * 24 : k * 24 + 33]
        chunk_lats.append(encode_clip_latents(vae, win, device=device))  # [128, 5, 16, 16]
    # Concatenate along temporal dim -> [128, 5 * n_chunks, 16, 16]
    full = torch.cat(chunk_lats, dim=1).contiguous()
    return full, n_chunks


def studio_home(portrait: Path) -> np.ndarray:
    """Recover the same center crop for a Studio take and incremental bank updates."""
    import cv2 as cv

    source = cv.imread(str(portrait))
    if source is None:
        raise ValueError("Missing portrait")
    size = min(source.shape[:2])
    y, x = ((v - size) // 2 for v in source.shape[:2])
    crop = source[y:y + size, x:x + size]
    return cv.cvtColor(cv.resize(crop, (512, 512), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)


def native_clip(url: str, frames: np.ndarray, *, portrait: Path | None = None) -> tuple[str, list[int], bytes]:
    """Send at most 72 RGB frames. Keep the preceding chunk for the nine-frame causal context."""
    parts = []
    start = 0
    while start < len(frames):
        first = max(0, start - 24)
        batch = frames[first:first + 72]
        if not start and portrait is not None:
            batch = batch.copy()
            batch[0] = studio_home(portrait)
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/live/encode_clip", data=batch.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as reply:
                result = json.load(reply)
        except urllib.error.HTTPError as exc:
            reason = exc.read(500).decode(errors="replace")
            raise ValueError(f"Glitter clip encoding failed ({exc.code}). Check engine version and enc33 plan. {reason}") from exc
        shape = [128, math.ceil(len(batch) / 24) * 5, 16, 16]
        data = base64.b64decode(result.get("latent_b64", ""), validate=True)
        if (not result.get("ok") or result.get("latent_shape") != shape or
                result.get("latent_dtype") != "BF16" or len(data) != math.prod(shape) * 2):
            raise ValueError("Invalid clip latents from Glitter")
        # The overlap's five latents were already kept in the previous reply.
        skip = 5 if start else 0
        parts.append(np.frombuffer(data, dtype="<u2").reshape(shape)[:, skip:])
        start = first + len(batch)
    full = np.concatenate(parts, axis=1)
    return "BF16", list(full.shape), full.tobytes()


def build_visual_bank(
    entity: str, vae_dir: str, box: tuple[float, ...], home: Path | None, videos: list[tuple[dict, Path]],
    *, glitter_url: str = "",
) -> tuple[dict, list[dict]]:
    """Encode a resolved source pack identically for both CLI entry points."""
    if not glitter_url:
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise ValueError(
                "The checkpoint encoder requires PyTorch. For packaged models, pass "
                "--glitter-url with the local Glitter engine address (see docs/AVATAR_STUDIO.md)."
            ) from exc
        sys.path.insert(0, FLASHHEAD_ROOT)
        sys.modules["flash_attn"] = None
        from flash_head.ltx_video.ltx_vae import LtxVAE

        vae = LtxVAE(pretrained_model_type_or_path=vae_dir, dtype=torch.bfloat16, device="cuda")

    def as_bytes(latent):
        return "BF16", list(latent.shape), latent.view(torch.uint8).numpy().tobytes()

    def anchor(name, frame):
        rgb = frame.tobytes()
        if glitter_url:
            latent = _encode_anchor(glitter_url, rgb)
        else:
            latent = as_bytes(encode_clip_latents(vae, np.repeat(frame[None, ...], 33, axis=0)))
        tensors[f"anchor.{name}"] = latent
        tensors[f"color.{name}"] = ("U8", [512, 512, 3], rgb)

    tensors = {}
    clips_meta = []
    if home:
        home_arr = np.asarray(Image.open(home).convert("RGB"))
        home_frame_512 = crop_frame(home_arr, box, 512)
        anchor("neutral", home_frame_512)

    # Mood selects a performance. A frame inside that performance can be a
    # blink, a head turn or even a hand in front of the face. Never make
    # it the identity, pose and color target for every spoken word.
    homes = {}
    for clip, mp4 in videos:
        cid, mood = clip["id"], clip["mood"]
        frames, dur_s = decode_mp4_exact_25fps(mp4, box, 512)
        if not len(frames):
            raise ValueError(f"Clip {cid} has no video frames")

        # Only an explicit named bookend creates a separate portrait.
        # Resolve aliases after decoding: the first shared home may come later.
        target = clip.get("anchor_mood", "neutral")
        if clip["bookended"] and f"anchor.{target}" not in tensors:
            anchor(target, frames[0])
        if clip["bookended"]:
            # One shared sample per boundary, owned by the incoming clip.
            # Use identical pixels for the VAE history and the opening,
            # even after different MP4 encodes of the same portrait.
            raw = tensors[f"color.{target}"][2]
            frames[0] = np.frombuffer(raw, np.uint8).reshape(frames[0].shape)
        if not clip["one_shot"] and homes.setdefault(mood, target) != target:
            raise ValueError(f"Conflicting home anchors for {mood} idles")

        if glitter_url:
            latent = native_clip(glitter_url, frames)
        else:
            latent = as_bytes(encode_bookended_chunks(vae, frames)[0])
        n_chunks = latent[1][1] // 5
        tensors[f"clip.{cid}"] = latent

        clips_meta.append({
            **clip,
            "duration_secs": round(float(dur_s), 2),
            "num_frames_25fps": int(len(frames)),
            "num_latents": n_chunks * 5,
            "num_chunks": int(n_chunks),
        })
        print(
            f"[{entity}] Encoded clip.{cid:22s} mood={mood:16s} dur={dur_s:5.2f}s "
            f"frames={len(frames):3d} chunks={n_chunks:2d} base={str(clip['is_base_idle']):5s}",
            flush=True,
        )

    if "anchor.neutral" not in tensors:
        raise ValueError(f"Pack {entity} needs a home image or a bookended video")
    for mood, target in homes.items():
        if mood != target:
            if f"anchor.{mood}" in tensors:
                raise ValueError(f"Conflicting home anchors for {mood}")
            for kind in ("anchor", "color"):
                tensors[f"{kind}.{mood}"] = tensors[f"{kind}.{target}"]
    return tensors, clips_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True, help="Extracted pack dir containing manifest.json")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--glitter-url", default="", help="Native Glitter engine URL")
    group.add_argument("--vae-dir", help="Path to SoulX-FlashHead VAE_LTX directory")
    ap.add_argument("--out-dir", required=True, help="Output dir for wander_bank.safetensors + manifest.json")
    ap.add_argument("--entity", required=True)
    ap.add_argument("--crop", default="", help="Normalized x0,y0,x1,y1 crop box")
    ap.add_argument("--home-png", default="", help="Optional canonical home still for neutral anchor")
    args = ap.parse_args()

    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(pack_dir)
    box = face_crop(manifest, args.crop)
    tensors, clips_meta = build_visual_bank(
        args.entity, args.vae_dir, box, home_image(pack_dir, manifest, args.home_png),
        source_videos(pack_dir, manifest), glitter_url=args.glitter_url,
    )
    bank_path = out_dir / f"{args.entity}_wander_bank.safetensors"
    _write_safetensors(bank_path, tensors)

    out_manifest = {
        "schema_version": 2,
        "chunked_bookends": True,
        "entity": args.entity,
        "fps": 25,
        "resolution": 512,
        "crop": list(box),
        "vae": "LTX-Video-Causal",
        "idle_mood_families": idle_families(manifest, clips_meta),
        "anchors": sorted([k.split(".", 1)[1] for k in tensors if k.startswith("anchor.")]),
        "clips": clips_meta,
    }
    (out_dir / f"{args.entity}_wander_manifest.json").write_text(json.dumps(out_manifest, indent=2))
    print(
        f"[{args.entity}] Saved {bank_path} ({bank_path.stat().st_size / 1e6:.1f} MB, "
        f"{len(clips_meta)} clips, {len(out_manifest['anchors'])} mood anchors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
