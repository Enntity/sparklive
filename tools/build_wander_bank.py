#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile a Studio or legacy avatar pack into a 1.0x native-speed,
bookend-exact SparkLive LTX-VAE Wander-Gesture Latent Bank
(`.safetensors` + `manifest.json`).

Every bookended clip is resampled to exact 1.0x native speed at 25 fps,
front-padded with 9 copies of its shared home keyframe (`frame[0]`) and
tail-padded with copies of its home keyframe (`frame[-1]`) to an exact
multiple of 24 frames, then encoded chunk-by-chunk as genuine 33-frame
causal LTX-VAE volumes `[128, 5, 16, 16]`.

At runtime, Glitter's FlashHead Sparkle decodes chunks `0..num_chunks` sequentially through
`ltx_vae_dec_fp16.plan` (`[-24:]`), playing every single frame from home
`frame[0]` all the way through return-to-home `frame[-1]` at exact 1.0x
speed with zero causal-latent hitches and zero mid-gesture cuts.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio.source_pack import face_crop, home_image, read_manifest, source_videos

FLASHHEAD_ROOT = os.environ.get(
    "FLASHHEAD_ROOT", "/workspace/sparklive/eval/SoulX-FlashHead"
)
sys.path.insert(0, FLASHHEAD_ROOT)
sys.modules["flash_attn"] = None

from flash_head.ltx_video.ltx_vae import LtxVAE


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


@torch.no_grad()
def encode_clip_latents(vae: LtxVAE, frames_u8: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """Encode [T, H, W, 3] uint8 (T = 8k+1) into normalized LTX latents [128, k+1, 16, 16] BF16."""
    t = torch.from_numpy(frames_u8).to(device=device, dtype=torch.bfloat16)
    t = (t / 127.5 - 1.0).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    lat = vae.encode(t)
    return lat.to(torch.bfloat16).cpu().contiguous()


@torch.no_grad()
def encode_bookended_chunks(vae: LtxVAE, frames_u8: np.ndarray, device: str = "cuda") -> tuple[torch.Tensor, int]:
    """Encode a full-length 1.0x clip into exact 24-frame causal LTX chunks `[128, 5*N, 16, 16]`.

    Prepends 9 copies of `frames_u8[0]` (shared home keyframe) and pads the end with
    `frames_u8[-1]` (shared home keyframe) to a multiple of 24 frames, then encodes
    each 33-frame window `[24*k : 24*k + 33]` so `ltx_vae_dec_fp16.plan` (`[-24:]`)
    reproduces every frame from `frame[0]` through `frame[-1]` with exact causal context.
    """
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


def build_visual_bank(
    entity: str, vae_dir: str, box: tuple[float, ...], home: Path | None, videos: list[tuple[dict, Path]]
) -> tuple[dict, list[dict]]:
    """Encode a resolved source pack identically for both CLI entry points."""
    vae = LtxVAE(pretrained_model_type_or_path=vae_dir, dtype=torch.bfloat16, device="cuda")
    tensors = {}
    clips_meta = []
    if home:
        home_arr = np.asarray(Image.open(home).convert("RGB"))
        home_frame_512 = crop_frame(home_arr, box, 512)
        home_seq = np.repeat(home_frame_512[None, ...], 33, axis=0)
        tensors["anchor.neutral"] = encode_clip_latents(vae, home_seq)
        tensors["color.neutral"] = torch.from_numpy(home_frame_512).to(torch.uint8)
        print(f"[{entity}] Encoded anchor.neutral {tuple(tensors['anchor.neutral'].shape)}", flush=True)

    # A neutral clip must preserve the portrait or the first bookend as the home anchor.
    mood_anchor_done = {"neutral"}
    for clip, mp4 in videos:
        cid, mood = clip["id"], clip["mood"]
        frames, dur_s = decode_mp4_exact_25fps(mp4, box, 512)
        if not len(frames):
            raise ValueError(f"Clip {cid} has no video frames")

        # Ensure anchor.neutral matches the exact shared bookend frame[0] of the pack!
        if "anchor.neutral" not in tensors and clip["bookended"]:
            f0 = frames[0]
            f0_seq = np.repeat(f0[None, ...], 33, axis=0)
            tensors["anchor.neutral"] = encode_clip_latents(vae, f0_seq)
            tensors["color.neutral"] = torch.from_numpy(f0).to(torch.uint8)
            print(f"[{entity}] Encoded bookend anchor.neutral from {cid}[0]", flush=True)

        lat, n_chunks = encode_bookended_chunks(vae, frames)
        tensors[f"clip.{cid}"] = lat

        # Peak-expression mid-frame repeated 33x as crisp mood reference anchor (first clip per mood)
        if mood not in mood_anchor_done:
            mid = frames[len(frames) // 2]
            mid_seq = np.repeat(mid[None, ...], 33, axis=0)
            tensors[f"anchor.{mood}"] = encode_clip_latents(vae, mid_seq)
            tensors[f"color.{mood}"] = torch.from_numpy(mid).to(torch.uint8)
            mood_anchor_done.add(mood)

        clips_meta.append({
            **clip,
            "duration_secs": round(float(dur_s), 2),
            "num_frames_25fps": int(len(frames)),
            "num_latents": int(lat.shape[1]),
            "num_chunks": int(n_chunks),
        })
        print(
            f"[{entity}] Encoded clip.{cid:22s} mood={mood:16s} dur={dur_s:5.2f}s "
            f"frames={len(frames):3d} chunks={n_chunks:2d} base={str(clip['is_base_idle']):5s}",
            flush=True,
        )

    if "anchor.neutral" not in tensors:
        raise ValueError(f"Pack {entity} needs a home image or a bookended video")
    return tensors, clips_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", required=True, help="Extracted pack dir containing manifest.json")
    ap.add_argument("--vae-dir", required=True, help="Path to SoulX-FlashHead VAE_LTX directory")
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
        source_videos(pack_dir, manifest),
    )
    bank_path = out_dir / f"{args.entity}_wander_bank.safetensors"
    save_file(tensors, str(bank_path))

    out_manifest = {
        "schema_version": 2,
        "chunked_bookends": True,
        "entity": args.entity,
        "fps": 25,
        "resolution": 512,
        "crop": list(box),
        "vae": "LTX-Video-Causal",
        "idle_mood_families": manifest.get("idle_mood_families") or manifest.get("idleMoodFamilies") or {},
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
