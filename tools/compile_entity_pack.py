#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified SparkLive Entity Pack Compiler (minimal OR full Avatar Packs).

Compiles ANY Enntity Avatar Pack (either a minimal 1-image + 1-voice pack OR a
full 25-clip bookended Kling pack, extracted dir or `.tar`) into a ready-to-serve
entity bundle inside `banks/`:
  - `<entity>_wander_bank.safetensors`  (neutral + mood LTX anchors, Lab color refs,
                                         and 1.0x bookended Kling clips if present)
  - `<entity>_wander_manifest.json`     (schema_version 2 + pack_tier + metadata)
  - `<entity>_voice_ref.json`           (Fish DAC 10-codebook prompt tokens from
                                         pack `voice/reference.wav` + `refText`)
"""
import argparse
import json
import math
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

FLASHHEAD_ROOT = os.environ.get(
    "FLASHHEAD_ROOT", "/workspace/sparklive/eval/SoulX-FlashHead"
)
SPARKDRAMA_CODEC_ROOT = os.environ.get(
    "SPARKDRAMA_CODEC_ROOT", "/workspace/sparklive/sparkdrama_codec"
)
sys.path.insert(0, FLASHHEAD_ROOT)
sys.modules["flash_attn"] = None

from flash_head.ltx_video.ltx_vae import LtxVAE


def crop_frame(arr: np.ndarray, box: tuple[float, float, float, float], size: int = 512) -> np.ndarray:
    h, w, _ = arr.shape
    x0, y0, x1, y1 = int(w * box[0]), int(h * box[1]), int(w * box[2]), int(h * box[3])
    im = Image.fromarray(arr[y0:y1, x0:x1]).resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def decode_mp4_exact_25fps(
    mp4_path: Path, box: tuple[float, float, float, float], size: int = 512
) -> tuple[np.ndarray, float]:
    import av

    container = av.open(str(mp4_path))
    stream = container.streams.video[0]
    src_fps = float(stream.average_rate or 24.0)
    raw_frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    container.close()
    if not raw_frames:
        return np.zeros((0, size, size, 3), dtype=np.uint8), 0.0
    dur = len(raw_frames) / src_fps
    n_out = max(24, int(round(dur * 25.0)))
    idxs = np.linspace(0, len(raw_frames) - 1, n_out).round().astype(int)
    return np.stack([crop_frame(raw_frames[i], box, size) for i in idxs], axis=0), dur


@torch.no_grad()
def encode_clip_latents(vae: LtxVAE, frames_u8: np.ndarray, device: str = "cuda") -> torch.Tensor:
    t = torch.from_numpy(frames_u8).to(device=device, dtype=torch.bfloat16)
    t = (t / 127.5 - 1.0).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    return vae.encode(t).to(torch.bfloat16).cpu().contiguous()


@torch.no_grad()
def encode_bookended_chunks(vae: LtxVAE, frames_u8: np.ndarray, device: str = "cuda") -> tuple[torch.Tensor, int]:
    n_real = len(frames_u8)
    n_chunks = max(1, math.ceil(n_real / 24))
    pad_tail = n_chunks * 24 - n_real
    parts = [np.repeat(frames_u8[0:1], 9, axis=0), frames_u8]
    if pad_tail > 0:
        parts.append(np.repeat(frames_u8[-1:], pad_tail, axis=0))
    padded = np.concatenate(parts, axis=0)
    chunk_lats = [encode_clip_latents(vae, padded[k * 24 : k * 24 + 33], device=device) for k in range(n_chunks)]
    return torch.cat(chunk_lats, dim=1).contiguous(), n_chunks


@torch.no_grad()
def _encode_single_wav(dac, wav_path: Path, transcript: str) -> dict:
    import soundfile as sf

    pcm, sr = sf.read(str(wav_path), dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    if sr != 44100:
        import librosa

        pcm = librosa.resample(pcm, orig_sr=sr, target_sr=44100)
    t = torch.from_numpy(pcm).unsqueeze(0).cuda()
    codes, lengths = dac.encode(t)
    n_frames = int(lengths[0].item())
    return {
        "wav_path": str(wav_path),
        "transcript": transcript,
        "sample_rate": 44100,
        "num_frames": n_frames,
        "codes": codes[0, :, :n_frames].cpu().to(torch.int32).tolist(),
    }


@torch.no_grad()
def encode_voice_ref(
    drama_dir: str,
    wav_path: Path,
    transcript: str,
    entity: str,
    out_path: Path,
    registers_manifest: Path | None = None,
):
    sys.path.insert(0, SPARKDRAMA_CODEC_ROOT)
    from sparkdrama.reference.codec_factory import load_codec

    dac = load_codec(drama_dir, device="cuda").eval().float().cuda()
    base_entry = _encode_single_wav(dac, wav_path, transcript)
    spec = {
        "entity": entity,
        **base_entry,
    }
    if registers_manifest and registers_manifest.is_file():
        reg_meta = json.loads(registers_manifest.read_text(encoding="utf-8"))
        regs_out = {}
        for rname, rinfo in (reg_meta.get("registers") or {}).items():
            rwav = Path(str(rinfo.get("wav") or ""))
            if not rwav.is_absolute():
                rwav = registers_manifest.parent / rwav
            rtxt = str(rinfo.get("text") or transcript)
            if rwav.is_file():
                regs_out[str(rname).lower()] = _encode_single_wav(dac, rwav, rtxt)
        if regs_out:
            spec["registers"] = regs_out
            delivery = (reg_meta.get("calibration") or {}).get("delivery")
            if delivery:
                spec["delivery"] = delivery
    out_path.write_text(json.dumps(spec))
    os.chmod(out_path, 0o644)
    n_frames = int(spec["num_frames"])
    n_regs = len(spec.get("registers") or {})
    print(
        f"[{entity}] Encoded voice ref {out_path.name}: {n_frames} frames ({n_frames / 21.533:.2f}s, {n_regs} extra registers)",
        flush=True,
    )


def resolve_pack_dir(pack_arg: Path, tmp_dir: Path) -> Path:
    if pack_arg.is_dir():
        return pack_arg
    if pack_arg.is_file() and pack_arg.suffix == ".tar":
        with tarfile.open(pack_arg, "r:*") as tf:
            tf.extractall(tmp_dir)
        manifests = list(tmp_dir.glob("*/manifest.json")) + list(tmp_dir.glob("manifest.json"))
        if not manifests:
            raise RuntimeError(f"No manifest.json found inside {pack_arg}")
        return manifests[0].parent
    raise RuntimeError(f"Pack must be an extracted dir or .tar archive: {pack_arg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="Extracted avatar pack dir or .tar archive")
    ap.add_argument("--vae-dir", default="/workspace/sparklive/eval/checkpoints/SoulX-FlashHead-1_3B/VAE_LTX")
    ap.add_argument("--drama-dir", default="/workspace/drama3")
    ap.add_argument("--out-dir", required=True, help="Output banks dir")
    ap.add_argument("--entity", default="", help="Override entity slug (defaults to manifest.entityId/displayName)")
    ap.add_argument("--crop", default="", help="Override normalized x0,y0,x1,y1 crop box")
    ap.add_argument("--home-png", default="", help="Optional override home still")
    ap.add_argument("--voice-wav", default="", help="Optional override voice WAV for legacy v1 packs")
    ap.add_argument("--voice-text", default="", help="Optional override voice transcript for legacy v1 packs")
    ap.add_argument("--skip-videos", action="store_true", help="Only encode home anchor + voice ref")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sal_pack_") as td:
        pack_dir = resolve_pack_dir(Path(args.pack), Path(td))
        manifest = json.loads((pack_dir / "manifest.json").read_text())
        entity = (args.entity or manifest.get("entityId") or manifest.get("displayName") or pack_dir.name).lower()
        display_name = manifest.get("displayName") or entity.capitalize()

        crop_list = manifest.get("framing", {}).get("faceCrop")
        if args.crop:
            box = tuple(float(x) for x in args.crop.split(","))
        elif crop_list and len(crop_list) == 4:
            box = tuple(float(x) for x in crop_list)
        else:
            box = (0.15, 0.05, 0.85, 0.75)

        vae = LtxVAE(pretrained_model_type_or_path=args.vae_dir, dtype=torch.bfloat16, device="cuda")
        tensors = {}
        clips_meta = []

        # 1. Canonical home portrait anchor (minimal AND full packs!)
        home_rel = manifest.get("home") or manifest.get("assets", {}).get("base")
        home_path = Path(args.home_png) if args.home_png else (pack_dir / home_rel if home_rel else None)
        if home_path and home_path.is_file():
            home_arr = np.asarray(Image.open(home_path).convert("RGB"))
            home_512 = crop_frame(home_arr, box, 512)
            home_seq = np.repeat(home_512[None, ...], 33, axis=0)
            lat_home = encode_clip_latents(vae, home_seq)
            tensors["anchor.neutral"] = lat_home
            tensors["color.neutral"] = torch.from_numpy(home_512).to(torch.uint8)
            print(f"[{entity}] Encoded home anchor.neutral from {home_path.name} crop={box}", flush=True)

        # 2. Optional bookended Kling video clips (full packs!)
        mood_anchor_done = set()
        if not args.skip_videos:
            seen_ids = set()
            raw_entries = []
            for section in ("idle", "emotions"):
                for item in manifest.get(section) or []:
                    cid = item.get("id")
                    if cid and cid not in seen_ids:
                        seen_ids.add(cid)
                        raw_entries.append(item)

            for emo in raw_entries:
                cid = emo.get("id")
                mood = str(emo.get("mood", "neutral")).lower()
                rel_video = emo.get("video")
                if not rel_video:
                    continue
                mp4 = pack_dir / rel_video
                if not mp4.exists():
                    continue
                frames, dur_s = decode_mp4_exact_25fps(mp4, box, 512)
                if len(frames) < 9:
                    continue
                if "anchor.neutral" not in tensors and emo.get("bookended", False):
                    f0 = frames[0]
                    tensors["anchor.neutral"] = encode_clip_latents(vae, np.repeat(f0[None, ...], 33, axis=0))
                    tensors["color.neutral"] = torch.from_numpy(f0).to(torch.uint8)
                lat, n_chunks = encode_bookended_chunks(vae, frames)
                tensors[f"clip.{cid}"] = lat
                if mood not in mood_anchor_done:
                    mid = frames[len(frames) // 2]
                    tensors[f"anchor.{mood}"] = encode_clip_latents(vae, np.repeat(mid[None, ...], 33, axis=0))
                    tensors[f"color.{mood}"] = torch.from_numpy(mid).to(torch.uint8)
                    mood_anchor_done.add(mood)
                clips_meta.append({
                    "id": cid,
                    "mood": mood,
                    "one_shot": bool(emo.get("oneShot", False)),
                    "is_base_idle": bool(emo.get("isBaseIdle", False)),
                    "bookended": bool(emo.get("bookended", False)),
                    "playback_style": emo.get("playbackStyle") or "",
                    "duration_secs": round(float(dur_s), 2),
                    "num_frames_25fps": int(len(frames)),
                    "num_latents": int(lat.shape[1]),
                    "num_chunks": int(n_chunks),
                })

        # Ensure `anchor.warm` exists even for minimal 1-image packs!
        if "anchor.neutral" in tensors and "anchor.warm" not in tensors:
            tensors["anchor.warm"] = tensors["anchor.neutral"].clone()
            tensors["color.warm"] = tensors["color.neutral"].clone()
        if "anchor.neutral" not in tensors:
            raise RuntimeError(f"Pack {entity} produced no anchor.neutral (provide manifest.home or bookended clips)")

        pack_tier = "full" if clips_meta else "minimal"
        bank_path = out_dir / f"{entity}_wander_bank.safetensors"
        save_file(tensors, str(bank_path))
        os.chmod(bank_path, 0o644)

        # 3. Voice reference encoding (from pack manifest.voice OR CLI override)
        del vae
        torch.cuda.empty_cache()
        voice_meta = manifest.get("voice") or {}
        voice_wav = Path(args.voice_wav) if args.voice_wav else (
            pack_dir / voice_meta["refAudio"] if voice_meta.get("refAudio") else None
        )
        voice_text = args.voice_text or voice_meta.get("refText") or ""
        voice_ref_file = ""
        if voice_wav and voice_wav.is_file() and voice_text:
            vr_path = out_dir / f"{entity}_voice_ref.json"
            regs_manifest = pack_dir / "voice" / "registers" / "registers.json"
            if vr_path.is_file() and not regs_manifest.is_file() and not Path(SPARKDRAMA_CODEC_ROOT).is_dir():
                voice_ref_file = vr_path.name
                print(f"[{entity}] Reusing existing voice ref {vr_path.name}", flush=True)
            else:
                encode_voice_ref(
                    args.drama_dir,
                    voice_wav,
                    voice_text,
                    entity,
                    vr_path,
                    registers_manifest=regs_manifest if regs_manifest.is_file() else None,
                )
                voice_ref_file = vr_path.name

        out_manifest = {
            "schema_version": 2,
            "pack_tier": pack_tier,
            "chunked_bookends": True,
            "entity": entity,
            "display_name": display_name,
            "fps": 25,
            "resolution": 512,
            "crop": list(box),
            "vae": "LTX-Video-Causal",
            "voice_ref_file": voice_ref_file,
            "idle_mood_families": manifest.get("idleMoodFamilies") or {"neutral": ["warm"]},
            "anchors": sorted([k.split(".", 1)[1] for k in tensors if k.startswith("anchor.")]),
            "clips": clips_meta,
        }
        mf_path = out_dir / f"{entity}_wander_manifest.json"
        mf_path.write_text(json.dumps(out_manifest, indent=2) + "\n")
        os.chmod(mf_path, 0o644)
        print(
            f"[{entity}] Compiled {pack_tier} entity pack -> {bank_path.name} "
            f"({bank_path.stat().st_size / 1e6:.2f} MB, {len(clips_meta)} clips, "
            f"{len(out_manifest['anchors'])} anchors, voice_ref={voice_ref_file or 'none'})",
            flush=True,
        )


if __name__ == "__main__":
    main()
