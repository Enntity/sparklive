#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified SparkLive Entity Pack Compiler (minimal OR full Avatar Packs).

Compiles ANY Enntity Avatar Pack (either a minimal 1-image + 1-voice pack OR a
multi-clip Studio or legacy pack, extracted dir or `.tar`) into a ready-to-serve
entity bundle inside `banks/`:
  - `<entity>_wander_bank.safetensors`  (neutral + mood LTX anchors, Lab color refs,
                                         and 1.0x bookended clips if present)
  - `<entity>_wander_manifest.json`     (schema_version 2 + pack_tier + metadata)
  - `<entity>_voice_ref.json`           (Fish DAC 10-codebook prompt tokens from
                                         pack `voice/reference.wav` + `refText`)
"""
import argparse
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from studio.builder import _write_safetensors, encode_voice
from studio.source_pack import (
    face_crop, home_image, pack_file, read_manifest, resolve_pack_dir, source_clips, source_videos, voice_registers,
)

SPARKDRAMA_CODEC_ROOT = os.environ.get(
    "SPARKDRAMA_CODEC_ROOT", "/workspace/sparklive/sparkdrama_codec"
)


def _encode_single_wav(dac, wav_path: Path, transcript: str) -> dict:
    import soundfile as sf
    import torch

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


def encode_voice_ref(
    drama_dir: str,
    wav_path: Path,
    transcript: str,
    entity: str,
    out_path: Path,
    reg_meta: dict,
    glitter_url: str = "",
):
    if glitter_url:
        def encode(wav, text):
            codes = encode_voice(glitter_url.rstrip("/"), wav.read_bytes())
            return dict(transcript=text, sample_rate=44100, num_frames=len(codes[0]), codes=codes)
    else:
        import torch
        sys.path.insert(0, SPARKDRAMA_CODEC_ROOT)
        from sparkdrama.reference.codec_factory import load_codec
        dac = load_codec(drama_dir, device="cuda").eval().float().cuda()

        @torch.no_grad()
        def encode(wav, text):
            return _encode_single_wav(dac, wav, text)

    base_entry = encode(wav_path, transcript)
    spec = {
        "entity": entity,
        **base_entry,
    }
    if reg_meta:
        regs_out = {}
        for rname, rinfo in (reg_meta.get("registers") or {}).items():
            if not rinfo.get("wav"):
                continue
            rwav = rinfo["wav"]
            rtxt = str(rinfo.get("text") or transcript)
            regs_out[str(rname).lower()] = encode(rwav, rtxt)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="Extracted avatar pack dir or .tar archive")
    ap.add_argument("--glitter-url", default="", help="Use an installed Glitter engine for video and voice encoding")
    ap.add_argument("--vae-dir", default="/workspace/sparklive/eval/checkpoints/SoulX-FlashHead-1_3B/VAE_LTX")
    ap.add_argument("--drama-dir", default="/workspace/drama3")
    ap.add_argument("--out-dir", help="Output banks dir (required unless using --check)")
    ap.add_argument("--check", action="store_true", help="Check manifest and source file paths without GPU dependencies")
    ap.add_argument("--check-motion", action="store_true", help="Review the decoded clips on CPU and exit without compiling")
    ap.add_argument("--entity", default="", help="Override entity slug (defaults to manifest.entityId/displayName)")
    ap.add_argument("--crop", default="", help="Override normalized x0,y0,x1,y1 crop box")
    ap.add_argument("--home-png", default="", help="Optional override home still")
    ap.add_argument("--voice-wav", default="", help="Optional override voice WAV for legacy v1 packs")
    ap.add_argument("--voice-text", default="", help="Optional override voice transcript for legacy v1 packs")
    ap.add_argument("--skip-videos", action="store_true", help="Only encode home anchor + voice ref")
    args = ap.parse_args()

    if args.check_motion and args.skip_videos:
        ap.error("--check-motion requires videos")
    if not (args.check or args.check_motion) and not args.out_dir:
        ap.error("--out-dir is required unless using --check")
    try:
        with tempfile.TemporaryDirectory(prefix="sal_pack_") as td:
            compile_pack(args, resolve_pack_dir(Path(args.pack), Path(td)))
    except (ValueError, OSError, tarfile.TarError) as exc:
        ap.error(str(exc))


def compile_pack(args, pack_dir: Path):
    manifest = read_manifest(pack_dir)
    entity = args.entity or manifest.get("entityId") or manifest.get("displayName") or pack_dir.name
    if not isinstance(entity, str) or "/" in entity or "\\" in entity or entity in ("", ".", ".."):
        raise ValueError("Expected a single entity name")
    entity = entity.lower()
    display_name = manifest.get("displayName") or entity.capitalize()
    box = face_crop(manifest, args.crop)
    home = home_image(pack_dir, manifest, args.home_png)
    videos = [] if args.skip_videos else source_videos(pack_dir, manifest)
    if home and not home.is_file():
        raise ValueError(f"Missing home image: {home}")
    if not home and not any(clip["bookended"] for clip, _ in videos):
        raise ValueError("Provide a home image or a bookended video")

    voice = manifest.get("voice") or {}
    voice_wav = Path(args.voice_wav) if args.voice_wav else (
        pack_file(pack_dir, voice["refAudio"]) if voice.get("refAudio") else None
    )
    voice_text = args.voice_text or voice.get("refText") or ""
    if voice_wav and not voice_wav.is_file():
        raise ValueError(f"Missing voice WAV: {voice_wav}")
    if not isinstance(voice_text, str) or bool(voice_wav) != bool(voice_text.strip()):
        raise ValueError("A voice reference needs both voice.refAudio and voice.refText")
    registers = voice_registers(pack_dir) if voice_wav else {}
    if args.check_motion:
        from studio.motion_review import clip_quality, motion_miss, review_landing
        from studio.motions import canon_motion_id

        if not videos:
            raise ValueError("No motion clips to review")
        failed = []
        windows = {entry["id"]: review_landing(entry) for entry in source_clips(manifest)}
        for clip, path in videos:
            cid = canon_motion_id(clip["id"])
            quality = clip_quality(path, landing=windows[clip["id"]])
            if quality is None:
                missed = "could not decode video (check PyAV and NumPy)"
            else:
                missed = motion_miss(
                    quality, one_shot=clip["one_shot"], rest=clip["is_base_idle"], clip_id=cid
                )
            print(json.dumps({"id": cid, "ok": not missed, "missed": missed, "quality": quality}))
            if missed:
                failed.append(cid)
        if failed:
            raise ValueError(f"Motion review failed for {', '.join(failed)}")
        return
    if args.check:
        print(f"[{entity}] Source files OK: {len(videos)} clips, voice={'yes' if voice_wav else 'no'}")
        for clip, path in videos:
            print(f"  {clip['id']} ({clip['mood']}) {path.name}")
        return

    from tools.build_wander_bank import build_visual_bank

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors, clips_meta = build_visual_bank(entity, args.vae_dir, box, home, videos, glitter_url=args.glitter_url)

    # Ensure `anchor.warm` exists even for minimal 1-image packs!
    if "anchor.warm" not in tensors:
        tensors["anchor.warm"] = tensors["anchor.neutral"]
        tensors["color.warm"] = tensors["color.neutral"]
    pack_tier = "full" if clips_meta else "minimal"
    bank_path = out_dir / f"{entity}_wander_bank.safetensors"
    _write_safetensors(bank_path, tensors)

    if not args.glitter_url:
        import torch
        torch.cuda.empty_cache()
    voice_ref_file = ""
    if voice_wav:
        vr_path = out_dir / f"{entity}_voice_ref.json"
        if not args.glitter_url and vr_path.is_file() and not registers and not Path(SPARKDRAMA_CODEC_ROOT).is_dir():
            print(f"[{entity}] Reusing existing voice ref {vr_path.name}", flush=True)
        else:
            encode_voice_ref(args.drama_dir, voice_wav, voice_text, entity, vr_path, registers, args.glitter_url)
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
        "idle_mood_families": manifest.get("idle_mood_families") or manifest.get("idleMoodFamilies") or {"neutral": ["warm"]},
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
