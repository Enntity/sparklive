#!/usr/bin/env python3
"""Fail-fast visual gate for per-avatar LoRA (Base vs scale 0.6 vs scale 1.0)
and Wander Bank -> 2-frame latent handoff -> Spoken FlashHead."""

import collections
import json
import os
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import librosa
import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

os.environ["FLASHHEAD_FP8"] = "1"
os.environ["FLASHHEAD_COMPILE"] = "0"
os.environ["FLASHHEAD_COMPILE_VAE"] = "0"

FLASHHEAD_ROOT = "/workspace/sparklive/eval/SoulX-FlashHead"
sys.path.insert(0, FLASHHEAD_ROOT)
os.chdir(FLASHHEAD_ROOT)

from flash_head.inference import get_pipeline, get_base_data, get_audio_embedding

ENTITY = os.environ.get("SPARKLIVE_ENTITY", "avatar")
ASSETS_ROOT = os.environ.get("SPARKLIVE_ASSETS_DIR", "/workspace/sparklive")
CKPT_DIR = os.environ.get("FLASHHEAD_CKPT_DIR", f"{ASSETS_ROOT}/eval/checkpoints/SoulX-FlashHead-1_3B")
WAV2VEC_DIR = os.environ.get("WAV2VEC_DIR", f"{ASSETS_ROOT}/pretrained_dir/wav2vec2-base-960h")
ANCHORS_DIR = os.environ.get("ANCHORS_DIR", f"{ASSETS_ROOT}/anchors/{ENTITY}")
WAV_PATH = os.environ.get("WAV_PATH", f"{ASSETS_ROOT}/preset_wavs/{ENTITY}_1.wav")
LORA_PATH = os.environ.get("LORA_PATH", f"{ASSETS_ROOT}/loras/{ENTITY}_lora_r16.safetensors")
BANK_PATH = os.environ.get("BANK_PATH", f"{ASSETS_ROOT}/banks/{ENTITY}_wander_bank.safetensors")
MANIFEST_PATH = os.environ.get("MANIFEST_PATH", f"{ASSETS_ROOT}/banks/{ENTITY}_wander_manifest.json")
OUT_DIR = Path(os.environ.get("EVAL_OUT_DIR", f"{ASSETS_ROOT}/eval_gate"))

VIDEO_FPS = 25
AUDIO_SR = 16000
FRAME_NUM = 33
MOTION_NUM = 9
SLICE_FRAMES = FRAME_NUM - MOTION_NUM  # 24
SLICE_SAMPLES = SLICE_FRAMES * AUDIO_SR // VIDEO_FPS  # 15360


def fast_color_match(vid: torch.Tensor, ref_col: torch.Tensor, strength: float = 0.85) -> torch.Tensor:
    if strength <= 0:
        return vid
    # vid: [1, 3, T, H, W], ref_col: [1, 3, 1, H, W] or [3, H, W]
    ref = ref_col.to(device=vid.device, dtype=torch.float32)
    while ref.ndim < 5:
        ref = ref.unsqueeze(0)
    v = vid.float()
    v_mean = v.mean(dim=(2, 3, 4), keepdim=True)
    v_std = v.std(dim=(2, 3, 4), keepdim=True).clamp(min=1e-4)
    r_mean = ref.mean(dim=(2, 3, 4), keepdim=True)
    r_std = ref.std(dim=(2, 3, 4), keepdim=True).clamp(min=1e-4)
    matched = (v - v_mean) * (r_std / v_std) + r_mean
    return (v * (1.0 - strength) + matched * strength).clamp(-1.0, 1.0).to(vid.dtype)


def fold_lora_into_model(model, lora_path: str, scale: float):
    """Fold rank-r LoRA (lora_A, lora_B) into FP8Linear/Linear weights in-place."""
    sd = load_file(lora_path)
    folded = 0
    with torch.no_grad():
        for key in list(sd.keys()):
            if not key.endswith(".lora_A"):
                continue
            base_name = key[: -len(".lora_A")]
            b_key = f"{base_name}.lora_B"
            if b_key not in sd:
                continue
            mod = model.get_submodule(base_name)
            linear = mod.linear if hasattr(mod, "linear") else mod
            A = sd[key].to(device=linear.weight.device, dtype=torch.float32)
            B = sd[b_key].to(device=linear.weight.device, dtype=torch.float32)
            delta = (B @ A) * scale
            linear.weight.add_(delta.to(linear.weight.dtype))
            if hasattr(mod, "_fp8_weight_t"):
                mod._fp8_weight_t = None
                mod._fp8_weight_scale = None
            folded += 1
    print(f"[Gate] Folded {folded} LoRA layers at scale={scale}", flush=True)


def reset_base_weights(model, base_weights: dict):
    with torch.no_grad():
        for name, w_cpu in base_weights.items():
            mod = model.get_submodule(name)
            linear = mod.linear if hasattr(mod, "linear") else mod
            linear.weight.copy_(w_cpu.to(device=linear.weight.device, dtype=linear.weight.dtype))
            if hasattr(mod, "_fp8_weight_t"):
                mod._fp8_weight_t = None
                mod._fp8_weight_scale = None


@torch.no_grad()
def render_chunks(pipe, ref_lat, ref_col, audio_16k, n_chunks=3, init_motion=None, seed=42):
    win_sec = 2
    win_samples = AUDIO_SR * win_sec
    win_end = win_sec * VIDEO_FPS
    win_start = win_end - FRAME_NUM
    audio_dq = collections.deque([0.0] * win_samples, maxlen=win_samples)
    gen = torch.Generator(device=pipe.device).manual_seed(seed)

    if init_motion is not None:
        pipe.latent_motion_frames = init_motion.to(device=pipe.device, dtype=pipe.param_dtype).clone()
    else:
        pipe.latent_motion_frames = ref_lat[:, :2].to(device=pipe.device, dtype=pipe.param_dtype).clone()

    y_in = ref_lat.unsqueeze(0).to(device=pipe.device, dtype=pipe.param_dtype)
    all_rgb = []
    for ci in range(n_chunks):
        seg = audio_16k[ci * SLICE_SAMPLES : (ci + 1) * SLICE_SAMPLES]
        if len(seg) < SLICE_SAMPLES:
            seg = np.pad(seg, (0, SLICE_SAMPLES - len(seg)))
        audio_dq.extend(seg.tolist())
        arr = np.array(audio_dq, dtype=np.float32)

        t0 = time.perf_counter()
        emb = get_audio_embedding(pipe, arr, win_start, win_end).to(pipe.device)
        noise = torch.randn(
            pipe.config.out_dim,
            (pipe.frame_num - 1) // pipe.config.vae_stride[0] + 1,
            pipe.lat_h,
            pipe.lat_w,
            dtype=pipe.param_dtype,
            device=pipe.device,
            generator=gen,
        )
        mlen = pipe.latent_motion_frames.shape[1]
        for i in range(len(pipe.timesteps) - 1):
            noise[:, :mlen] = pipe.latent_motion_frames
            flow_pred = pipe.model(
                x=noise.unsqueeze(0),
                timestep=pipe.timesteps[i],
                context=emb,
                y=y_in,
            )[0]
            t_i = (pipe.timesteps[i][:, None, None, None] / pipe.num_timesteps).to(pipe.param_dtype)
            t_i_1 = (pipe.timesteps[i + 1][:, None, None, None] / pipe.num_timesteps).to(pipe.param_dtype)
            x_0 = noise - flow_pred * t_i
            noise = (1 - t_i_1) * x_0 + t_i_1 * torch.randn(
                x_0.size(), dtype=x_0.dtype, device=pipe.device, generator=gen
            )

        noise[:, :mlen] = pipe.latent_motion_frames
        pipe.latent_motion_frames = noise[:, -2:].clone()
        videos = pipe.vae.decode(noise)
        videos = fast_color_match(videos, ref_col, 0.85)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        rgb = (
            ((videos[0, :, -SLICE_FRAMES:] + 1.0) / 2.0)
            .permute(1, 2, 3, 0)
            .clip(0, 1)
            .mul(255.0)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        all_rgb.append(rgb)
        print(f"  chunk {ci}: 24f in {dt:.1f} ms", flush=True)
    return np.concatenate(all_rgb, axis=0)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Fix permissions on compiled assets while we are root inside container
    for d in ("/workspace/sparklive/banks", "/workspace/sparklive/loras"):
        for p in Path(d).glob("*"):
            os.chmod(p, 0o644)

    pipe = get_pipeline(
        world_size=1,
        ckpt_dir=CKPT_DIR,
        wav2vec_dir=WAV2VEC_DIR,
        model_type="lite",
    )
    if hasattr(pipe.model, "freqs") and pipe.model.freqs is not None:
        pipe.model.freqs = pipe.model.freqs.to(pipe.device)

    get_base_data(pipe, cond_image_path_or_dir=ANCHORS_DIR, base_seed=42, use_face_crop=False)
    ref_lat = pipe.ref_img_latent_dict["neutral"].clone()
    ref_col = pipe.cond_image_tensor_dict["neutral"].clone()
    ref_rgb = (
        ((ref_col[0, :, 0] + 1.0) / 2.0)
        .permute(1, 2, 0)
        .clip(0, 1)
        .mul(255.0)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )

    audio_16k, _ = librosa.load(WAV_PATH, sr=AUDIO_SR, mono=True)

    # Snapshot base weights ONLY for the 180 LoRA-targeted layers (fast CPU backup)
    lora_sd = load_file(LORA_PATH)
    target_names = sorted({k[: -len(".lora_A")] for k in lora_sd if k.endswith(".lora_A")})
    base_weights = {}
    for name in target_names:
        mod = pipe.model.get_submodule(name)
        linear = mod.linear if hasattr(mod, "linear") else mod
        base_weights[name] = linear.weight.detach().cpu().clone()

    print("\n[1/4] Rendering BASE FP8 (LoRA=0.0)...", flush=True)
    f_base = render_chunks(pipe, ref_lat, ref_col, audio_16k, n_chunks=3)

    print(f"\n[2/4] Rendering {ENTITY} LoRA r16 (scale=0.6)...", flush=True)
    fold_lora_into_model(pipe.model, LORA_PATH, scale=0.6)
    f_06 = render_chunks(pipe, ref_lat, ref_col, audio_16k, n_chunks=3)

    print(f"\n[3/4] Rendering {ENTITY} LoRA r16 (scale=1.0)...", flush=True)
    reset_base_weights(pipe.model, base_weights)
    fold_lora_into_model(pipe.model, LORA_PATH, scale=1.0)
    f_10 = render_chunks(pipe, ref_lat, ref_col, audio_16k, n_chunks=3)

    # Save 4-col x 5-row A/B comparison strip
    idxs = [4, 18, 34, 50, 66]
    sz = 256
    hdr_h = 34
    canvas = Image.new("RGB", (4 * sz, hdr_h + len(idxs) * sz), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)
    headers = [f"Canonical {ENTITY} Ref", "Base FP8 (0.0)", f"{ENTITY} LoRA r16 (0.6)", f"{ENTITY} LoRA r16 (1.0)"]
    for ci, htxt in enumerate(headers):
        draw.text((ci * sz + 12, 9), htxt, fill=(220, 235, 255))
    for ri, fi in enumerate(idxs):
        for ci, arr in enumerate([ref_rgb, f_base[fi], f_06[fi], f_10[fi]]):
            canvas.paste(Image.fromarray(arr).resize((sz, sz), Image.LANCZOS), (ci * sz, hdr_h + ri * sz))
        draw.text((8, hdr_h + ri * sz + 6), f"f={fi}", fill=(0, 240, 255))
    strip_out = OUT_DIR / f"{ENTITY}_lora_ab_strip.png"
    canvas.save(strip_out)
    print(f"[Gate] Wrote {strip_out}", flush=True)

    # [4/4] Kling Wander Idle -> 2-frame latent handoff -> Spoken FlashHead (scale=0.6)
    print("\n[4/4] Testing Kling Wander Idle -> 2-frame latent handoff -> Speech (scale=0.6)...", flush=True)
    reset_base_weights(pipe.model, base_weights)
    fold_lora_into_model(pipe.model, LORA_PATH, scale=0.6)
    bank = load_file(BANK_PATH)
    manifest = json.loads(Path(MANIFEST_PATH).read_text())
    chosen = None
    for c in manifest.get("clips", []):
        k = f"clip.{c['id']}"
        if k in bank and c.get("mood") in ("warm", "curious", "neutral", "fidget"):
            chosen = (c["id"], c["mood"], bank[k])
            break
    if chosen is None:
        k = next(k for k in bank if k.startswith("clip."))
        chosen = (k, "idle", bank[k])
    cid, cmood, clip_lat = chosen
    print(f"[Gate] Wander clip: {cid} (mood={cmood}), shape={tuple(clip_lat.shape)}", flush=True)

    # Decode first 5 latent frames (= 33 RGB frames, 1.32s pure Kling wander idle!)
    idle_lat = clip_lat[:, : min(5, clip_lat.shape[1]), :, :].to(device=pipe.device, dtype=pipe.param_dtype)
    with torch.no_grad():
        idle_vid = pipe.vae.decode(idle_lat)
        idle_vid = fast_color_match(idle_vid, ref_col, 0.5)
    idle_rgb = (
        ((idle_vid[0] + 1.0) / 2.0)
        .permute(1, 2, 3, 0)
        .clip(0, 1)
        .mul(255.0)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    trailing_2 = idle_lat[:, -2:, :, :].clone()
    # Use mood anchor from bank if present!
    mood_key = f"anchor.{cmood}"
    mood_lat = bank[mood_key].to(device=pipe.device, dtype=pipe.param_dtype) if mood_key in bank else ref_lat
    speech_after = render_chunks(pipe, mood_lat, ref_col, audio_16k, n_chunks=2, init_motion=trailing_2)

    # Boundary strip: last 3 Kling Idle frames + first 5 FlashHead Speech frames
    boundary = list(idle_rgb[-3:]) + list(speech_after[:5])
    h_canvas = Image.new("RGB", (len(boundary) * 256, 256 + 34), (14, 17, 23))
    h_draw = ImageDraw.Draw(h_canvas)
    for i, arr in enumerate(boundary):
        lbl = f"KLING IDLE -{3-i}" if i < 3 else f"SPEECH +{i-3}"
        col = (120, 255, 180) if i < 3 else (0, 215, 255)
        h_draw.text((i * 256 + 12, 9), lbl, fill=col)
        h_canvas.paste(Image.fromarray(arr).resize((256, 256), Image.LANCZOS), (i * 256, 34))
    h_out = OUT_DIR / f"{ENTITY}_wander_handoff_strip.png"
    h_canvas.save(h_out)
    print(f"[Gate] Wrote {h_out}", flush=True)

    # Also write side-by-side Base vs LoRA 0.6 MP4 + wander-to-speech MP4
    sbs = np.concatenate([f_base, f_06], axis=2)  # [72, 512, 1024, 3]
    imageio.mimwrite(str(OUT_DIR / f"{ENTITY}_base_vs_lora06.mp4"), sbs, fps=25, quality=8)
    imageio.mimwrite(
        str(OUT_DIR / f"{ENTITY}_wander_to_speech.mp4"),
        np.concatenate([idle_rgb, speech_after], axis=0),
        fps=25,
        quality=8,
    )
    print("[Gate] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
