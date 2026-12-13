#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export SparkLive auxiliary decoders (Causal LTX-VAE Decoder, Wav2Vec2,
and Fish DAC 44.1 kHz Decoder) to GB10-native TensorRT 10.13 `.plan` engines
for direct C++ TensorRT execution on Glitter's shared CUDA stream (`libglitter_trt.so`).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FLASHHEAD_ROOT = os.environ.get("FLASHHEAD_ROOT", "/workspace/sparklive/eval/SoulX-FlashHead")
SPARKDRAMA_CODEC_ROOT = os.environ.get("SPARKDRAMA_CODEC_ROOT", "/workspace/sparklive/tools")

# The audio encoder's fixed window: 640 frames of 2048 samples, 29.7 s at 44.1 kHz.
DAC_ENC_FRAMES = 640
DAC_HOP = 2048
# A code is the nearest of 1024 or 4096 neighbours, so rounding moves a frame here and there (a good
# plan agrees on 99% or more in every codebook). Under this the plan is wrong, and is not kept.
DAC_ENC_MIN_SAME = 0.95


class LtxVaeDecoderWrapper(nn.Module):
    """Wraps SoulX-FlashHead CausalVideoAutoencoder decode([1, 128, 5, 16, 16]) -> [1, 3, 24, 512, 512]."""

    def __init__(self, vae_model, dtype: torch.dtype):
        super().__init__()
        self.vae = vae_model
        self.register_buffer(
            "std_of_means",
            vae_model.std_of_means.detach().to(dtype).view(1, -1, 1, 1, 1),
        )
        self.register_buffer(
            "mean_of_means",
            vae_model.mean_of_means.detach().to(dtype).view(1, -1, 1, 1, 1),
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        unnorm = latents * self.std_of_means + self.mean_of_means
        out = self.vae.decode(unnorm, return_dict=False, target_shape=unnorm.shape)[0]
        return out[:, :, -24:, :, :].clamp(-1.0, 1.0)


class LtxVaeEncoderWrapper(nn.Module):
    """Wraps SoulX-FlashHead CausalVideoAutoencoder encode([1, 3, 8k+1, 512, 512]) -> [1, 128, k+1, 16, 16].

    9 frames: matches official FlashHeadPipeline.generate(): re-encodes the trailing 9 color-corrected
    RGB frames in [-1, 1] into exact causal motion latents [1-frame lat0, 8-frame lat1]
    so chunk N+1 starts with a genuine 1-frame causal latent (zero autoregressive blur drift!).
    33 frames: one chunk of a filmed clip (9 frames of what came before, then its 24 frames), the
    form an avatar bank stores and `ltx_vae_dec_fp16.plan` plays.
    """

    def __init__(self, vae_model, dtype: torch.dtype):
        super().__init__()
        self.vae = vae_model
        self.register_buffer(
            "std_of_means",
            vae_model.std_of_means.detach().to(dtype).view(1, -1, 1, 1, 1),
        )
        self.register_buffer(
            "mean_of_means",
            vae_model.mean_of_means.detach().to(dtype).view(1, -1, 1, 1, 1),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        dist = self.vae.encode(rgb, return_dict=False)[0]
        latents = dist.mode()
        return (latents - self.mean_of_means) / self.std_of_means


class FlashHeadWav2Vec2Wrapper(nn.Module):
    """Exact replica of FlashHeadPipeline.preprocess_audio(2s @ 16kHz, 25fps):
    1. Zero-mean unit-variance normalization (Wav2Vec2FeatureExtractor)
    2. FlashHead Wav2Vec2Model with internal linear_interpolation to seq_len=50
    3. Output [50, 12, 768] FP16 (rearranged from [1, 12, 50, 768] -> [50, 12, 768])!
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio_16k: torch.Tensor) -> torch.Tensor:
        # audio_16k: [1, 32000] FP32
        mean = audio_16k.mean(dim=-1, keepdim=True)
        var = ((audio_16k - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = (audio_16k - mean) * torch.rsqrt(var + 1e-7)
        res = self.model(normed, seq_len=50, output_hidden_states=True)
        # Layers 1..=12 stacked as [1, 12, 50, 768] -> [50, 12, 768] FP16
        hs = torch.stack(res.hidden_states[1:13], dim=1)[0]
        return hs.permute(1, 0, 2).contiguous().to(torch.float16)


class FishDacDecoderWrapper(nn.Module):
    """Static-shape Fish Audio Drama 3 DAC decoder: [1, 10, 32] int32 -> [1, 1, 65536] float32.

    100% causal: stream with 16-frame overlap prefix + up to 16 new frames (743 ms) per call,
    right-padding any shorter tail with zeros and slicing the exact `new_frames * 2048` samples.
    """

    def __init__(self, dac_model):
        super().__init__()
        self.semantic_quantizer = dac_model.quantizer.semantic_quantizer
        self.residual_quantizer = dac_model.quantizer.quantizer
        self.post_module = dac_model.quantizer.post_module
        self.upsample = dac_model.quantizer.upsample
        self.decoder = dac_model.decoder

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        idx = indices.to(torch.long)
        sem = torch.clamp(idx[:, :1, :], 0, 4095)
        res = torch.clamp(idx[:, 1:, :], 0, 1023)
        z_sem = self.semantic_quantizer.from_codes(sem)[0]
        z_res = self.residual_quantizer.from_codes(res)[0]
        z_q = z_sem + z_res
        z_q = self.post_module(z_q)
        z_q = self.upsample(z_q)
        return self.decoder(z_q)


class FishDacEncoderWrapper(nn.Module):
    """Static-shape Fish DAC encoder: [1, 1, 640 * 2048] float32 at 44.1 kHz -> [1, 10, 640] int32,
    the ten codebooks a voice reference stores.

    Every layer is causal, so a shorter recording padded with silence on the right gets the same
    codes for its own frames as the reference encoder gives it: the caller keeps the first
    ceil(samples / 2048) frames.
    """

    def __init__(self, dac_model):
        super().__init__()
        self.encoder = dac_model.encoder
        self.quantizer = dac_model.quantizer

    def forward(self, pcm_44k: torch.Tensor) -> torch.Tensor:
        return self.quantizer.encode_codes(self.encoder(pcm_44k)).to(torch.int32)


def run_trtexec(
    onnx_path: Path,
    plan_path: Path,
    extra_args: list[str],
    precision_flag: str = "--fp16",
    workspace: str = "4096MiB",
):
    # trtexec 10.13 reads "4096MiB" as 4096 bytes. The small engines build with that; one that
    # needs real room passes megabytes as "24576M".
    cmd = [
        "/opt/tensorrt/bin/trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={plan_path}",
        f"--memPoolSize=workspace:{workspace}",
        "--avgRuns=10",
    ]
    if precision_flag:
        cmd.append(precision_flag)
    cmd.extend(extra_args)
    print(f"[TRT] Running: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(
        f"[TRT] Built {plan_path} ({plan_path.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def export_wav2vec2(wav2vec_dir: Path, out_dir: Path):
    sys.path.insert(0, FLASHHEAD_ROOT)
    from flash_head.audio_analysis.wav2vec2 import Wav2Vec2Model

    print("[Export 1/3] Exporting FlashHead Wav2Vec2 (seq_len=50, baked norm -> [50, 12, 768] FP16)...", flush=True)
    m = Wav2Vec2Model.from_pretrained(str(wav2vec_dir)).eval().cuda().float()
    wrap = FlashHeadWav2Vec2Wrapper(m).eval().cuda()
    dummy = torch.randn(1, 32000, device="cuda", dtype=torch.float32) * 0.1
    with torch.no_grad():
        y = wrap(dummy)
        print(f"  Wav2Vec2 eager output: shape={tuple(y.shape)} dtype={y.dtype} min={y.min():.3f} max={y.max():.3f}", flush=True)
    onnx_path = out_dir / "wav2vec2_fp16.onnx"
    plan_path = out_dir / "wav2vec2_fp16.plan"
    with torch.no_grad():
        torch.onnx.export(
            wrap,
            (dummy,),
            str(onnx_path),
            input_names=["audio_16k"],
            output_names=["audio_emb"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
    run_trtexec(onnx_path, plan_path, [], "--fp16")


def export_ltx_vae(vae_dir: Path, out_dir: Path):
    os.environ["FLASHHEAD_FP8"] = "0"
    os.environ["FLASHHEAD_COMPILE"] = "0"
    os.environ["FLASHHEAD_COMPILE_VAE"] = "0"
    sys.path.insert(0, FLASHHEAD_ROOT)
    from flash_head.ltx_video.ltx_vae import LtxVAE
    from safetensors.torch import load_file

    print("[Export 2/3] Exporting Causal LTX-VAE Decoder ([1, 128, 5, 16, 16] -> [1, 3, 24, 512, 512])...", flush=True)
    bank_env = os.environ.get("SPARKLIVE_SAMPLE_BANK", "")
    bank_path = Path(bank_env) if bank_env else None
    if bank_path and bank_path.is_file():
        sd = load_file(str(bank_path))
        ref_lat = sd["anchor.neutral"].unsqueeze(0).cuda()
    else:
        ref_lat = torch.randn(1, 128, 5, 16, 16, device="cuda", dtype=torch.bfloat16) * 0.5

    vae_fp16 = LtxVAE(pretrained_model_type_or_path=str(vae_dir), dtype=torch.float16, device="cuda")
    wrap_fp16 = LtxVaeDecoderWrapper(vae_fp16.model, torch.float16).eval().cuda()
    export_dummy = ref_lat.to(torch.float16)
    onnx_path = out_dir / "ltx_vae_dec_fp16.onnx"
    plan_path = out_dir / "ltx_vae_dec_fp16.plan"
    with torch.no_grad():
        torch.onnx.export(
            wrap_fp16,
            (export_dummy,),
            str(onnx_path),
            input_names=["latents"],
            output_names=["rgb_24f"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
    run_trtexec(onnx_path, plan_path, [], "--fp16")


def export_ltx_vae_encoder(vae_dir: Path, out_dir: Path, frames: int, output_name: str):
    os.environ["FLASHHEAD_FP8"] = "0"
    os.environ["FLASHHEAD_COMPILE"] = "0"
    os.environ["FLASHHEAD_COMPILE_VAE"] = "0"
    sys.path.insert(0, FLASHHEAD_ROOT)
    from flash_head.ltx_video.ltx_vae import LtxVAE

    lat = (frames - 1) // 8 + 1
    print(
        f"[Export 2b] Exporting Causal LTX-VAE {frames}-frame Encoder "
        f"([1, 3, {frames}, 512, 512] -> [1, 128, {lat}, 16, 16])...",
        flush=True,
    )
    vae_fp16 = LtxVAE(pretrained_model_type_or_path=str(vae_dir), dtype=torch.float16, device="cuda")
    wrap = LtxVaeEncoderWrapper(vae_fp16.model, torch.float16).eval().cuda()
    dummy = torch.randn(1, 3, frames, 512, 512, device="cuda", dtype=torch.float16).clamp(-1.0, 1.0)
    with torch.no_grad():
        y = wrap(dummy)
        # Check parity against PyTorch LtxVAE.encode (BF16)
        vae_bf16 = LtxVAE(pretrained_model_type_or_path=str(vae_dir), dtype=torch.bfloat16, device="cuda")
        ref = vae_bf16.encode(dummy.to(torch.bfloat16)).unsqueeze(0).float()
        diff = (y.float() - ref).abs().mean().item()
        print(f"  LTX-VAE enc{frames} eager: shape={tuple(y.shape)} mean_diff_vs_bf16={diff:.5f}", flush=True)
        del vae_bf16
        torch.cuda.empty_cache()

    onnx_path = out_dir / f"ltx_vae_enc{frames}_fp16.onnx"
    plan_path = out_dir / f"ltx_vae_enc{frames}_fp16.plan"
    with torch.no_grad():
        torch.onnx.export(
            wrap,
            (dummy,),
            str(onnx_path),
            input_names=[f"rgb_{frames}f"],
            output_names=[output_name],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
    run_trtexec(onnx_path, plan_path, [], "--fp16", workspace="4096MiB" if frames <= 9 else "24576M")


def export_fish_dac(drama_dir: Path, out_dir: Path):
    print(f"[Export 3/3] Exporting Fish DAC 44.1 kHz Decoder (static [1, 10, 32] -> [1, 1, 65536])...", flush=True)
    dac = _load_fish_dac(drama_dir)
    wrap = FishDacDecoderWrapper(dac).eval().cuda()

    dummy = torch.randint(0, 1024, (1, 10, 32), device="cuda", dtype=torch.int32)
    with torch.no_grad():
        y = wrap(dummy)
        # Verify causality: changing frames 20..32 must NOT alter samples 0..20*2048!
        dummy2 = dummy.clone()
        dummy2[:, :, 20:] = 0
        y2 = wrap(dummy2)
        causal_diff = (y[:, :, : 20 * 2048] - y2[:, :, : 20 * 2048]).abs().max().item()
        print(
            f"  Fish DAC eager: shape={tuple(y.shape)} min={y.min():.3f} max={y.max():.3f} causal_diff={causal_diff:.2e}",
            flush=True,
        )

    onnx_path = out_dir / "fish_dac_dec_fp16.onnx"
    plan_path = out_dir / "fish_dac_dec_fp16.plan"
    with torch.no_grad():
        torch.onnx.export(
            wrap,
            (dummy,),
            str(onnx_path),
            input_names=["codes"],
            output_names=["pcm_44k"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
    # Build TRT engine in FP32 (Snake1d reciprocal saturates FP16; FP32 runs in 16.9 ms = 2.2% GB10!)
    run_trtexec(onnx_path, plan_path, [], "")


def _load_fish_dac(drama_dir: Path):
    sys.path.insert(0, SPARKDRAMA_CODEC_ROOT)
    from sparkdrama.reference import codec_layers
    from sparkdrama.reference.codec_factory import load_codec

    def eager_snake_forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)

    codec_layers.Snake1d.forward = eager_snake_forward
    dac = load_codec(str(drama_dir), device="cuda")
    try:
        dac.fold_weight_norm()
    except Exception as exc:
        print(f"  fold_weight_norm note: {exc}", flush=True)
    return dac.eval().float().cuda()


def _run_plan(plan_path: Path, feeds: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]) -> None:
    """Run a built plan once on tensors already on the GPU."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan_path.read_bytes())
    ctx = engine.create_execution_context()
    for name, tensor in {**feeds, **outputs}.items():
        ctx.set_tensor_address(name, tensor.data_ptr())
    if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
        raise RuntimeError(f"{plan_path.name} did not run")
    torch.cuda.synchronize()


def _same_codes(a: torch.Tensor, b: torch.Tensor) -> list[float]:
    """Share of frames with the same code, for each of the ten codebooks."""
    return [round(float((a[cb] == b[cb]).float().mean()), 4) for cb in range(a.shape[0])]


def export_fish_dac_encoder(drama_dir: Path, out_dir: Path, check_wav: Path | None = None):
    samples = DAC_ENC_FRAMES * DAC_HOP
    print(
        f"[Export] Exporting Fish DAC 44.1 kHz Encoder (static [1, 1, {samples}] -> [1, 10, {DAC_ENC_FRAMES}])...",
        flush=True,
    )
    dac = _load_fish_dac(drama_dir)
    wrap = FishDacEncoderWrapper(dac).eval().cuda()
    torch.backends.cudnn.allow_tf32 = False  # the reference the plan is checked against, in full FP32

    if check_wav is not None:
        import soundfile as sf

        clip, sr = sf.read(str(check_wav), dtype="float32")
        if clip.ndim > 1:
            clip = clip.mean(axis=1)
        if sr != 44100:
            import librosa

            clip = librosa.resample(clip, orig_sr=sr, target_sr=44100)
        clip = torch.from_numpy(clip[:samples]).cuda()
    else:  # no recording to hand: noise still shows whether the plan and the model agree
        clip = torch.randn(10 * 44100, device="cuda") * 0.1
    padded = torch.zeros(1, 1, samples, device="cuda")
    padded[0, 0, : clip.numel()] = clip

    with torch.no_grad():
        ref, lengths = dac.encode(clip.unsqueeze(0))
        n = int(lengths[0].item())
        ref = ref[0, :, :n].to(torch.int32)
        if n != -(-clip.numel() // DAC_HOP):
            raise RuntimeError(f"the codec gave {n} frames for {clip.numel()} samples: not one per {DAC_HOP}")
        same = _same_codes(wrap(padded)[0, :, :n], ref)
        print(
            f"  Fish DAC encoder eager: {n} frames ({n * DAC_HOP / 44100:.2f} s), "
            f"same codes as the reference encoder per codebook: {same}",
            flush=True,
        )
        if min(same) < DAC_ENC_MIN_SAME:  # padding on the right changed the recording's own frames
            raise RuntimeError("the padded encoder disagrees with the reference encoder: is the codec still causal?")

    onnx_path = out_dir / "fish_dac_enc_fp32.onnx"
    plan_path = out_dir / "fish_dac_enc_fp32.plan"
    with torch.no_grad():
        torch.onnx.export(
            wrap,
            (padded,),
            str(onnx_path),
            input_names=["pcm_44k"],
            output_names=["codes"],
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
    # FP32 for the reason the decoder is: Snake1d's reciprocal saturates in FP16. And no TF32: a
    # code is the nearest of 1024 or 4096 neighbours, and its 10-bit mantissa picks another one.
    run_trtexec(onnx_path, plan_path, ["--noTF32"], "", workspace="16384M")

    got = torch.zeros(1, 10, DAC_ENC_FRAMES, device="cuda", dtype=torch.int32)
    _run_plan(plan_path, {"pcm_44k": padded}, {"codes": got})
    got = got[0, :, :n]
    with torch.no_grad():
        heard_ref = dac.from_indices(ref.unsqueeze(0).long())[0, 0]
        heard_got = dac.from_indices(got.unsqueeze(0).long())[0, 0]
        both = min(heard_ref.numel(), heard_got.numel(), clip.numel())
        apart = (heard_ref[:both] - heard_got[:both]).pow(2).mean().sqrt().item()
        loud = heard_ref[:both].pow(2).mean().sqrt().item()
    same = _same_codes(got, ref)
    print(
        f"  Fish DAC encoder plan: same codes as the reference encoder per codebook: {same}; "
        f"decoded back, the two differ by {apart:.5f} RMS against a signal of {loud:.5f} RMS",
        flush=True,
    )
    if min(same) < DAC_ENC_MIN_SAME:
        plan_path.unlink()
        raise RuntimeError(f"{plan_path.name} disagrees with the reference encoder and was not kept")


def encode_voice_refs(drama_dir: Path, out_dir: Path):
    """Pre-encode voice reference WAVs from `SPARKLIVE_VOICE_REFS_SPEC` JSON into Drama 3 codec codes."""
    import soundfile as sf

    spec_path = Path(os.environ.get("SPARKLIVE_VOICE_REFS_SPEC", ""))
    if not spec_path.is_file():
        print("  [Skip voice_refs] Set SPARKLIVE_VOICE_REFS_SPEC to a JSON list of {entity, wav, transcript}, or use tools/compile_entity_pack.py.", flush=True)
        return
    sys.path.insert(0, SPARKDRAMA_CODEC_ROOT)
    from sparkdrama.reference.codec_factory import load_codec

    dac = load_codec(str(drama_dir), device="cuda").eval().float().cuda()
    raw_refs = json.loads(spec_path.read_text(encoding="utf-8"))
    refs = [(r["entity"], r["wav"], r["transcript"]) for r in raw_refs]
    out_refs = {}
    for name, wav_path, transcript in refs:
        p = Path(wav_path)
        if not p.exists():
            print(f"  [Skip ref] {wav_path} not found", flush=True)
            continue
        pcm, sr = sf.read(str(p), dtype="float32")
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        if sr != 44100:
            import librosa

            pcm = librosa.resample(pcm, orig_sr=sr, target_sr=44100)
        t = torch.from_numpy(pcm).unsqueeze(0).cuda()
        with torch.no_grad():
            codes, lengths = dac.encode(t)
        n_frames = int(lengths[0].item())
        c_list = codes[0, :, :n_frames].cpu().to(torch.int32).tolist()
        out_refs[name] = {
            "wav_path": wav_path,
            "transcript": transcript,
            "sample_rate": 44100,
            "num_frames": n_frames,
            "codes": c_list,
        }
        print(f"  Encoded voice ref `{name}`: {n_frames} frames ({n_frames/21.533:.2f}s)", flush=True)

    ref_json = out_dir / "voice_refs.json"
    ref_json.write_text(json.dumps(out_refs))
    print(f"[Refs] Wrote {ref_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae-dir", default="/workspace/sparklive/eval/checkpoints/SoulX-FlashHead-1_3B/VAE_LTX")
    ap.add_argument("--wav2vec-dir", default="/workspace/sparklive/pretrained_dir/wav2vec2-base-960h")
    ap.add_argument("--drama-dir", default="/workspace/drama3")
    ap.add_argument("--out-dir", default="/workspace/sparklive/trt_engines")
    ap.add_argument(
        "--only",
        choices=["all", "wav2vec", "vae", "vae_enc9", "vae_enc33", "dac", "dac_enc", "refs", "wav2vec_dac_refs"],
        default="all",
    )
    ap.add_argument(
        "--check-wav", default="", help="A recording to check the audio encoder plan against the reference encoder"
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "wav2vec", "wav2vec_dac_refs"):
        export_wav2vec2(Path(args.wav2vec_dir), out_dir)
    if args.only in ("all", "vae"):
        export_ltx_vae(Path(args.vae_dir), out_dir)
    if args.only in ("all", "vae_enc9"):
        export_ltx_vae_encoder(Path(args.vae_dir), out_dir, 9, "motion_latents")
    if args.only in ("all", "vae_enc33"):
        export_ltx_vae_encoder(Path(args.vae_dir), out_dir, 33, "chunk_latents")
    if args.only in ("all", "dac", "wav2vec_dac_refs"):
        export_fish_dac(Path(args.drama_dir), out_dir)
    if args.only in ("all", "dac_enc"):
        export_fish_dac_encoder(Path(args.drama_dir), out_dir, Path(args.check_wav) if args.check_wav else None)
    if args.only in ("all", "refs", "wav2vec_dac_refs"):
        encode_voice_refs(Path(args.drama_dir), out_dir)


if __name__ == "__main__":
    main()
