#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fast per-entity LoRA trainer for SoulX-FlashHead 1.3B (WanModelAudioProject)
on pre-encoded LTX-VAE Kling v3.0 avatar pack latents.

Locks an avatar's hair, facial geometry, and lighting into FlashHead's DiT
distribution while preserving audio lip-sync generalization (audio
cross-attention layers stay frozen!).

Outputs a compact LoRA safetensors file foldable into base weights at load time
with ZERO runtime latency overhead in Glitter's `sparkles/flashhead` pack.
"""
import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

FLASHHEAD_ROOT = os.environ.get(
    "FLASHHEAD_ROOT", "/workspace/sparklive/eval/SoulX-FlashHead"
)
os.environ["FLASHHEAD_FP8"] = "0"
os.environ["FLASHHEAD_COMPILE"] = "0"
os.environ["FLASHHEAD_COMPILE_VAE"] = "0"
sys.path.insert(0, FLASHHEAD_ROOT)

from flash_head.src.modules.flash_head_model import WanModelAudioProject


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dx = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + dx.to(out.dtype)


def inject_lora(model: nn.Module, rank: int = 16, alpha: float = 16.0) -> dict[str, LoRALinear]:
    """Attach LoRA ONLY to self_attn.{q,k,v,o} and ffn.{0,2} — keep cross_attn & audio_proj FROZEN
    so audio-driven lip-sync remains 100% intact while visual identity & face dynamics lock to entity!"""
    targets = (".self_attn.q", ".self_attn.k", ".self_attn.v", ".self_attn.o", ".ffn.0", ".ffn.2")
    wrapped = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.startswith("blocks.") and name.endswith(targets):
            parent_name, child_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            lora = LoRALinear(mod, rank=rank, alpha=alpha)
            setattr(parent, child_name, lora)
            wrapped[name] = lora
    return wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="SoulX-FlashHead Model_Lite dir")
    ap.add_argument("--bank", required=True, help="Entity wander_bank.safetensors")
    ap.add_argument("--speech-latents", default="", help="Optional entity speech_latents.safetensors")
    ap.add_argument("--out", required=True, help="Output LoRA safetensors path")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"

    bank = load_file(args.bank)
    anchors = {k.split(".", 1)[1]: v.to(device=device, dtype=torch.bfloat16) for k, v in bank.items() if k.startswith("anchor.")}
    clips = [(k, v.to(device=device, dtype=torch.bfloat16)) for k, v in bank.items() if k.startswith("clip.") and v.shape[1] >= 5]
    if args.speech_latents and Path(args.speech_latents).exists():
        sp = load_file(args.speech_latents)
        for k, v in sp.items():
            if v.shape[1] >= 5:
                clips.append((k, v.to(device=device, dtype=torch.bfloat16)))
    print(f"[LoRA] Loaded {len(clips)} latent trajectories + {len(anchors)} anchors", flush=True)

    # Pre-slice all valid 5-latent (33-frame) training windows
    windows = []
    neutral_anchor = anchors.get("neutral", next(iter(anchors.values())))
    for name, lat in clips:
        # lat: [128, T_lat, 16, 16]
        t_lat = lat.shape[1]
        for s in range(0, t_lat - 5 + 1):
            windows.append((name, lat[:, s : s + 5], neutral_anchor))
    print(f"[LoRA] Total 33-frame training windows: {len(windows)}", flush=True)

    model = WanModelAudioProject.from_pretrained(args.model_dir)
    model.to(device=device, dtype=torch.bfloat16)
    model.requires_grad_(False)
    if hasattr(model, "freqs") and model.freqs is not None:
        model.freqs = model.freqs.to(device)
    wrapped = inject_lora(model, rank=args.rank, alpha=args.alpha)
    trainable = [p for m in wrapped.values() for p in (m.lora_A, m.lora_B)]
    print(f"[LoRA] Wrapped {len(wrapped)} layers ({sum(p.numel() for p in trainable)/1e6:.2f}M trainable params)", flush=True)

    # Silent/low-energy dummy audio embedding (shape [1, 33, 5, 12, 768]) — matches FlashHead audio_cond shape!
    # We keep audio cross-attention frozen so this trains identity + natural Kling motion prior cleanly.
    zero_audio = torch.zeros(1, 33, 5, 12, 768, device=device, dtype=torch.bfloat16)
    # FlashHead Model_Lite 4 distilled flow-matching timesteps (shift=5.0): focus LoRA strictly on the 4 inference sigmas!
    distilled_t = torch.tensor([1000.0, 937.5, 833.3333, 625.0], device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    t0 = time.perf_counter()
    losses = []

    model.train()
    for step in range(1, args.steps + 1):
        _, x0, y_ref = random.choice(windows)
        # x0: [128, 5, 16, 16]; prefix motion frames = x0[:, :2] (teacher-forced ground-truth motion)
        t_val = distilled_t[random.randint(0, len(distilled_t) - 1)]
        sigma = (t_val / 1000.0).to(torch.bfloat16)
        eps = torch.randn_like(x0)
        xt = (1.0 - sigma) * x0 + sigma * eps
        xt[:, :2] = x0[:, :2]  # exact FlashHead inference conditioning!

        # Velocity target: v = eps - x0 (verified from FlashHead x_0 = noise - flow_pred * t_i!)
        v_target = eps[:, 2:] - x0[:, 2:]

        opt.zero_grad(set_to_none=True)
        v_pred = model(
            x=xt.unsqueeze(0),
            timestep=t_val.reshape(1),
            context=zero_audio,
            y=y_ref.unsqueeze(0),
        )[0]
        loss = F.mse_loss(v_pred[:, 2:].float(), v_target.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        losses.append(float(loss.item()))
        if step % 50 == 0 or step == 1:
            avg = sum(losses[-50:]) / len(losses[-50:])
            dt = time.perf_counter() - t0
            print(f"[LoRA] step {step:4d}/{args.steps} | loss={avg:.5f} | elapsed={dt:.1f}s ({step/dt:.2f} step/s)", flush=True)

    # Save LoRA weights cleanly
    out_tensors = {}
    for name, mod in wrapped.items():
        out_tensors[f"{name}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        out_tensors[f"{name}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, args.out, metadata={"rank": str(args.rank), "alpha": str(args.alpha), "steps": str(args.steps)})
    print(f"[LoRA] Saved {args.out} ({Path(args.out).stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
