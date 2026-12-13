#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate portable Glitter `.sparkle/sparkle.json` packs and an all-in-one
`presence_bundle.json` manifest for SparkLive.

Writes relative paths inside each manifest so the packs work identically on
bare-metal Spark hosts and inside mounted containers.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def rel(from_dir: Path, target: Path) -> str:
    return os.path.relpath(target.resolve(), start=from_dir.resolve())


def write_pack(pack_dir: Path, manifest: dict) -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    out = pack_dir / "sparkle.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def discover_banks(banks_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    bank_assets: dict[str, str] = {}
    voice_ref_assets: dict[str, str] = {}
    if not banks_dir.is_dir():
        return bank_assets, voice_ref_assets
    for bank_file in sorted(banks_dir.glob("*_wander_bank.safetensors")):
        entity = bank_file.name.removesuffix("_wander_bank.safetensors")
        manifest = banks_dir / f"{entity}_wander_manifest.json"
        if manifest.is_file():
            bank_assets[f"bank.{entity}"] = str(bank_file)
            bank_assets[f"manifest.{entity}"] = str(manifest)
    for ref_file in sorted(banks_dir.glob("*_voice_ref.json")):
        entity = ref_file.name.removesuffix("_voice_ref.json")
        if entity and "." not in entity:
            voice_ref_assets[f"voice_ref.{entity}"] = str(ref_file)
    return bank_assets, voice_ref_assets


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Glitter Sparkle packs for SparkLive")
    ap.add_argument(
        "--assets-root",
        type=Path,
        required=True,
        help="Root directory containing glit/, trt_engines/, banks/ (or banks_v2/), preset_wavs/",
    )
    ap.add_argument(
        "--glit-dir",
        type=Path,
        default=None,
        help="Optional override directory containing drama3_nvfp4.glit & flashhead_nvfp4.glit",
    )
    ap.add_argument(
        "--banks-dir",
        type=Path,
        default=None,
        help="Optional override directory containing *_wander_bank.safetensors & *_voice_ref.json",
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to Drama 3 tokenizer.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output packs directory (default: <assets-root>/packs)",
    )
    ap.add_argument(
        "--extra-packs",
        type=Path,
        nargs="*",
        default=[],
        help="Additional Sparkle pack directories (e.g. parakeet, sparkscore, inkling) to include in presence_bundle.json",
    )
    ap.add_argument("--default-entity", default="default")
    ap.add_argument("--default-mood", default="warm")
    ap.add_argument("--max-seq-len", type=int, default=1536)
    args = ap.parse_args()

    root = args.assets_root.resolve()
    out_dir = (args.out_dir or (root / "packs")).resolve()
    glit_dir = (args.glit_dir or (root / "glit")).resolve()
    trt_dir = root / "trt_engines"
    if args.banks_dir:
        banks_dir = args.banks_dir.resolve()
    elif (root / "banks").is_dir():
        banks_dir = root / "banks"
    else:
        banks_dir = root / "banks_v2"

    raw_banks, raw_voice_refs = discover_banks(banks_dir)
    created: list[Path] = []
    bundle_packs: list[Path] = []

    # Prefer hybrid drama3_nvfp4.glit (dense=NVFP4 + lossless BF16 tower/heads, 18.6 ms/f) for
    # single-box GB10 real-time coexistence with FlashHead video + SparkQwen LLM; fall back to
    # drama3_tensorfold.glit if only the BF16-dense pack is present.
    drama_glit = None
    for candidate in (
        glit_dir / "drama3_nvfp4.glit",
        out_dir / "drama3" / "drama3_nvfp4.glit",
        glit_dir / "drama3_tensorfold.glit",
        out_dir / "drama3" / "drama3_tensorfold.glit",
    ):
        if candidate.is_file():
            drama_glit = candidate
            break
    if drama_glit is not None:
        pdir = out_dir / "drama3-nvfp4.sparkle"
        assets = {
            "tokenizer": rel(pdir, args.tokenizer),
        }
        for key, fname in (
            ("dac_plan", "fish_dac_dec_fp16.plan"),
            ("voice_refs", "voice_refs.json"),
        ):
            p = trt_dir / fname
            if p.is_file():
                assets[key] = rel(pdir, p)
        for k, v in raw_voice_refs.items():
            assets[k] = rel(pdir, Path(v))
        created.append(
            write_pack(
                pdir,
                {
                    "schema": "glitter.sparkle.v1",
                    "name": "drama3-nvfp4",
                    "arch": "drama3",
                    "weights": rel(pdir, drama_glit),
                    "assets": assets,
                    "options": {
                        "entity": args.default_entity,
                        "max_seq_len": args.max_seq_len,
                    },
                },
            )
        )
        bundle_packs.append(pdir)

    flashhead_chosen: Path | None = None
    for variant, fname in (
        ("flashhead-nvfp4", "flashhead_nvfp4.glit"),
        ("flashhead-bf16", "flashhead_bf16.glit"),
    ):
        fh_glit = glit_dir / fname
        if not fh_glit.is_file() and (out_dir / "flashhead" / fname).is_file():
            fh_glit = out_dir / "flashhead" / fname
        if not fh_glit.is_file():
            continue
        pdir = out_dir / f"{variant}.sparkle"
        assets = {}
        for key, plan in (
            ("wav2vec_plan", "wav2vec2_fp16.plan"),
            ("vae_dec_plan", "ltx_vae_dec_fp16.plan"),
            ("vae_enc9_plan", "ltx_vae_enc9_fp16.plan"),
        ):
            p = trt_dir / plan
            if p.is_file():
                assets[key] = rel(pdir, p)
        for k, v in raw_banks.items():
            assets[k] = rel(pdir, Path(v))
        created.append(
            write_pack(
                pdir,
                {
                    "schema": "glitter.sparkle.v1",
                    "name": variant,
                    "arch": "flashhead",
                    "weights": rel(pdir, fh_glit),
                    "assets": assets,
                    "options": {
                        "entity": args.default_entity,
                        "mood": args.default_mood,
                    },
                },
            )
        )
        if flashhead_chosen is None:
            flashhead_chosen = pdir

    if flashhead_chosen is not None:
        bundle_packs.append(flashhead_chosen)

    avatar_only_packs = list(bundle_packs)
    presence_only_packs = list(bundle_packs)

    for extra in args.extra_packs:
        ep = extra.resolve()
        sp_json = ep if (ep.is_file() and ep.name == "sparkle.json") else (ep / "sparkle.json")
        if not sp_json.is_file():
            continue
        pdir = sp_json.parent
        bundle_packs.append(pdir)
        try:
            meta = json.loads(sp_json.read_text(encoding="utf-8"))
            arch = str(meta.get("arch", "")).lower()
        except Exception:
            arch = ""
        if arch in ("parakeet", "sparkscore", "stt", "scorer"):
            presence_only_packs.append(pdir)

    if not created:
        raise SystemExit(f"No .glit packs found under {glit_dir}")

    preset_dir = root / "preset_wavs"

    def write_bundle(fname: str, name: str, profile: str, packs_list: list[Path]) -> Path:
        manifest: dict = {
            "schema": "glitter.bundle.v1",
            "name": name,
            "profile": profile,
            "default_entity": args.default_entity,
            "default_mood": args.default_mood,
            "sparkles": [rel(out_dir, p) for p in packs_list],
        }
        if preset_dir.is_dir():
            manifest["preset_dir"] = rel(out_dir, preset_dir)
        out_p = out_dir / fname
        out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return out_p

    b_avatar = write_bundle(
        "sparklive-avatar-only.json", "sparklive-avatar-only", "avatar-only", avatar_only_packs
    )
    b_pres = write_bundle(
        "sparklive-presence.json", "sparklive-presence", "presence", presence_only_packs
    )
    b_single = write_bundle(
        "sparklive-single-box.json", "sparklive-single-box", "single-box", bundle_packs
    )
    # Keep presence_bundle.json as canonical default pointing to full single-box bundle
    b_compat = write_bundle(
        "presence_bundle.json", "spark-presence-all-in-one", "single-box", bundle_packs
    )

    for path in created:
        print(f"Wrote {path}")
    for bp, plist in (
        (b_avatar, avatar_only_packs),
        (b_pres, presence_only_packs),
        (b_single, bundle_packs),
        (b_compat, bundle_packs),
    ):
        print(f"Wrote {bp} ({len(plist)} sparkles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
