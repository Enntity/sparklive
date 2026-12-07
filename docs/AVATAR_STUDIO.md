<!-- SPDX-License-Identifier: Apache-2.0 -->
# Avatar Studio — Cold-Start Avatar Pack Guide

SparkLive lets you build a brand-new live 25 fps voice + video avatar from scratch in three progressive tiers — starting in **~60 seconds** with zero cloud APIs.

---

## Tier 0 — Instant Start (~60 seconds, 100% local)

Provide either your own assets or let Glitter generate them on-demand:

1. **Portrait (`identity/home.png`)**:
   - Upload any clear, front-facing head-and-shoulders photo (PNG/JPG), **or**
   - Enter a portrait description in **Avatar Studio (`/studio`)** to generate one locally via Glitter's on-demand `flux2-klein-4b` Sparkle.
2. **Voice Seed (`voice/reference.wav`)**:
   - Upload a clean 5–15 second WAV clip + its transcript, **or**
   - Click **Roll New Voice Seed** to mint fresh synthetic 44.1 kHz voices locally via Drama 3 until you find one you like.
3. **Auto-Mint 6 Expressive Voice Registers (~20 seconds)**:
   - Enabled by default (`mint_registers: true`). From your single seed clip, Studio runs a validated 1st-gen Drama 3 pass to mint dedicated voice references for `warm`, `curious`, `playful`, `excited`, `soft`, and `thoughtful` and warms Glitter's prefix cache — giving brand-new avatars full conversational pitch range, rising questions, and unvoiced whispers without recording 6 separate takes.
4. **Compile & Hot-Register**:
   - Compiles `<slug>_wander_bank.safetensors`, `<slug>_wander_manifest.json`, and `<slug>_voice_ref.json` via `tools/compile_entity_pack.py` and hot-registers the avatar with `/v1/live/register_entity` — **zero server restart required**.

### CLI Equivalent

```bash
./bin/sparklive create \
  --name "Nova" \
  --image ./my_portrait.png \
  --voice ./my_voice_8s.wav \
  --ref-text "Hey there, nice to meet you..." \
  --activate
```

Or mint 6 expressive registers for an already-registered avatar:

```bash
./bin/sparklive mint-voices \
  --entity nova \
  --seed-wav ./avatars/nova-avatar/voice/reference.wav \
  --out-dir ./avatars/nova-avatar/voice/registers
```

---

## Tier 1 — Local Motion Upgrade (~3–5 minutes, 100% local)

Check **Generate local motion clips** in Avatar Studio (or pass `--local-motion` to `sparklive create`). Uses Glitter's on-demand `wan22-ti2v-5b` Sparkle to synthesize short bookended `idle_breathe`, `smile`, `nod`, `think`, and `curious` clips from `home.png` and packs them into `wander_bank.safetensors` for 0%-DiT natural idle breathing and reactions.

---

## Tier 2 — Studio Pack & Optional Identity LoRA (Power Users)

If you have a full multi-clip bookended video pack (`.tar` or extracted directory with `manifest.json`):

```bash
# 1. Compile full 1.0x bookended wander bank + voice ref
python3 tools/compile_entity_pack.py \
  --pack /path/to/my-avatar-pack.tar \
  --entity nova \
  --out-dir ./banks

# 2. (Optional) Train a lightweight rank-16 FlashHead identity LoRA (zero runtime cost)
python3 tools/train_entity_lora.py --bank ./banks/nova_wander_bank.safetensors --out ./loras/nova_lora_r16.safetensors

# 3. Hot-register live
./bin/sparklive register \
  --entity nova \
  --voice-ref ./banks/nova_voice_ref.json \
  --bank ./banks/nova_wander_bank.safetensors \
  --manifest ./banks/nova_wander_manifest.json \
  --activate
```
