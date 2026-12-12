<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkLive

**Real-time 25 fps neural video, natural expressive voice, live Voice-Call Bridge, and first-run Avatar Studio for NVIDIA DGX Spark (GB10 / SM121), powered by [Glitter](https://github.com/Enntity/glitter) Sparkles.**

Give **any** personal AI bot — **Hermes, OpenClaw, Claude Code, Codex, Ollama, vLLM, OpenAI/Anthropic APIs, or your own custom agent** — a natural, sub-second, interruptible FaceTime-style presence running 100% locally on your GPU.

## What's Inside

- **Real-Time Presence Engine ([Glitter](https://github.com/Enntity/glitter) `:8791`)**:
  - **Voice (Drama 3 Hybrid NVFP4 + BF16 Tower)**: 44.1 kHz expressive speech (`18.6 ms/f` on GB10), 6 hot-cached emotional voice registers (`warm`, `curious`, `playful`, `excited`, `soft`, `thoughtful`), inline cues (`[laughs]`, `[sighs]`, `[whispering]`), zero audio underruns.
  - **25 fps Neural Video (FlashHead 1.3B NVFP4/BF16 + Causal LTX-VAE)**: bookended 0%-DiT wander-gesture idle banks with seamless 2-frame latent handoff into live lip-synced speech.
  - **Ears (Parakeet 0.6B STT + Zero-Latency CPU Prosody)**: ~90–145 ms transcription alongside pitch, loudness, spectral brightness, voicing, and speaking pace extracted on CPU overlapped with GPU execution (~0 ms added latency, 0 GPU cost).
  - **Optional Social/Visual Scorer (SparkScore 27B NVFP4)**: ~170–200 ms opportunistic facial expression & vocal tone scoring.
- **Bidirectional WebRTC / WS Media Gateway (`gateway/webrtc_gateway.py`, `:8790`)**:
  - Bidirectional WebRTC (H.264/Opus downlink + Opus mic uplink on one `RTCPeerConnection` → **free browser Acoustic Echo Cancellation**) plus atomic paired `0x03` WebSocket frames for native apps.
- **Real-Time Voice-Call Bridge & Embodiment Layer (`bridge/`)**:
  - Owns VAD, sub-30 ms barge-in, Parakeet prosody calibration, streaming sentence chunking, Drama 3 register steering, and optional camera smile-mirroring so *any* streaming text bot feels naturally alive.
  - Built-in adapters: **OpenAI-compatible SSE** (Hermes, OpenClaw, Ollama, vLLM, LiteLLM), **Anthropic Messages SSE**, **Claude Code (`stream-json`)**, **Codex (`exec --json`)**, **Bidirectional Agent WebSocket (`/ws/agent`)**, plus an optional ambient desk-presence **MCP server** (`bin/sparklive mcp`).
- **A mind per avatar (`bridge/minds.py`, `/v1/mind/*`)**:
  - Each avatar has a name, a short description of who they are, and a brain. **Direct model** makes one streaming call per turn to any OpenAI-compatible or Anthropic endpoint, cloud or local: the avatar knows its name and manner and holds a conversation, and that is all it is. **Enntity Runtime** hands the turn to a connected [Enntity Runtime](https://github.com/Enntity) entity, which brings its own identity, memory and body language; SparkLive gives it the face and voice.
- **First-Run Avatar Studio (`studio/` & `/studio`)**:
  - Go from **zero assets to live 25 fps avatar in ~60 seconds**: upload any portrait + voice clip (or generate both locally via on-demand FLUX.2-klein-4B + Drama 3 voice rolling), auto-mint all 6 expressive voice registers from one seed clip, compile, and hot-register live with zero restarts.
- **Client SDKs & Reference Apps**:
  - **Web studio and call (`web/index.html`)** — make an avatar and call it from one page in the browser, no install.
  - **Embeddable Web SDK (`sdk/web/spark-live.js`)** — zero-dep `SparkLiveClient` + `<spark-live>` Web Component with TypeScript definitions.
  - **Python SDK (`sdk/python/sparklive/`)** — REST client + 10-line `@agent.on_turn` bidirectional bot connector.
  - **macOS SwiftUI Reference Client (`clients/mac-reference/`)** — lightweight floating PiP window with paired `0x03` 25 fps playback and `VoiceProcessingIO` hardware AEC.

## Verified Single-Box GB10 Performance

| Component (1× NVIDIA GB10 SM121, ~57 GiB Arena) | Measured Result | Notes |
|---|---|---|
| **Drama 3 Hybrid NVFP4** (`dense=NVFP4, tower=BF16`) | **`18.6 ms/f`** (`~383 ms / 960 ms` chunk) | Full 11–13.7 st prosody, rising questions, unvoiced whispers |
| **FlashHead 1.3B NVFP4 Video** | **`~400 ms / 24f`** (`~60 fps` burst) | 30L SM121 CUTLASS NVFP4 CUDA Graph, 0%-DiT wander idle |
| **Parakeet 0.6B STT + CPU Prosody** | **`106–144 ms`** for 9.7–10.6 s WAV | FastConformer TRT FP16 + overlapped CPU pitch/RMS/voicing |
| **SparkScore `d3-ultra` 27B NVFP4** | **`168–202 ms`** warm | Opportunistic voice tone & 3.5 s facial expression scoring |
| **Instant Avatar Switch** | **`~1.2–11 ms`** | Hot bank + voice ref swap, 0 weight reload |
| **Live 5-Sparkle Coexistence** | **`0` audio underruns** | Preemptive `PriorityGpuLock` protects Hard-RT A/V |

## Quick Start

### 1. Launch Engine + Gateway

```bash
# Inspect GPU profiles (single-box | presence | avatar-only)
./bin/sparklive profiles

# Launch via Docker Compose (presence profile for external bots)
./bin/sparklive up --profile presence --entity default

# Or run the gateway directly against a running Glitter instance on :8791
python3 gateway/webrtc_gateway.py --glitter-url http://127.0.0.1:8791 --port 8790
```

Open **`http://localhost:8790`** in your browser. On a new box it opens straight into giving your AI a face:

1. **Face**: describe a face, or drop a photo. Portraits are photorealistic unless you name a style.
2. **Voice**: pick one of three rolled voices, roll again in another style, or record your own.
3. **Mind**: the mind this face is for. Give it a name and a manner, and pick the brain behind it: a model on this box, any cloud model with your key, or an Enntity Runtime. The panel shows how long that model takes to say its first word.
4. **Meet**: the avatar is built, the engine films the core idle and gesture clips from the portrait (each plays as it lands), and the page becomes the call. Talk, or type. The ✦ button opens expression, motion clips, the mind and engine timings.

After that the first screen is "Who are you calling?". The microphone and camera need `https` or `localhost` in the browser; on a plain LAN address you can still type.

### 2. Connect Your Bot

```bash
# Connect Hermes / OpenClaw / Ollama / vLLM / any OpenAI-compatible server
./bin/sparklive bridge --kind openai --base-url http://127.0.0.1:11434/v1 --model qwen2.5:14b

# Connect your local Claude Code session (streaming + interruptible)
./bin/sparklive bridge --kind claude-code

# Connect your local Codex CLI
./bin/sparklive bridge --kind codex

# Connect a custom Python bot over /ws/agent
./bin/sparklive bridge --kind agent-ws
```

See [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md), [docs/AVATAR_STUDIO.md](docs/AVATAR_STUDIO.md), and [docs/API.md](docs/API.md) for full integration guides.

## Embed in Any Web App

```html
<script type="module" src="http://localhost:8790/sdk/web/spark-live.js"></script>
<spark-live url="http://localhost:8790" entity="nova" mic autoconnect></spark-live>
```

## Native macOS Reference Client

```bash
cd clients/mac-reference
swift run SparkLiveMac
```

## Repository Layout

- `gateway/webrtc_gateway.py` — Bidirectional WebRTC + paired `0x03` WebSocket media gateway.
- `bridge/` — Voice-Call Bridge (`call_session.py`, `embodiment.py`, `adapters.py`, optional ambient `mcp_server.py`).
- `studio/` — First-run Avatar Studio pack builder (`builder.py`, `api.py`).
- `sdk/web/` — Zero-dep browser SDK & `<spark-live>` Web Component (`spark-live.js`, `spark-live.d.ts`).
- `sdk/python/` — Python REST client & `@agent.on_turn` bidirectional WebSocket connector.
- `clients/mac-reference/` — SwiftUI macOS reference desktop client.
- `web/` — Built-in Call Stage, Avatar Studio, and Bot Connector web UI.
- `tools/` — Pack compilation (`compile_entity_pack.py`), 6-register voice minting (`mint_voice_registers.py`), wander-bank encoding (`build_wander_bank.py`), optional LoRA training (`train_entity_lora.py`), and TRT engine export (`export_trt_engines.py`).
- `deploy/` — `Dockerfile.glitter`, `Dockerfile.gateway`, and `docker-compose.yml`.

Engine & Sparkle C++/CUDA sources live in [`Enntity/glitter`](https://github.com/Enntity/glitter).
