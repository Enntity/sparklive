<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.gif" alt="SparkLive: live AI avatars with voice and 25 fps video on one NVIDIA DGX Spark." width="100%"></p>

# SparkLive

**Live AI avatars on one NVIDIA DGX Spark (GB10 / SM121): a face that speaks with 25 fps lip-synced video and an expressive voice, listens, and can be interrupted. Everything runs on the box, on the [Glitter](https://github.com/Enntity/glitter) engine.**

SparkLive gives any AI a face and a voice you can call from a browser. Make an avatar in the web studio (a face, a voice, a mind), then talk to it. The mind is your choice: a model on the box, any cloud model with your key, your own agent, or an Enntity Runtime entity.

## What you get

- **Engine ([Glitter](https://github.com/Enntity/glitter), `:8791`)**: one process holds every model.
  - **Voice**: Drama 3, 44.1 kHz, six voice registers per avatar (`warm`, `curious`, `playful`, `excited`, `soft`, `thoughtful`) and inline cues such as `[laughs]` and `[whispering]`.
  - **Video**: FlashHead 1.3B at 25 fps, lip-synced to the voice. At rest the avatar plays short filmed clips of itself, never a held photograph.
  - **Ears**: Parakeet 0.6B speech recognition, with pitch, loudness and pace measured on the CPU alongside it.
  - **Scorer (optional)**: SparkScore reads the mood and energy of a turn, which paces how lively the avatar is.
  - **Avatar building**: LTX-2.5 films each new avatar's idle and gesture clips, and Qwen-Image draws portraits. Both load when needed and unload afterwards.
- **Gateway (`gateway/webrtc_gateway.py`, `:8790`)**: WebRTC to the browser (H.264 and Opus down, microphone up on one connection, so the browser's echo cancellation works) and paired audio+video WebSocket frames for native apps.
- **Voice-Call Bridge (`bridge/`)**: turn-taking, barge-in, sentence-by-sentence speech, and the choice of voice register and expression for each line, so any streaming text model can hold a spoken conversation.
- **A mind per avatar (`bridge/minds.py`, `/v1/mind/*`)**: each avatar has a name, a short description of who they are, and a brain.
  - **Direct model**: one streaming call per turn. Pick a provider (Anthropic, OpenAI, Google Gemini, Groq, OpenRouter, DeepSeek, Ollama, any OpenAI-compatible endpoint, or the model on this Spark), add your key, choose a model. The avatar knows its name and manner and holds a conversation, and that is all it is.
  - **Enntity Runtime**: hands the turn to a connected Enntity Runtime entity, which brings its own identity, memory and body language. SparkLive gives it the face and voice. The runtime is not public yet.
  - **Your own agent**: OpenAI-compatible and Anthropic streaming, Claude Code, Codex, or any program over the agent WebSocket (`/ws/agent`). See [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md).
- **Avatar Studio (`studio/`, in the web page)**: Face, Voice, Mind, Meet. See [docs/AVATAR_STUDIO.md](docs/AVATAR_STUDIO.md).
- **Clients**: the web page (`web/index.html`), a web SDK with a `<spark-live>` element (`sdk/web/`), a Python SDK (`sdk/python/`), and a macOS reference client in SwiftUI (`clients/mac-reference/`).

## Before you start

SparkLive is working software that is still rough to install. Read this first.

- **Hardware**: one NVIDIA DGX Spark (GB10, 128 GB unified memory), with Docker and the NVIDIA container runtime. Our studio test box holds about 60 GiB of GPU memory at rest (voice, video, ears, scorer and the LTX prompt encoder). LTX-2.5 and Qwen-Image are loaded on top of that while an avatar is being built.
- **Models are not included.** No weights are published with this repository and there is no one-command installer yet. You build each model pack from its upstream weights: `tools/make_sparkle_packs.py` and `tools/export_trt_engines.py` here cover voice and video, and Glitter's `tools/pack_*.py` cover the others. Each model carries its own license; check them before you use or redistribute a pack.
- **No access control.** The gateway and the engine have no authentication and listen on every network interface. Anyone who can reach ports `8790` and `8791` can call your avatars, make and change them, and spend the API keys you saved. Keep the box on a network you trust, or put your own authenticated proxy in front.
- **Keys** you save in the studio are stored on the box in the state folder, in a file only its owner can read. They are never sent back to the browser.

## Quick start

```bash
git clone https://github.com/Enntity/sparklive.git && cd sparklive

# 1. Build the two images on the Spark: the engine (from Enntity/glitter main) and the gateway
docker build -f deploy/Dockerfile.glitter -t sparklive-glitter:sm121 deploy
docker build -f deploy/Dockerfile.gateway -t sparklive-gateway:latest .

# 2. Tell the stack where your model packs, assets and state live
cp deploy/.env.example deploy/.env    # then set the three directories

# 3. Start the engine and the gateway
./bin/sparklive profiles              # what each profile loads, and how much memory it needs
./bin/sparklive up --profile presence
./bin/sparklive status
```

Open **`http://localhost:8790`**. On a box with no avatars the page opens straight into making one:

1. **Face**: describe a face, or drop a photo. Portraits are photorealistic unless you name a style.
2. **Voice**: pick one of three voices rolled to suit the face, roll again in another style, or record your own.
3. **Mind**: a name, a manner, and the brain behind it. The panel shows how long the model takes to say its first word.
4. **Meet**: the avatar is built, the engine films its idle and gesture clips from the portrait (each plays as it lands), and the page becomes the call. Talk, or type.

A fresh build takes about 7 minutes on our test box, most of it filming. After that the first screen is "Who are you calling?". The microphone and camera need `https` or `localhost` in the browser; on a plain LAN address you can still type.

Profiles are `single-box` (everything, including a local language model), `presence` (voice, video, ears and scorer, for a mind that lives elsewhere) and `avatar-only` (voice and video). Building avatars in the studio also needs the LTX-2.5, LTX prompt encoder and Qwen-Image packs in the bundle, and the clip encoder from `tools/export_trt_engines.py --only vae_enc33`.

## Connect your own bot

Instead of a per-avatar mind, the whole bridge can be pointed at one bot:

```bash
# Any OpenAI-compatible server (Ollama, vLLM, LiteLLM, Hermes, OpenClaw)
./bin/sparklive bridge --kind openai --base-url http://127.0.0.1:11434/v1 --model qwen2.5:14b

# A local Claude Code or Codex session
./bin/sparklive bridge --kind claude-code
./bin/sparklive bridge --kind codex

# Your own program over /ws/agent
./bin/sparklive bridge --kind agent-ws
```

Guides: [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md), [docs/AVATAR_STUDIO.md](docs/AVATAR_STUDIO.md), [docs/API.md](docs/API.md).

## Embed in a web page

```html
<script type="module" src="http://localhost:8790/sdk/web/spark-live.js"></script>
<spark-live url="http://localhost:8790" entity="nova" mic autoconnect></spark-live>
```

## macOS reference client

```bash
cd clients/mac-reference
swift run SparkLiveMac
```

## Measured on one DGX Spark

From the receipts in [`results/`](results/) (GB10, 1 December 2026, the `single-box` profile with six models loaded unless noted).

| What | Measured | Notes |
|---|---|---|
| **Voice** (Drama 3 NVFP4) | **12.5 ms per frame**, 3.7× real time | A new line starts in 72 ms with the avatar's voice cached (1,055 ms cold) |
| **Video** (FlashHead 1.3B NVFP4) | **424 ms per 24-frame chunk** (0.96 s of video) | 285 ms for the four diffusion steps, 139 ms to decode |
| **Speech recognition** (Parakeet 0.6B) | **39 ms** for 1 s of speech, **60 ms** for 1.7 s | Over HTTP, warm |
| **Scorer** (SparkScore `d3-ultra`) | **173–179 ms** | Three questions in one pass (`presence` receipt) |
| **Switching avatars** | **1.1 ms** to a loaded avatar, 129 ms back | No weights reloaded (`presence` receipt) |
| **Audio underruns** | **0** | 61 samples of live voice and video with a language model answering at the same time |
| **Memory** | **55.6 GiB** of weights, loaded in 152 s | Six models in one process |
| **A spoken turn, local mind** | first token **585 ms**, speech **1.5 s**, first paired audio+video **3.0 s** | Through an Enntity Runtime entity with 20K tokens of context |

## Develop

```bash
python3 -m venv .venv && .venv/bin/pip install aiohttp aiortc av pillow numpy pytest
.venv/bin/python -m pytest tests -q
```

The tests run without a GPU or an engine. To change the cards above, edit `docs/assets/cards.html` and run `python3 docs/assets/render_cards.py`.

## Repository layout

- `gateway/webrtc_gateway.py`: the WebRTC and WebSocket media gateway, which also serves the web page and the studio and mind APIs.
- `bridge/`: the Voice-Call Bridge (`call_session.py`, `embodiment.py`, `adapters.py`), per-avatar minds (`minds.py`), and an optional MCP server for desk presence (`mcp_server.py`).
- `studio/`: the avatar builder (`builder.py`, `api.py`).
- `web/`: the page, which is studio and call in one.
- `sdk/web/`, `sdk/python/`: client SDKs.
- `clients/mac-reference/`: the SwiftUI macOS client.
- `tools/`: pack compilation, voice register minting, TensorRT engine export, and optional per-avatar LoRA training.
- `deploy/`: `Dockerfile.glitter`, `Dockerfile.gateway`, `docker-compose.yml`, `.env.example`.
- `results/`: benchmark receipts.
- `docs/assets/`: the banner and social card, and the page that renders them.

The engine and its model plugins (C++ and CUDA) live in [`Enntity/glitter`](https://github.com/Enntity/glitter).

## License

Apache License 2.0 ([LICENSE](LICENSE)). Copyright 2026 Enntity Labs. The models SparkLive runs are licensed separately by their authors.
