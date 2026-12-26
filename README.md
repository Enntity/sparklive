<!-- SPDX-License-Identifier: Apache-2.0 -->
<p align="center"><img src="docs/assets/banner.gif" alt="SparkLive: live AI avatars with voice and 25 fps video on one NVIDIA DGX Spark." width="100%"></p>

# SparkLive

**Live AI avatars on one NVIDIA DGX Spark (GB10 / SM121): a face that speaks with 25 fps lip-synced video and an expressive voice, listens, and can be interrupted. Everything runs on the box, on the [Glitter](https://github.com/Enntity/glitter) engine.**

SparkLive gives any AI a face and a voice you can call from a browser. Make an avatar in the web studio (a face, a voice, a mind), then talk to it. The mind is your choice: a model on the box, any cloud model with your key, your own agent, or an Enntity Runtime entity.

## Try Mira with Runtime Lite

[Download the complete Linux ARM64 preview](https://github.com/Enntity/sparklive/releases/download/v0.5.0-rc.1/sparklive-mira-0.5.0-rc.1-linux-arm64.tar.gz) · [Setup and conversation prompts](docs/MIRA_DEMO.md) · [Standalone Lite](https://github.com/Enntity/enntity-runtime-lite/releases/tag/v0.4.1)

Talk to Mira while she makes a poster. Ask her to change one detail, then have her use Python to sample the colors. This research preview ships with the matching native Glitter build, a calibrated Mira pack and Runtime Lite 0.4.1. Five model packs download separately (about 81 GB). It targets a 128 GB RTX Spark with a 96 GiB GPU allocation. Use the release archive for this call. The standard Compose profiles below have different dependencies.

Current source builds require [registered runtime calls](docs/REGISTERED_CALLS.md). The preview archive above includes its original matching runtime.

## What you get

- **Engine ([Glitter](https://github.com/Enntity/glitter), `:8791`)**: one process holds every model.
  - **Voice**: Drama 3, 44.1 kHz, six voice registers per avatar (`warm`, `curious`, `playful`, `excited`, `soft`, `thoughtful`) and inline cues such as `[laughs]` and `[whispering]`.
  - **Video**: FlashHead 1.3B at 25 fps, lip-synced to the voice. At rest the avatar plays short filmed clips of itself, never a held photograph.
  - **Ears**: Parakeet 0.6B speech recognition, with pitch, loudness and pace measured on the CPU alongside it.
  - **Delivery** uses Q4 Bank 2 for mood and energy on the local Qwen4 profiles. Runtime Lite streams the model's words directly. If the autonomic decision arrives late, the staged voice stays unchanged. The bridge still accepts explicit cues from connected bots.
  - **Avatar building**: LTX-2.5 films each new avatar's idle and gesture clips, and Qwen-Image draws portraits. Both load when needed and unload afterwards.
- **Gateway (`gateway/webrtc_gateway.py`, `:8790`)**: WebRTC to the browser (H.264 and Opus down, microphone up on one connection, so the browser's echo cancellation works) and paired audio+video WebSocket frames for native apps.
- **Voice-Call Bridge (`bridge/`)**: turn-taking, barge-in, sentence-by-sentence speech, and the choice of voice register and expression for each line, so any streaming text model can hold a spoken conversation.
- **A mind per avatar (`bridge/minds.py`, `/v1/mind/*`)**: each avatar has a name, a short description of who they are, and a brain.
  - **Direct model**: one streaming call per turn. Pick a provider (Anthropic, OpenAI, Google Gemini, Groq, OpenRouter, DeepSeek, Ollama, any OpenAI-compatible endpoint, or the model on this Spark), add your key, choose a model. The avatar knows its name and manner and holds a conversation, and that is all it is.
  - **Runtime Lite** runs a local agent for the duration of a call. The [Mira demo](docs/MIRA_DEMO.md) includes it with optional Docker project tools and explicit saved notes.
  - **Enntity Runtime**: hands the turn to a connected Enntity Runtime entity, which brings its own identity, memory and body language. SparkLive gives it the face and voice. The runtime is not public yet.
  - **Your own agent**: choose Claude Code or Codex in the same list. The panel shows the one command to run where that agent is signed in, and turns green when it has attached and answered. Any other program can speak over the agent WebSocket (`/ws/agent`). See [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md).
- **The canvas**: a second feed beside the avatar's picture, which the avatar controls by itself: notes, drawings, pages, pictures, clips, documents and links, next to it, on the whole stage, or in its own video. One standard for every mind and client: [docs/CANVAS.md](docs/CANVAS.md).
- **Avatar Studio (`studio/`, in the web page)**: Face, Voice, Mind, Meet. Studio auditions expressive voices on fresh lines by default. See the [Studio guide](docs/AVATAR_STUDIO.md) or [download the Tier 2 example pack](examples/studio-pack/).
- **Clients**: the web page (`web/index.html`), a web SDK with a `<spark-live>` element (`sdk/web/`), a Python SDK (`sdk/python/`), and a macOS reference client in SwiftUI (`clients/mac-reference/`).

## Before you start

This is SparkLive 0.5.0-rc.1. The web studio and the one-command install arrived in 0.4.0, so it is young software: read this first.

- **Hardware**: one NVIDIA DGX Spark (GB10, 128 GB unified memory), with Docker and the NVIDIA container runtime. The default profile holds about 43 GiB of GPU memory at rest and 61 GiB at its peak while an avatar is being built; the [profiles](#profiles) table has the others, including one sized for a 64 GB box.
- **Models install as packs, each under its own license.** `./bin/sparklive install` fetches every model a profile needs from Hugging Face, checks each file against its checksum, and adds a starter avatar. See [Models and licenses](#models-and-licenses) for what each allows: the video pack and the portrait pack are for research use only.
- **No access control.** The gateway and the engine have no authentication and listen on every network interface. Anyone who can reach ports `8790`, `8443` and `8791` can call your avatars, make and change them, and spend the API keys you saved. Keep the box on a network you trust, or put your own authenticated proxy in front.
- **Keys** you save in the studio are stored on the box in the state folder, in a file only its owner can read. They are never sent back to the browser.

## Quick start

```bash
git clone https://github.com/Enntity/sparklive.git && cd sparklive

# 1. Build the two images on the Spark: the engine (from Enntity/glitter main) and the gateway
docker build -f deploy/Dockerfile.glitter -t sparklive-glitter:sm121 deploy
docker build -f deploy/Dockerfile.gateway -t sparklive-gateway:latest .

# 2. Settings. Nothing needs editing: model packs, assets and state go in folders under deploy/,
#    and the page is also served over HTTPS on port 8443
cp deploy/.env.example deploy/.env

# 3. Fetch the model packs (about 77 GB for the default profile) and Mira, the starter avatar
./bin/sparklive install

# 4. Start the engine and the gateway
./bin/sparklive profiles              # what each profile loads and what it fits on
./bin/sparklive up
./bin/sparklive status
```

`up` prints where to go next. On the Spark itself open **`http://localhost:8790`**; from another computer open **`https://<your-spark>:8443`** (see [Talking from another computer](#talking-from-another-computer)).

The first screen is "Who are you calling?", with Mira, the starter avatar, already there. On the default `presence` profile (and `single-box`, `rtx-96g`, `rtx-64g`), Qwen4-35B-A3B runs on the box for both conversation and Bank-2 autonomic reactions, so she answers with no API key; you can still click her to swap to Claude, OpenAI, or an Enntity Runtime. On `compact` and `rtx-32g` she is marked "Needs a mind" until you pick a provider. Making your own avatar is four steps:

1. **Face**: describe a person, a creature or a cartoon in your own words, or drop a photo.
2. **Voice**: pick one of three voices rolled to suit the face, roll again in another style, or record your own by reading a line aloud. Only record a voice that is yours, or that you have consent to use.
3. **Mind**: a name, a manner, and the brain behind it. The panel shows how long the model takes to say its first word.
4. **Meet**: the avatar is built, the engine films its idle and gesture clips from the portrait (each plays as it lands), and the page becomes the call. Talk, or type.

A fresh build takes about 7 minutes on our test box, most of it filming.

During a call, the ✦ button opens a drawer with four tabs. **Express** sets the mood and plays gestures. **Motion** lists the avatar's clips: play one, delete one, or film one again from a sentence of your own. **Mind** changes the brain behind the face, and **Engine** shows what the box is doing. An avatar you made can be deleted from the first screen; the page asks first.

### Talking from another computer

Browsers give a page the microphone and camera only over `https` or on `localhost`. A Spark usually has no screen of its own, so there are two ways to talk from your laptop. Without either you can still type to an avatar, and the page says so.

- **HTTPS, on by default.** With `SPARKLIVE_HTTPS_PORT=8443` in `deploy/.env` (the example file sets it), the gateway also serves `https://<your-spark>:8443`, with a certificate it makes itself the first time it starts. The certificate is self-signed, so the browser shows a warning once: choose to continue. To use a certificate of your own, put `cert.pem` and `key.pem` in the state folder's `tls/` and restart the gateway; to have a new one made (the name of the box changed, or it ran out after two years), delete both. Leave the setting empty to turn HTTPS off.
- **An SSH tunnel.** Run `ssh -N -L 8790:localhost:8790 you@<your-spark>` on the laptop and open `http://localhost:8790` there. The page travels through the tunnel; video and audio still go straight to the Spark, so the laptop must be able to reach it on the network.

Port `8790` stays plain HTTP for the box itself, native apps and the command line.

### Profiles

`install` and `up` take `--profile`. Every profile except `avatar-only` includes avatar building: the motion and portrait models are installed too, load when the studio asks for them, and unload afterwards. On `rtx-96g` they stay loaded, which is what lets a call film a new gesture while you wait.

| Profile | What runs on the box | Mind | Download | GPU memory, at rest / building an avatar |
|---|---|---|---|---|
| `presence` (default) | Voice, video, ears, Qwen4-35B-A3B (Bank-2 `/v1/systemone` autonomic + local mind), on-demand Image 2.1 & LTX 2.5 | On the box, or connect a cloud model / Enntity Runtime | 104 GB | ~67 / ~81 GiB |
| `compact` | Voice, video, ears, on-demand Image 2.1 & LTX 2.5 | Off the box | 60 GB | 26 / 43 GiB |
| `single-box` | Everything in `presence`, plus `qwen3-embedding-4b` (128 GB DGX Spark, zero tradeoffs) | On the box ("This Spark" in the Mind panel), or any of the others | 107 GB | ~75 / ~88 GiB |
| `rtx-96g` | Voice, video, ears, Qwen4-35B-A3B (resident PLE + Bank-2 `/v1/systemone`), Image 2.1 & LTX 2.5 all loaded, for new gestures and scenes in seconds; on-demand embeddings (128 GB RTX Spark / 96 GiB GPU max) | On the box | 107 GB | ~92 / ~92 GiB |
| `rtx-64g` | Voice, video, ears, Qwen4-35B-A3B (parallel mmap PLE + Bank-2 `/v1/systemone`), on-demand Image 2.1 (64 GB RTX Spark; drops LTX 2.5) | On the box | 76 GB | ~48–52 / ~54–58 GiB |
| `rtx-32g` | Voice, video, ears, HybridFastVAD, on-demand Image 2.1 (32 GB RTX Spark; offloads mind & drops LTX 2.5) | Off the box (or smaller local model) | 35 GB | ~23 / ~29 GiB |
| `avatar-only` | Voice and video, for avatars you bring yourself | Yours, over the API | 22 GB | 25 GiB (builds no avatars) |

Measured on a 128 GB DGX Spark. `single-box` needs one; it also reaches 97 GiB for a minute as it loads. `compact` and `avatar-only` are sized for a 64 GB box, but we have only run them on a Spark, and the packs' TensorRT engines are built for the Spark's GB10 with TensorRT 10.13: another GPU needs them rebuilt.

Changing profile later is `install --profile <name>` again: packs already on disk are checked, not fetched twice. `--no-starter` leaves Mira out.

### Updating

```bash
git pull
docker build --no-cache -f deploy/Dockerfile.glitter -t sparklive-glitter:sm121 deploy
docker build -f deploy/Dockerfile.gateway -t sparklive-gateway:latest .
./bin/sparklive install --no-starter
./bin/sparklive up
```

`--no-cache` makes the engine image fetch the current engine. `install` checks the packs already on disk and fetches only what changed, and `--no-starter` leaves the Mira you have alone. Your avatars, minds and keys are kept; the engine restarts, so calls in progress end.

To take a newer Mira instead, leave `--no-starter` off. The engine reads each avatar from its own copy of her files: if nobody changed Mira on this box, that copy is replaced with the new one, and if somebody did (a new voice, a filmed clip) it is kept, so there `--no-starter` is the right choice. A box that has only ever run 0.4.2 or earlier kept no note of the Mira it was given: there, update as above first, open the page once, then run `./bin/sparklive install` and reload the page.

## Models and licenses

SparkLive's code is Apache-2.0. The models are not ours, and each pack carries its upstream license, which `install` prints and saves beside the files.

| Pack | Model | License | In short |
|---|---|---|---|
| `drama3-nvfp4` (voice) | Fish Audio Drama 3 | Fish Audio Community License 1.0 | Free for research and non-commercial use. Commercial use only while annual revenue is under USD 500,000. No hosted text-to-speech service. Do not imitate a real person's voice without their consent. |
| `flashhead-nvfp4` (video) | SoulX-FlashHead 1.3B Lite | Apache-2.0, except the video decoder and encoders: LTX Video 0.9 RAIL-M | **Research use only.** The decoder and encoders come from Lightricks' LTX-Video 0.9, which allows academic and research purposes only. Ask Lightricks before any commercial use. |
| `parakeet-0.6b` (ears) | NVIDIA Parakeet unified English 0.6B | NVIDIA Open Model License | Commercial use allowed. |
| `sparkscore-d3` (scorer) | vLLM Semantic Router d3-ultra | Apache-2.0 | Commercial use allowed. |
| `ltx25-22b-nvfp4` (avatar motion) | Lightricks LTX-2.5, with a Gemma-4-12B prompt encoder | LTX-2.x Community License; Gemma under Apache-2.0 | Free for research, and for commercial use while annual revenue is under USD 10,000,000. Above that, a paid license from Lightricks. |
| `qwen-image-2.1-turbo-nvfp4` (portraits) | Qwen-Image 2.1 Turbo | Qwen Research License | **Research and evaluation only.** No commercial use without a license from Alibaba Cloud. You can skip it by uploading a photo instead of describing a face. |
| `qwen4-35b-a3b` (mind + Bank-2 `/v1/systemone`) | Qwen4-35B-A3B, with a RadixArk DFlash2 drafter | Apache-2.0 | Commercial use allowed. |
| `qwen3-embedding-4b` (`single-box` / `rtx-96g`) | Qwen3-Embedding-4B | Apache-2.0 | Commercial use allowed. |
| `mira-avatar` (starter avatar) | Made by us with the models above | CC BY 4.0 | Use, change and share with credit to Enntity. Not a real person: face, motion and voice are all generated. |

This table is a summary, not legal advice; the license text in each pack governs. Built with Fish Audio. Built with Qwen.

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

Guides: [docs/CONNECTING_BOTS.md](docs/CONNECTING_BOTS.md), [docs/AVATAR_STUDIO.md](docs/AVATAR_STUDIO.md), [docs/CANVAS.md](docs/CANVAS.md), [docs/API.md](docs/API.md).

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
python3 -m venv .venv && .venv/bin/pip install aiohttp 'aiortc>=1.17,<1.19' 'av>=19.1' pillow numpy opencv-python-headless pytest
.venv/bin/python -m pytest tests -q
```

The tests run without a GPU or an engine. To change the cards above, edit `docs/assets/cards.html` and run `python3 docs/assets/render_cards.py`.

## Repository layout

- `gateway/webrtc_gateway.py`: the WebRTC and WebSocket media gateway, which also serves the web page and the studio and mind APIs.
- `bridge/`: the Voice-Call Bridge (`call_session.py`, `embodiment.py`, `adapters.py`), per-avatar minds (`minds.py`), and an optional MCP server for desk presence (`mcp_server.py`).
- `studio/`: the avatar builder (`builder.py`, `api.py`) and the clips an avatar is filmed with (`motions.py`).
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
