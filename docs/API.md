<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkLive HTTP, WebRTC & WebSocket API Reference

Gateway default port: **`:8790`** (proxies engine endpoints to Glitter on **`:8791`**).

## Health & Discovery
- `GET /health` — Combined engine + gateway status (`entity`, `available_entities`, `capabilities`, `webrtc_peers`, `ws_viewers`, `overlay`, `portraits`).
- `GET /v1/live/entities` — Loaded avatars and active entity.
- `GET /v1/models` — Loaded Glitter Sparkle models.
- `GET /v1/sparkles` — Inspect loaded Sparkles; `POST /v1/sparkles/load` & `POST /v1/sparkles/unload` for on-demand Sparkles (`flux2`, `wan_motion`).

## Real-Time Media Streams
- `POST /offer` — Bidirectional WebRTC SDP offer/answer (downlink H.264 video + Opus audio; optional uplink Opus mic automatically resampled to 16 kHz PCM into the Voice-Call Bridge with native browser AEC).
- `GET /ws/stream?entity=<slug>&pcm_rate=44100&paired=1` — Atomic paired `0x03` binary frames (`[0x03:u8][seq:u32 LE][flags:u8][pcm_len:u32 LE][pcm44_int16][jpeg]`), 25 fps sample-locked.

## Live Avatar Control
- `POST /v1/live/speak` — Queue expressive speech + synchronized 25 fps video:
  `{ "entity", "voice_register", "text", "mood", "queue", "reset_conversation", "continue_conversation", "temperature", "top_p", "top_k", "tower_temperature", "tower_top_p", "cfg_gamma" }`
- `POST /v1/live/direct` — Set facial mood and/or trigger gesture (`{ "mood", "gesture", "source" }`).
- `POST /v1/live/barge_in` — Immediately abort current speech and flush media queues (<30 ms).
- `POST /v1/live/switch` — Hot-switch active avatar (`{ "entity", "mood" }`).
- `POST /v1/live/mode` — Switch between `"voice_and_video"` and `"voice_only"`.
- `POST /v1/live/play_pcm` — Drive FlashHead lip-sync directly from external PCM audio.
- `POST /v1/live/overlay` & `POST /v1/live/overlay/clear` — Smooth crossfade image overlays over the video feed.
- `GET /v1/live/snapshot` — Grab the latest live avatar video frame (JSON base64 or `format=jpeg`).
- `POST /v1/live/register_entity` & `POST /v1/live/warm_voice_registers` — Hot-register new avatars and warm Drama 3 voice-register KV caches with zero restart.

## Speech, Prosody, Vision & LLM
- `POST /v1/audio/transcriptions` — Parakeet 0.6B STT (raw WAV or OpenAI multipart); returns `text`, timings, AND zero-latency CPU `prosody` (`rms_db`, `peak_db`, `dynamic_range_db`, `brightness_db`, `f0_median_hz`, `f0_range_st`, `f0_end_rise_st`, `voicing_pct`, `speech_ratio`, `active_secs`, `words_per_sec`).
- `POST /v1/audio/speech` — OpenAI-compatible 44.1 kHz WAV/PCM Drama 3 TTS.
- `POST /v1/systemone` — SparkScore typed multi-question text/vision scoring (`priority: "opportunistic" | "pause"`).
- `POST /v1/chat/completions` — Local Glitter LLM SSE endpoint (when running `single-box` profile).
- `POST /v1/embeddings` — Local Qwen3-Embedding endpoint.

## Voice-Call Bridge & External Bots
- `GET /v1/bridge/config` & `POST /v1/bridge/config` — Inspect or switch external bot backend (`local-glitter`, `openai`, `anthropic`, `claude-code`, `codex`, `agent-ws`, `echo`).
- `POST /v1/bridge/turn` — Run one text or WAV turn through the configured external bot + Embodiment layer.
- `GET /ws/call` — Interactive client WebSocket (send binary 16 kHz PCM mic frames, `user.text`, `user.barge_in`, `camera.frame`; receive `user.transcript`, `assistant.text_delta`, `assistant.speak_segment`, `assistant.turn_end`, `vision.percept`, `vision.mirror`).
- `GET /ws/agent` — Thin bidirectional WebSocket for external bot daemons (`user.speech_start`, `user.turn` ↔ `assistant.text_delta`, `assistant.direct`, `assistant.overlay`, `assistant.turn_end`).

## Avatar Studio
- `GET /studio` — Browser Avatar Studio UI.
- `GET /v1/studio/avatars` — List local studio & compiled avatars.
- `POST /v1/studio/generate-portrait` — On-demand FLUX.2 portrait generation.
- `POST /v1/studio/roll-voice` — Drama 3 synthetic voice seed generation.
- `POST /v1/studio/build` — Build, compile, mint 6 voice registers, and hot-register a new avatar.
- `POST /v1/studio/mint-voices` — Mint 6 expressive registers for an existing avatar.

## Browser Note (LAN Mic & Camera)
Browsers allow `getUserMedia` (mic/camera) on `http://localhost` or over **HTTPS**. On a LAN, expose `:8790` via `tailscale serve 8790` or a local reverse proxy with TLS (or use `clients/mac-reference` directly over LAN HTTP/WS).
