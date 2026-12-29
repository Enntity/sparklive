<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkLive HTTP, WebRTC & WebSocket API Reference

Gateway default port: **`:8790`** (proxies engine endpoints to Glitter on **`:8791`**).

## Health & Discovery
- `GET /health` — Combined engine + gateway status (`entity`, `available_entities`, `capabilities`, `webrtc_peers`, `ws_viewers`, `overlay`, `portraits`).
- `GET /v1/live/entities` — Loaded avatars and active entity.
- `GET /v1/models` — Loaded Glitter Sparkle models.
- `GET /v1/sparkles` — Inspect loaded Sparkles; `POST /v1/sparkles/load` & `POST /v1/sparkles/unload` for on-demand Sparkles (`ltx25`, `qwen_image`, `flux2`, `wan_motion`).

## Real-Time Media Streams
- `POST /offer` — Bidirectional WebRTC SDP offer/answer (downlink H.264 video + Opus audio; optional uplink Opus mic automatically resampled to 16 kHz PCM into the Voice-Call Bridge with native browser AEC).
- `GET /ws/stream?entity=<slug>&pcm_rate=44100&paired=1` — Atomic paired `0x03` binary frames (`[0x03:u8][seq:u32 LE][flags:u8][pcm_len:u32 LE][pcm44_int16][jpeg]`), 25 fps sample-locked.
  - A receiver that schedules video on the PCM playback clock may append `&ahead=1` to accept up to five already-rendered speaking pairs early. The sequence and sample rate stay the same. Initial speech can leave as soon as the first pair is ready. Idle output, active overlays, mixed audiences and WebRTC keep steady pacing.
  - With `&ahead=2` the voice of each block comes before its pictures, in a `0x04` frame laid out like `0x03` without a JPEG and with the block's number in place of `seq`. Play it on from what is already playing. A `0x03` pair whose flags hold `2` belongs to such a block, whose number modulo 64 is `flags >> 2`: show it when that part of the voice plays, and do not play its PCM. `{"type": "stream.level", "level": 0.3}` asks for a softer voice, `{"type":"stream.flush"}` for silence.
  - This option also accepts an ordered `{"type":"stream.flush"}` text message. Stop queued audio and clear decoded and outstanding video on receipt. The web SDK handles this automatically. Use `pairedAhead: false` in the client options to request the original pacing. Older servers ignore the query option.
  - For each speech run, compare each arrival time to the first pair plus 40 ms per subsequent frame. Bursts can produce longer inter-packet gaps while every pair still arrives before its deadline.

### 1024 × 1024 output

The gateway requests 2× output by default from a CUDA build of Glitter with live detail support. Set `SPARKLIVE_GLITTER_SCALE=1` on the gateway and restart it to use native 512 × 512 output. An older or CPU-only engine continues at 512. This applies to every avatar on that gateway. No avatar has to be rebuilt.

With the `upscale` pack, which every published bundle has, a small network enlarges each picture in about a millisecond. Without it Glitter applies a spatial luminance filter and cubic reconstruction before encoding. It preserves the native frames used for motion, the 25 fps clock and all audio samples. The gateway can start playing a long speech block after three frames arrive. The local uncompressed RGB path moves 75 MiB/s instead of 18.75 MiB/s per active stream. On a busy machine, check encoder CPU use and dropped frames with the expected viewer count.

During a call, check `GET /health` → `live_detail.side` and the received video width. The cumulative `kernel_ms` and `engine_ms` cover only `profiled_frames` (the head of progressive blocks, all frames for other enlarged blocks). The latter includes GPU scheduling and transfers. `read_ms` measures time awaiting packet data at the gateway. These counters do not measure browser playout.

### WebRTC timing

The gateway limits the difference between queued audio and video to one 40 ms frame. On hosts with a raw media clock, paired RTCP sender reports use that same clock. This keeps wall-clock corrections from changing how the receiver synchronizes the tracks. The adapter is local to each pair of senders. It uses aiortc's internal sender report hook (tested with 1.17.2) and falls back to standard RTCP when that hook or the report ID field is absent. Recheck decoded sync when upgrading aiortc. A stable frame rate alone cannot reveal skew.

### Speakerphone audio

The browser stage requests mono audio with echo cancellation and noise suppression. It leaves automatic gain off to avoid amplifying speaker spill. Custom clients can set `new SparkLiveClient({ autoGainControl: false })`. The SDK keeps the previous default of `true` for existing integrations.

The gateway compares incoming speech with the last second of outgoing sound before turn detection. Matching frames become silence of the same length. No recording is written. This works with WebRTC and paired WebSocket media. `GET /health` reports `echo_guard` and the cumulative `echo_suppressed_frames_total` in 20 ms frames. Set `SPARKLIVE_ECHO_GUARD=0` to disable the check. For hybrid VAD, `SPARKLIVE_BARGE_IN_RMS_RATIO` multiplies the speech threshold during playback only. The default is 2, which suits a laptop speakerphone. Try 1.35 with a headset if quiet interruptions get missed.

Check `webrtc_enabled` before diagnosing network problems. Setting `SPARKLIVE_ENABLE_WEBRTC=0` or missing WebRTC dependencies disables the offer endpoint. An established peer increments `webrtc_peers` while a paired viewer increments `ws_viewers`. Even with WebRTC media, a tool-enabled session uses its authenticated call socket for microphone input, so a control WebSocket alone does not indicate fallback.

## Live Avatar Control
- `POST /v1/live/speak` — Queue expressive speech + synchronized 25 fps video:
  `{ "entity", "voice_register", "text", "mood", "queue", "reset_conversation", "continue_conversation", "temperature", "top_p", "top_k", "tower_temperature", "tower_top_p", "cfg_gamma" }`
- `POST /v1/live/direct` — Set facial mood and/or trigger gesture (`{ "mood", "gesture", "description", "source" }`), or say how lively the moment is (`{ "energy": 0..1 }`, 0.5 when never set): an avatar at rest plays accents up to 2.5 times sooner when it is lively and as much later when it is quiet. The reply reports it as `direction.energy`, and `/v1/live/speak` as `director.energy`. `{ "drop": "lookup-phone" }` takes back a gesture that was asked for and has not begun yet. A gesture that is playing, or was up to 8 seconds ago, is not played again unless `"asked": true` says that somebody wants it. A gesture the avatar does not have is filmed from its `description` and plays when it is ready, about 6 to 9 seconds later. The call socket reports it as `call.gesture` with `stage` `learning`, then `ready` or `failed`. See [Learned gestures](AVATAR_STUDIO.md#learned-gestures).
- `POST /v1/live/barge_in` — Immediately abort current speech (<30 ms). In the studio, the picture continues from the last frame shown. Other renderers flush their media queues.
- `POST /v1/live/switch` — Hot-switch active avatar (`{ "entity", "mood" }`). If the engine has restarted and forgotten an avatar this studio built, the gateway registers it again and the switch succeeds.
- `POST /v1/live/mode` — Switch between `"voice_and_video"` and `"voice_only"`.
- `POST /v1/live/play_pcm` — Drive FlashHead lip-sync directly from external PCM audio.
- `POST /v1/live/canvas` — Show something beside the avatar or in its picture, change it or take it away, with a command of [the canvas standard](CANVAS.md). `400` says what is wrong with one. `GET /v1/live/canvas` says what is up.
- `POST /v1/live/overlay` & `POST /v1/live/overlay/clear` — Smooth crossfade image overlays over the video feed.
- `GET /v1/live/snapshot` — Grab the latest live avatar video frame (JSON base64 or `format=jpeg`).
- `POST /v1/audio/encode` — A WAV recording in (up to 29 seconds; resampled to 44.1 kHz), `{sample_rate, num_frames, codes}` out: the ten codebooks of its voice, in the layout `/v1/audio/speech` answers with for `return_codes`. `501` when the voice pack carries no audio encoder (`capabilities.voice_encode` in `/health`).
- `POST /v1/live/encode_anchor` — Raw 512×512 RGB portrait in, `{latent_b64, shape:[128,5,16,16], dtype:"BF16"}` out: the anchor an avatar bank stores. The live stage is not disturbed.
- `POST /v1/live/register_entity` & `POST /v1/live/warm_voice_registers` — Hot-register new avatars and warm Drama 3 voice-register KV caches with zero restart.

## Speech, Prosody, Vision & LLM
- `POST /v1/audio/transcriptions` — speech recognition, Nemotron 3.5 ASR 0.6B in the published bundles (raw WAV or OpenAI multipart). `?words=Nova,Enntity` names up to 64 words that may well be said, so it writes them when they are close to what it heard. Returns `text`, timings, AND zero-latency CPU `prosody` (`rms_db`, `peak_db`, `dynamic_range_db`, `brightness_db`, `f0_median_hz`, `f0_range_st`, `f0_end_rise_st`, `voicing_pct`, `speech_ratio`, `active_secs`, `words_per_sec`).
- `POST /v1/audio/speech` — OpenAI-compatible 44.1 kHz WAV/PCM Drama 3 TTS. `response_format: "json"` answers `{wav_b64, …}` instead, and with `return_codes: true` also `codes` (the 10 codebooks just spoken): how the studio keeps a rolled voice.
- `POST /v1/systemone` — Typed multi-question text/vision autonomic scoring (`priority: "opportunistic" | "pause" | "interactive" | "over_speech"`; only the last is answered while the avatar speaks), served by Qwen4 Bank-2 (`qwen4-bank2`) by default (with automatic fallback to legacy `sparkscore-d3` when loaded).
- `POST /v1/chat/completions` — Local Glitter LLM SSE endpoint (when running `single-box` profile).
- `POST /v1/embeddings` — Local Qwen3-Embedding endpoint.

## Voice-Call Bridge & External Bots
- `GET /v1/bridge/config` & `POST /v1/bridge/config` — Inspect or switch external bot backend (`local-glitter`, `openai`, `anthropic`, `claude-code`, `codex`, `agent-ws`, `enntity-runtime`, `echo`). `binary`, `cwd`, `extra_args` and `api_key_env` are startup settings and are refused here. A change of `base_url` or `runtime_url` here carries its own `api_key` or goes without one: a key already held is never sent to the new address.
- `POST /v1/bridge/turn` — Run one text or WAV turn through the configured external bot + Embodiment layer.
- `GET /ws/call` — Interactive client WebSocket (send binary 16 kHz PCM mic frames, `user.text`, `user.barge_in`, `user.dream`, `camera.frame`; receive `user.transcript`, `assistant.text_delta`, `assistant.speak_segment`, `assistant.saying`, `assistant.turn_end`, `vision.percept`, `vision.mirror`). The words of a reply arrive well before its voice. For captions use `assistant.saying`: one line at a time, as it is said, when `bridge.hello` has `captions: true`. `{ "type": "user.dream", "show", "text" }` asks for a dream: `show` is `me` (the avatar elsewhere), `scene` (a place without it) or `home`. `call.scene` reports a dream, whoever asked for it, with `show` and a `stage`: `coming`, `home` once the avatar is back, or `failed`. That it has arrived shows in the telemetry, as `shown_scene`. With `?canvas=1` the client draws [the canvas](CANVAS.md): it receives `call.canvas` and says in the same event what becomes of each item. `sdk/web/canvas.js` does all of it.
- `GET /ws/agent` — Thin bidirectional WebSocket for external bot daemons (`user.speech_start`, `user.turn` ↔ `assistant.text_delta`, `assistant.direct`, `assistant.canvas`, `assistant.overlay`, `assistant.turn_end`).

## Minds (who an avatar is and what it thinks with)
A mind belongs to one avatar slug. The Voice-Call Bridge uses the mind of whichever avatar is on the call; an avatar with no saved mind leaves the bridge as configured above. Keys are stored on the box (`$SPARKLIVE_STATE_DIR/secrets.json`, owner-only) and no endpoint returns them.
- `GET /v1/mind/providers` — Model presets (`local`, `anthropic`, `openai`, `gemini`, `groq`, `openrouter`, `deepseek`, `ollama`, `custom`) with `has_key`, agents of your own (`claude-code`, `codex`: presets with an `attach` name and no key or model), the mood list, Enntity Runtime status, and `agent`: what is attached on `/ws/agent` (`{connected, name, adapter, since, needs_token}`).
- `GET /v1/mind/models?provider=<id>&base_url=<url>` — Model ids from that endpoint's own list.
- `POST /v1/mind/keys` `{provider, api_key, base_url?}` — Save a provider key (`provider: "runtime"` saves an Enntity Runtime token). A cloud provider's key is only ever sent to that provider's own address; a `custom` key only to the `base_url` it was saved with. A key in the gateway's environment is used the same way and no other.
- `POST /v1/mind/test` `{name, persona, brain, api_key?}` — One short streamed turn straight to the model, or to the attached agent when the brain is one: `{ok, reply, first_token_ms, total_ms}`. Does not touch the avatar. An agent is not asked while it is answering a call.
- `GET | PUT | DELETE /v1/mind/{slug}` — Read, save or remove a mind (any avatar name except `providers` and `models`, which are the lists above): `{name, persona, words, brain: {mode: "direct" | "runtime", provider, model, base_url, temperature, max_tokens, runtime_url}}`. `words` are names the speech recognizer should know, separated by commas or spaces. The avatar's own name is always among them. A `PUT` can also carry [`manner`](AVATAR_STUDIO.md#manner), how the avatar comes across. It goes into the avatar's pack and stays as you wrote it. Send `{}` to have it written from the persona again.

## Avatar Studio
- `GET /studio` — Browser Avatar Studio UI.
- `GET /v1/studio/avatars` — List local studio & compiled avatars. Each says whether the studio may delete it (`removable`).
- `DELETE /v1/studio/avatars/{slug}` — Delete an avatar the studio built or installed: its folder, bank, voice and filmed clips. `409` while it is in a call, being built, or a clip of it is being made; `403` for a hand-made pack; `503` when the engine does not answer. The engine holds an avatar until it restarts, so `GET /health` leaves a deleted one out of `available_entities`. Its mind is removed with `DELETE /v1/mind/{slug}`.
- `POST /v1/studio/generate-portrait` — On-demand portrait generation with the engine's image model.
- `POST /v1/studio/roll-voice` — Drama 3 synthetic voice seed generation. Send `portrait_b64` (or `kind`: `man` / `woman`) for a voice that suits the face, and `hint` to describe it in words.
- `POST /v1/studio/build` — Build, compile, mint 6 voice registers, and hot-register a new avatar. A recording (`voice_wav_b64` with no `voice_codes`) is made into the avatar's voice by the engine's audio encoder, and refused before anything is built on a box whose voice pack has none; `GET /v1/studio/avatars` says which in `can_record_voice`.
- `POST /v1/studio/build` and `/v1/studio/build-stream` accept `"reference": "auto"` (default) or `"reference": "source"`. New compiled avatars on supported LTX-2.5 engines select a shared home frame before encoding the bank. Use `source` to keep the original portrait.
- `POST /v1/studio/mint-voices` — Calibrate an idle registered avatar using its installed voice bank. Send `{"entity":"nova"}` for all five moods or add `"registers":["curious","soft"]` to update only those moods. The main voice stays fixed. The response includes `delivery` for calibrated banks. With no local bank the legacy WAV export remains available.
- `GET /v1/studio/motions/{slug}` — An avatar's clips, each with its `status` (`ready`, `missing`, `queued` or `generating`) and whether it can be deleted (`removable`).
- `DELETE /v1/studio/motions/{slug}/{clip_id}` — Delete a clip the listing marks `removable`. A standard clip goes back to `missing`; the clips an avatar rests on stay (`409`).
- `POST /v1/studio/motions/generate-stream` — Film clips (`clips`, `custom_clips`, or a `tier` with `only_missing`). `directions` (`{clip_id: words}`) films a clip from your own sentence in place of the standard one; empty words, or the standard ones, film the standard clip. The listing gives each clip's `direction` and `default_direction`. Progress comes over SSE: `start`, then for each clip `clip_start`, a `clip_take` for every take (its number `take`, how many there may be `of`, and what the take before it never did, `missed`) and `clip_done` (`ok`, or `error` saying why no take was kept), then `done`. In a batch, a clip whose takes all missed sends `clip_again` instead, and gets its `clip_start` once more after the others.
- `POST /v1/studio/motions/preview-live` — Play a clip by `id` on the avatar on stage, whatever its kind. With `wait: true` the answer says whether it started (`playing`), or that it waits for the avatar to stop speaking (`waiting: "speaking"`); a clip that never starts is `ok: false`.

## Browser Note (LAN Mic & Camera)
Browsers allow `getUserMedia` (mic/camera) on `http://localhost` or over **HTTPS**. Set `SPARKLIVE_HTTPS_PORT` (the example settings use `8443`) and the gateway also serves HTTPS there, with a self-signed certificate kept in the state folder's `tls/`, or your own `cert.pem` and `key.pem` put in that folder. `GET /health` reports the port as `https_port` (`0` when off). An SSH tunnel to `:8790`, `tailscale serve 8790` or your own TLS proxy work too; `clients/mac-reference` needs none of them.

A page served from another site may place calls and read, but may not change minds, keys or avatars: the gateway answers `403` to a browser's cross-site `POST`, `PUT` or `DELETE` under `/v1/mind/` and `/v1/studio/`. Apps that are not browsers are not affected.
