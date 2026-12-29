<!-- SPDX-License-Identifier: Apache-2.0 -->
# Connecting Any Personal Bot to SparkLive

SparkLive's **Voice-Call Bridge** owns the hard real-time media loop (WebRTC AEC mic → VAD → speech recognition + prosody → autonomic tone/vision → streaming sentence chunker → Drama 3 expressive registers + FlashHead 25 fps video → <30 ms barge-in). Your bot only needs to stream text (and optional mood/overlay hints).

### How a reply is voiced

A reply is spoken in one voice from its first sentence to its last. The bridge freezes delivery at the first sentence using explicit direction or the available autonomic signal. A silent tool call stays silent. Caller and reply wording never trigger a canned line or gesture.

- **A tone cue** written in the text, such as `[whispering]`, `[excited]`, `[softly]` or one of your own (`[sternly]`), holds from that sentence on. Another cue replaces it, and `[normal]` returns to the main voice. `<whisper>…</whisper>` is read as `[whispering] … [normal]`.
- **A sound or a movement** (`[laughs]`, `[sighs]`, `[nods]`, `[waves]`) happens once, where it is written, and ends no tone.
- **A `tone` from the caller** (`tone` on `assistant.text_delta`, or `avatar_speak(tone=…)`) applies to every sentence of the reply. A cue written in the text outranks it for as long as it holds.

---

## 0. From the Studio: a Mind per Avatar

The quickest route needs no command line. Open the studio, and in the **Mind** panel pick a brain for the avatar:

- **Direct model**: This Spark, Anthropic, OpenAI, Google Gemini, Groq, OpenRouter, DeepSeek, Ollama, or any OpenAI-compatible endpoint. Paste a key once (it stays on the box) and press **Hear the first word** to see the model's time to first word; for a live call pick a small, fast model. The model is told the avatar's name and the manner you wrote, and nothing else: it does not remember earlier calls. **This Spark** is more than a bare model: [Runtime Lite](REGISTERED_CALLS.md#runtime-lite) runs it, with gestures, dreams, the canvas and the camera.
- **Enntity Runtime**: see section 8.

Each avatar keeps its own mind, and the bridge switches minds when you call a different avatar. Avatars with no saved mind use the bridge configuration described in the sections below. The same settings are available over HTTP at `/v1/mind/*` (see `docs/API.md`).

---

## 1. Hermes, OpenClaw, Ollama, vLLM, LiteLLM, or OpenAI API (SSE)

Any bot exposing an OpenAI-compatible `/v1/chat/completions` streaming endpoint works out of the box:

```bash
./bin/sparklive bridge \
  --kind openai \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen2.5:14b
```

For authenticated cloud/proxy endpoints, set `OPENAI_API_KEY` in the gateway environment (or pass `--api-key`).

A model served on this box or the local network (a loopback or private address) is asked not to think before it answers (`chat_template_kwargs: {"enable_thinking": false}`), so Qwen3 and Qwen4 on vLLM, SGLang or llama.cpp say their first word sooner. A server that refuses the field is asked again without it. To let it think, set `reasoning_effort` to anything but `off` with `POST /v1/bridge/config`.

---

## 2. Anthropic Messages API (Direct Claude SSE)

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
./bin/sparklive bridge \
  --kind anthropic \
  --model claude-haiku-5-5
```

---

## 3. Claude Code or Codex Running on Your Laptop (`sparklive attach`, zero `pip install`)

Most people keep `claude` or `codex` authenticated on their Mac/Linux laptop while SparkLive runs on a headless DGX Spark over LAN or Tailscale. Use `sparklive attach` right from your laptop (pure Python stdlib — zero `pip install` needed!) to bridge your laptop's CLI or local HTTP bot into the remote SparkLive server over `/ws/agent` with live token streaming and `<30 ms` barge-in:

```bash
# On your Mac / laptop — bridge your laptop's Claude Code or Codex to your Spark:
./bin/sparklive attach --url https://<your-spark>.ts.net:8790 claude
./bin/sparklive attach --url https://<your-spark>.ts.net:8790 codex

# Or bridge a laptop-local OpenAI-compatible server (Ollama, Hermes, vLLM, etc.):
./bin/sparklive attach --url https://<your-spark>.ts.net:8790 openai \
  --bot-url http://127.0.0.1:11434/v1 --model qwen3
```

The studio gives you the command. In an avatar's Mind editor, choose **Claude Code** or **Codex** under Provider: it shows the command for your box, waits while you run it, and turns green once the session has attached and answered one line as the avatar. Chosen that way, the session is told the avatar's name and manner on every turn. The studio's command adds `--no-auto-config`, so the session answers only for avatars whose mind is that agent.

Run as above, without that flag, the attached session also speaks through any avatar that has no mind of its own saved in the studio. An avatar whose saved mind is a model keeps using that model.

The session stays open for the whole call, so it remembers the conversation; interrupting it stops the reply, not the session. As started above, Claude Code brings everything it has on your laptop: tools, connectors and your personal instructions. That is the point if you want your own agent on the call, and it costs time: the first reply waits for all of it to load. For a plain conversation, leave them out:

```bash
./bin/sparklive attach --url https://<your-spark>.ts.net:8790 claude --extra-args \
  "--model claude-sonnet-5-5 --tools '' --strict-mcp-config --disable-slash-commands --setting-sources project"
```

Measured from a Mac to a Spark on the same network, from sending a typed line to the first sentence reaching the voice: 1.2 to 1.5 s this way, against 0.8 to 1.4 s for a small cloud model called directly from the Mind panel. With nothing left out, on a laptop with many connectors, the first reply took 9 s and later ones about a second.

---

## 4. Same-Host Claude Code or Codex CLI

If `claude` or `codex` is installed directly on the SparkLive host, the gateway can also spawn it directly:

```bash
./bin/sparklive bridge --kind claude-code
./bin/sparklive bridge --kind codex
```

---

## 5. Custom Personal Bot Daemon (Bidirectional `/ws/agent`)

For agents that maintain their own memory, tools, and multi-step orchestration (e.g. a custom Hermes daemon, LangGraph, or PydanticAI bot), connect outbound to `ws://<host>:8790/ws/agent` using the Python SDK:

```bash
pip install -e "./sdk/python[agent]"
./bin/sparklive bridge --kind agent-ws
```

```python
import asyncio
from sparklive import SparkLiveAgent, TurnContext

agent = SparkLiveAgent("ws://127.0.0.1:8790/ws/agent", name="my-bot")

@agent.on_turn
async def handle(ctx: TurnContext):
    # Optional facial reaction while thinking
    await ctx.direct(mood="curious")

    # ctx.text is the user's transcript
    # ctx.social_hint is an optional, sparse natural-language vocal/facial cue
    async for token in my_streaming_bot(ctx.text, hint=ctx.social_hint):
        if ctx.cancelled:  # Instant barge-in cancellation
            return
        await ctx.emit_text(token)

asyncio.run(agent.run_forever())
```

### Wire Protocol (`/ws/agent`)

- **Bridge → Bot:**
  - `{"type": "user.speech_start"}` — user started talking; cancel current generation immediately.
  - `{"type": "user.turn", "turn_id": "...", "text": "...", "social_hint": "...", "snapshot_b64": "..."}`
  - `{"type": "user.canvas", "canvas": {"id": "plan", "state": "shown"}}`: or `failed` with a `reason`, or `closed` by the user
- **Bot → Bridge:**
  - `{"type": "assistant.text_delta", "turn_id": "...", "text": "...", "tone": ""}`
  - `{"type": "assistant.direct", "mood": "smile", "gesture": "nod"}`
  - `{"type": "assistant.canvas", "canvas": {"op": "show", "id": "plan", "kind": "markdown", "text": "..."}}`, also between turns: something beside the avatar or in its picture, see [CANVAS.md](CANVAS.md)
  - `{"type": "assistant.overlay", "image_b64": "...", "caption": "..."}`
  - `{"type": "assistant.clear_overlay"}`
  - `{"type": "assistant.turn_end", "turn_id": "..."}`

---

## 6. Optional Ambient Desk-Presence MCP Server

For terminal coding agents that only want to speak notifications, react visually, or show overlays on demand (not for sub-second voice calls), register `bin/sparklive mcp`:

```json
{
  "mcpServers": {
    "sparklive": {
      "command": "python3",
      "args": ["/path/to/sparklive/bin/sparklive", "mcp"],
      "env": {
        "SPARKLIVE_URL": "http://127.0.0.1:8790"
      }
    }
  }
}
```

Tools exposed: `avatar_speak`, `avatar_direct`, `avatar_canvas`, `avatar_overlay`, `avatar_clear_overlay`, `avatar_status`.

---

## 7. Direct Engine Compatibility (No Bridge)

If you already run an external runtime (such as a custom ACP/presence runtime), leave the Voice-Call Bridge idle and continue driving `:8790` / `:8791` directly via `/v1/live/speak`, `/v1/live/direct`, `/v1/live/barge_in`, `/v1/audio/transcriptions`, `/v1/systemone`, and `/ws/stream?paired=1`.

---

## 8. Enntity Runtime (a Real Entity Behind the Avatar)

With a direct model the avatar is a convincing voice and face with a name. With an [Enntity Runtime](https://github.com/Enntity) it is an entity: identity, memory and character come from the runtime, and SparkLive performs the speech and body language the runtime sends.

SparkLive joins the runtime as a voice client over the runtime's own client protocol (ACP v1). It keeps no second history, persona or voice profile: each turn carries only what was just said, and the runtime's replies and avatar actions (mood, gesture) are played as they arrive. Barge-in cancels the turn at the runtime.

Set the avatar's brain to **Enntity Runtime** in the Mind panel, then connect one of three ways:

1. **Dial a runtime gateway**: enter its `ws://` or `wss://` address and an access token in the panel.
2. **Run the runtime on this box**: start the gateway with `SPARKLIVE_ENNTITY_RUNTIME_CMD="enn acp"` (and `ENNTITY_RUNTIME_TOKEN` if it needs one). The command is read from the environment only; it cannot be set from the browser or the API.
3. **Let it call in**: leave the address empty and the avatar waits for a runtime, or any agent, on `/ws/agent` (section 5).

When SparkLive reaches out to the runtime (a `runtime_url`, or the local command) it tells it on connect which moods and ready gestures this avatar has, in `learnsGestures` whether it can film others, in `dreams` what it can dream: `me` (itself somewhere else) and `scene` (a place without it), and in `working` what it is seen doing while a job runs. An `assistant.direct` for a gesture it does not know carries a `description` of the movement. One with a `dream` of `me`, `scene` or `home` and a `description` changes what the caller sees. During a dream or in another scene, each prompt's `_meta` has the scene's description in `sparklive/scene`. From the moment a gesture is being filmed, the prompts have `{"name", "learned"}` in `sparklive/gesture`: `null` until the caller has seen it (`true`) or it could not be made (`false`). With `unasked: true` the avatar made one by itself, just for fun: the mind lets it pass without a word unless the caller brings it up. An `enntity/avatarAction` of `{"action": "forget", "name"}` takes a gesture away that the avatar learned and says is not like it. The next prompt has `forgotten` with it: `true` when its film is deleted, `false` when it came with the avatar and stays. When the caller interrupts, a `session/cancel` for that turn has the part of the reply they heard in `sparklive/heard`. It can arrive after the turn has ended. A runtime that calls in on `/ws/agent` is not told.

## Full Enntity Runtime with SparkLive media

The Runtime adapter connects over ACP to the entity's own process. Keep the same
Runtime session for successive turns. Configure `avatarLive.realtime` on that host.
Its conversation mind may be Glitter, an existing local role, or a cloud role.

With `voicePreview` advertised, the bridge can send a partial to `enntity/voice/preview`.
The response is a private suggestion for a silent first segment. The confirmed prompt
remains the only turn that can run tools or change conversation history. The bridge
checks the avatar and synthesis payload before committing audio. On older Runtimes
the adapter skips preview. Browser speech can flush a complete `say` field when
`enntity/speechComplete` arrives. The default Runtime voice probe uses Q4 bank 2
alongside foreground work. Late results do not delay the first segment.

The control endpoints `/v1/live/stage_speak`, `/v1/live/commit_staged` and
`/v1/live/cancel_staged` use the same gateway control authorization as speech.
`X-SparkLive-Stage: ready` signals prefill readiness. `/health?entity=...` reports
the validated delivery recipe and approved register names for that pack, without
reference audio or transcripts. An overlay revision with `composited` true means
the gateway has blended it into the outgoing stream. It cannot confirm client display.

On paired WebSocket playback, listen for `audio.playout` on `SparkLiveClient`.
`packetToOutputMs` estimates time from first speaking PCM reception to the Web Audio
output clock. It excludes upstream inference and network transit. Suspended, muted
and unsupported output paths may have no sample. `audio.underrun` remains separate.
