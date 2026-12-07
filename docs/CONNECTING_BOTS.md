<!-- SPDX-License-Identifier: Apache-2.0 -->
# Connecting Any Personal Bot to SparkLive

SparkLive's **Voice-Call Bridge** owns the hard real-time media loop (WebRTC AEC mic → VAD → Parakeet STT + prosody → SparkScore tone/vision → streaming sentence chunker → Drama 3 expressive registers + FlashHead 25 fps video → <30 ms barge-in). Your bot only needs to stream text (and optional mood/overlay hints).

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

---

## 2. Anthropic Messages API (Direct Claude SSE)

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
./bin/sparklive bridge \
  --kind anthropic \
  --model claude-sonnet-4-20250514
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
- **Bot → Bridge:**
  - `{"type": "assistant.text_delta", "turn_id": "...", "text": "...", "tone": ""}`
  - `{"type": "assistant.direct", "mood": "smile", "gesture": "nod"}`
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

Tools exposed: `avatar_speak`, `avatar_direct`, `avatar_overlay`, `avatar_clear_overlay`, `avatar_status`.

---

## 7. Direct Engine Compatibility (No Bridge)

If you already run an external runtime (such as a custom ACP/presence runtime), leave the Voice-Call Bridge idle and continue driving `:8790` / `:8791` directly via `/v1/live/speak`, `/v1/live/direct`, `/v1/live/barge_in`, `/v1/audio/transcriptions`, `/v1/systemone`, and `/ws/stream?paired=1`.
