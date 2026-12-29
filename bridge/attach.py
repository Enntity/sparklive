#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency laptop-to-SparkLive bot bridge (`sparklive attach`).

Runs on your Mac / Linux laptop (with ZERO `pip install` needed!) and bridges your
local Claude Code, Codex CLI, or any local/remote OpenAI/Anthropic-compatible bot
(Hermes, OpenClaw, Ollama, vLLM, etc.) into a remote SparkLive server's `/ws/agent`
bidirectional WebSocket with streaming tokens and instant barge-in cancellation.

Examples:
    ./bin/sparklive attach --url https://my-spark.ts.net:8790 claude
    ./bin/sparklive attach --url https://my-spark.ts.net:8790 codex
    ./bin/sparklive attach --url https://my-spark.ts.net:8790 openai \\
        --bot-url http://127.0.0.1:11434/v1 --model qwen3
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import ssl
import struct
import sys
import threading
import urllib.parse
import urllib.request
from typing import Any, AsyncIterator

try:
    from .adapters import (
        BotAdapter,
        BotEvent,
        ClaudeCodeAdapter,
        CodexAdapter,
        DEFAULT_VOICE_SYSTEM_PROMPT,
        EchoAdapter,
        OpenAISSEAdapter,
        AnthropicSSEAdapter,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bridge.adapters import (
        BotAdapter,
        BotEvent,
        ClaudeCodeAdapter,
        CodexAdapter,
        DEFAULT_VOICE_SYSTEM_PROMPT,
        EchoAdapter,
        OpenAISSEAdapter,
        AnthropicSSEAdapter,
    )


class _StdlibOpenAISSEAdapter(BotAdapter):
    """Zero-dependency stdlib OpenAI-compatible SSE adapter for laptops without aiohttp."""

    name = "openai-sse-stdlib"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        messages: list[dict[str, Any]] = []
        sys_txt = self.system_prompt
        if system_hint:
            sys_txt = f"{sys_txt}\n\n{system_hint}"
        messages.append({"role": "system", "content": sys_txt})
        for turn in (history or [])[-12:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        if snapshot_b64:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{snapshot_b64}"}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[BotEvent | None] = asyncio.Queue()
        stop_flag = threading.Event()

        def _worker() -> None:
            try:
                req = urllib.request.Request(
                    self._endpoint(),
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=90.0) as resp:
                    for raw_line in resp:
                        if stop_flag.is_set():
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        delta = (choices[0].get("delta") or {}).get("content")
                        if delta:
                            loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="text_delta", text=str(delta)))
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="turn_end"))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, BotEvent(kind="error", error=str(exc)))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()
        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    stop_flag.set()
                    return
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.15)
                except asyncio.TimeoutError:
                    continue
                if ev is None:
                    return
                yield ev
                if ev.kind in ("turn_end", "error"):
                    return
        finally:
            stop_flag.set()


class _StdlibWebSocket:
    """Minimal zero-dependency RFC 6455 asyncio WebSocket client (`ws://` and `wss://`)."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._r = reader
        self._w = writer
        self._write_lock = asyncio.Lock()
        self.closed = False

    @classmethod
    async def connect(cls, url: str, *, headers: dict[str, str] | None = None, insecure: bool = False) -> "_StdlibWebSocket":
        parsed = urllib.parse.urlsplit(url)
        use_tls = parsed.scheme in ("wss", "https")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        ssl_ctx: ssl.SSLContext | None = None
        if use_tls:
            ssl_ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()

        reader, writer = await asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if use_tls else None)
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_hdr = f"{host}:{port}" if parsed.port else host
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_hdr}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
        ]
        for k, v in (headers or {}).items():
            req_lines.append(f"{k}: {v}")
        req_lines.append("")
        req_lines.append("")
        writer.write("\r\n".join(req_lines).encode("ascii"))
        await writer.drain()

        status_line = (await reader.readline()).decode("latin-1", errors="replace").strip()
        if " 101 " not in status_line:
            writer.close()
            raise RuntimeError(f"WebSocket handshake failed: {status_line}")

        resp_headers: dict[str, str] = {}
        while True:
            hline = (await reader.readline()).decode("latin-1", errors="replace")
            if hline in ("", "\r\n", "\n"):
                break
            if ":" in hline:
                k, v = hline.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if resp_headers.get("sec-websocket-accept") != expected_accept:
            writer.close()
            raise RuntimeError("Invalid Sec-WebSocket-Accept from server")
        return cls(reader, writer)

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self.closed:
            return
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x80 | (opcode & 0x0F)])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        async with self._write_lock:
            self._w.write(bytes(hdr) + masked)
            await self._w.drain()

    async def send_json(self, obj: dict[str, Any]) -> None:
        await self._send_frame(0x1, json.dumps(obj).encode("utf-8"))

    async def recv_text(self) -> str | None:
        chunks: list[bytes] = []
        while True:
            try:
                hdr = await self._r.readexactly(2)
            except (asyncio.IncompleteReadError, ConnectionError):
                self.closed = True
                return None
            fin = (hdr[0] & 0x80) != 0
            opcode = hdr[0] & 0x0F
            masked = (hdr[1] & 0x80) != 0
            length = hdr[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", await self._r.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await self._r.readexactly(8))[0]
            mask = await self._r.readexactly(4) if masked else b""
            payload = await self._r.readexactly(length) if length > 0 else b""
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x8:  # close
                self.closed = True
                return None
            if opcode == 0x9:  # ping -> pong
                await self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode in (0x1, 0x0):
                chunks.append(payload)
                if fin:
                    return b"".join(chunks).decode("utf-8", errors="replace")

    async def close(self) -> None:
        if not self.closed:
            try:
                await self._send_frame(0x8, b"")
            except Exception:
                pass
            self.closed = True
        try:
            self._w.close()
        except Exception:
            pass


def _build_local_adapter(
    bot_kind: str,
    *,
    bot_url: str = "",
    model: str = "",
    api_key: str = "",
    binary: str = "",
    cwd: str = "",
    extra_args: str = "",
    system_prompt: str = "",
) -> BotAdapter:
    kind = bot_kind.strip().lower()
    sys_prompt = system_prompt.strip() or DEFAULT_VOICE_SYSTEM_PROMPT
    extra = shlex.split(extra_args) if extra_args.strip() else []
    if kind in ("claude", "claude-code", "claude_code"):
        return ClaudeCodeAdapter(
            binary=binary or "claude",
            cwd=cwd or os.getcwd(),
            extra_args=extra,
            system_prompt=sys_prompt,
        )
    if kind == "codex":
        return CodexAdapter(
            binary=binary or "codex",
            cwd=cwd or os.getcwd(),
            extra_args=extra,
            system_prompt=sys_prompt,
        )
    if kind in ("openai", "openai-sse", "hermes", "openclaw", "ollama", "vllm", "neon"):
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        url = bot_url or os.environ.get("SPARKLIVE_BOT_URL", "http://127.0.0.1:11434/v1")
        mdl = model or os.environ.get("SPARKLIVE_BOT_MODEL", "gpt-4o-mini")
        try:
            import aiohttp  # noqa: F401

            return OpenAISSEAdapter(base_url=url, model=mdl, api_key=key, system_prompt=sys_prompt)
        except ImportError:
            return _StdlibOpenAISSEAdapter(base_url=url, model=mdl, api_key=key, system_prompt=sys_prompt)
    if kind in ("anthropic", "claude-api"):
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        return AnthropicSSEAdapter(
            api_key=key,
            model=model or "claude-haiku-5-5",
            base_url=bot_url or "https://api.anthropic.com",
            system_prompt=sys_prompt,
        )
    if kind == "echo":
        return EchoAdapter()
    raise ValueError(f"Unsupported attach bot kind: {bot_kind}")


def _configure_remote_bridge(
    http_url: str, *, entity: str = "", token: str = "", insecure: bool = False
) -> None:
    patch: dict[str, Any] = {"kind": "agent-ws"}
    if entity:
        patch["entity"] = entity
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        f"{http_url.rstrip('/')}/v1/bridge/config",
        data=json.dumps(patch).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    ctx = ssl._create_unverified_context() if (insecure and http_url.startswith("https://")) else None
    with urllib.request.urlopen(req, timeout=15.0, context=ctx) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(f"Remote bridge config rejected: {data}")


def _http_to_ws_agent_url(url: str, name: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.startswith("https://"):
        clean = "wss://" + clean[len("https://") :]
    elif clean.startswith("http://"):
        clean = "ws://" + clean[len("http://") :]
    if "/ws/agent" not in clean:
        clean = f"{clean}/ws/agent"
    sep = "&" if "?" in clean else "?"
    return f"{clean}{sep}name={urllib.parse.quote(name)}"


async def run_attach_loop(
    *,
    sparklive_url: str,
    bot_kind: str,
    name: str = "",
    entity: str = "",
    token: str = "",
    bot_url: str = "",
    model: str = "",
    api_key: str = "",
    binary: str = "",
    cwd: str = "",
    extra_args: str = "",
    system_prompt: str = "",
    auto_config: bool = True,
    insecure: bool = False,
) -> None:
    agent_name = name or f"laptop-{bot_kind}"
    adapter = _build_local_adapter(
        bot_kind,
        bot_url=bot_url,
        model=model,
        api_key=api_key,
        binary=binary,
        cwd=cwd,
        extra_args=extra_args,
        system_prompt=system_prompt,
    )
    ws_url = _http_to_ws_agent_url(sparklive_url, agent_name)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    history: list[dict[str, str]] = []

    print(f"[sparklive-attach] adapter={adapter.name} -> {ws_url}", flush=True)
    if auto_config and sparklive_url.startswith(("http://", "https://")):
        try:
            await asyncio.to_thread(
                _configure_remote_bridge, sparklive_url, entity=entity, token=token, insecure=insecure
            )
            print(f"[sparklive-attach] configured remote bridge kind=agent-ws on {sparklive_url}", flush=True)
        except Exception as exc:
            print(f"[sparklive-attach] warning: auto-config skipped ({exc})", flush=True)

    active_task: asyncio.Task[None] | None = None
    active_cancel: asyncio.Event | None = None

    async def _cancel_active() -> None:
        nonlocal active_task, active_cancel
        if active_cancel is not None:
            active_cancel.set()
        await adapter.notify_barge_in()
        if active_task is not None and not active_task.done():
            active_task.cancel()
            try:
                await active_task
            except (asyncio.CancelledError, Exception):
                pass
        active_task = None
        active_cancel = None

    async def _handle_turn(ws: _StdlibWebSocket, turn_id: str, text: str, social_hint: str, snap_b64: str, cancel_ev: asyncio.Event) -> None:
        print(f"\n[You] {text}", flush=True)
        parts: list[str] = []
        try:
            async for ev in adapter.stream_turn(
                text,
                system_hint=social_hint,
                history=history,
                snapshot_b64=snap_b64 or None,
                cancel_event=cancel_ev,
            ):
                if cancel_ev.is_set():
                    return
                if ev.kind == "text_delta" and ev.text:
                    parts.append(ev.text)
                    sys.stdout.write(ev.text)
                    sys.stdout.flush()
                    await ws.send_json(
                        {"type": "assistant.text_delta", "turn_id": turn_id, "text": ev.text, "tone": ev.tone}
                    )
                elif ev.kind == "direct":
                    await ws.send_json(
                        {"type": "assistant.direct", "turn_id": turn_id, "mood": ev.mood, "gesture": ev.gesture, "description": ev.text}
                    )
                elif ev.kind == "error":
                    print(f"\n[Error] {ev.error}", flush=True)
                    await ws.send_json({"type": "assistant.error", "turn_id": turn_id, "error": ev.error})
                    return
                elif ev.kind == "turn_end":
                    break
            if not cancel_ev.is_set():
                reply = "".join(parts).strip()
                if reply:
                    print("", flush=True)
                    history.append({"role": "user", "content": text})
                    history.append({"role": "assistant", "content": reply})
                    if len(history) > 20:
                        del history[:-20]
                await ws.send_json({"type": "assistant.turn_end", "turn_id": turn_id})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            print(f"\n[Error] {exc}", flush=True)
            try:
                await ws.send_json({"type": "assistant.error", "turn_id": turn_id, "error": str(exc)})
            except Exception:
                pass

    try:
        while True:
            ws: _StdlibWebSocket | None = None
            try:
                ws = await _StdlibWebSocket.connect(ws_url, headers=headers, insecure=insecure)
                await ws.send_json({"type": "agent.hello", "name": agent_name, "adapter": adapter.name})
                print(f"[sparklive-attach] connected! Talk to your avatar in the browser or SparkLiveMac.", flush=True)
                while True:
                    raw = await ws.recv_text()
                    if raw is None:
                        break
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    mtype = msg.get("type")
                    if mtype == "user.speech_start":
                        print("\n[Barge-in]", flush=True)
                        await _cancel_active()
                    elif mtype == "user.turn":
                        await _cancel_active()
                        turn_id = str(msg.get("turn_id") or "")
                        user_text = str(msg.get("text") or "").strip()
                        social_hint = str(msg.get("social_hint") or "")
                        snap_b64 = str(msg.get("snapshot_b64") or "")
                        if not user_text:
                            continue
                        active_cancel = asyncio.Event()
                        active_task = asyncio.create_task(
                            _handle_turn(ws, turn_id, user_text, social_hint, snap_b64, active_cancel)
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[sparklive-attach] disconnected ({exc}); reconnecting in 2s...", flush=True)
                await asyncio.sleep(2.0)
            finally:
                await _cancel_active()
                if ws is not None:
                    await ws.close()
    finally:
        await adapter.close()
