# SPDX-License-Identifier: Apache-2.0
"""Streaming Bot Adapters for SparkLive Voice-Call Bridge.

Every adapter supports true token-by-token streaming AND instant mid-turn cancellation
(`cancel_event`) so barge-in stops generation and speech in <30 ms:
  - `OpenAISSEAdapter`: OpenAI-compatible `/v1/chat/completions` SSE
    (Hermes, OpenClaw, Ollama, vLLM, LiteLLM, OpenAI, or Glitter's local LLM)
  - `AnthropicSSEAdapter`: Direct Anthropic `/v1/messages` SSE
  - `ClaudeCodeAdapter`: Persistent bidirectional `claude --input-format stream-json --output-format stream-json`
  - `CodexAdapter`: Streaming `codex exec --json` adapter with instant subprocess cancel
  - `AgentWSAdapter`: Thin 5-event bidirectional WebSocket hub (`/ws/agent`) for custom personal bots
  - `EchoAdapter`: Zero-dependency local demo/test adapter
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import ipaddress
import json
import os
import shlex
import urllib.parse
import uuid
from typing import Any, AsyncIterator

try:
    import aiohttp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows zero-dep stdlib usage of embodiment & MCP server
    aiohttp = None  # type: ignore[assignment]

READ_AHEAD_S = 60  # an engine reads the next turn ahead once the voice of the last one is made

DEFAULT_VOICE_SYSTEM_PROMPT = (
    "You are speaking live face-to-face in a real-time voice and video conversation. "
    "Keep replies natural, warm, concise, and spoken (usually 1-3 short sentences, no markdown, "
    "bullet lists, or code blocks unless asked). You may occasionally use subtle inline speech cues "
    "like [laughs], [sighs], or [whispering] when they genuinely fit the moment. A tone cue such as "
    "[whispering] or [excited] holds until you write another one; [normal] returns to your usual voice."
)


@dataclass
class BotEvent:
    kind: str  # "text_delta" | "tool_call" | "direct" | "forget" | "overlay" | "clear_overlay" | "turn_end" | "error"
    text: str = ""
    tone: str = ""
    mood: str = ""
    gesture: str = ""
    scene: str = ""  # "me", "scene" or "home": what to dream, in the words of `text`
    image_b64: str = ""
    caption: str = ""
    error: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class BotAdapter:
    name: str = "base"
    supports_tools: bool = False
    supports_warm: bool = False
    supports_turn_context: bool = False
    on_dream: Any = None  # callable(show, words) for a dream that comes after the turn it belongs to
    on_canvas: Any = None  # callable(command) for what a mind of its own puts on its canvas, also between turns
    on_unprompted: Any = None  # callable(text, tone) for what it says of its own accord

    async def canvas_state(self, state: dict[str, Any]) -> None:
        """What became of something on the canvas."""

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        turn_context: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> AsyncIterator[BotEvent]:
        raise NotImplementedError
        yield  # pragma: no cover

    async def warm_prefix(
        self,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        kv_bank: int = 0,
        profile: str | None = None,
        **_known: Any,
    ) -> bool:
        return False

    async def notify_barge_in(self) -> None:
        return None

    async def note_heard(self, text: str) -> None:
        """The reply was cut off. The caller heard this much of it."""
        return None

    async def close(self) -> None:
        return None


class EchoAdapter(BotAdapter):
    """Zero-LLM loopback adapter for offline pipeline verification."""

    name = "echo"

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **_extra: Any,
    ) -> AsyncIterator[BotEvent]:
        reply = f"I heard you say: {user_text}"
        for tok in reply.split(" "):
            if cancel_event and cancel_event.is_set():
                return
            yield BotEvent(kind="text_delta", text=tok + " ")
            await asyncio.sleep(0.01)
        yield BotEvent(kind="turn_end")


class OpenAISSEAdapter(BotAdapter):
    """Streaming OpenAI-compatible `/v1/chat/completions` SSE backend with tool calls & Glitter KV warm."""

    name = "openai"
    supports_tools = True
    supports_turn_context = True

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        api_key: str = "",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_tokens: int = 256,
        extra_headers: dict[str, str] | None = None,
        is_local_glitter: bool = False,
        reasoning_effort: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_headers = dict(extra_headers or {})
        self.is_local_glitter = is_local_glitter
        self.supports_warm = is_local_glitter
        # For local Glitter Q4 voice calls, default to `reasoning_effort="off"` unless explicitly
        # overridden, eliminating 300-600 ms of silent `<think>` tokens before speech onset.
        self.reasoning_effort = reasoning_effort or ("off" if is_local_glitter else "")
        self.default_extra_body: dict[str, Any] = {}
        self._session: aiohttp.ClientSession | None = None

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _warm_endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url[: -len("/completions")] + "/warm"
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/warm"
        return f"{self.base_url}/v1/chat/warm"

    def _build_messages(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        turn_context: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
    ) -> list[dict[str, Any]]:
        sys_text = self.system_prompt
        if system_hint:
            sys_text = f"{sys_text}\n\n{system_hint}"
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]
        # Preserve a wide suffix window (history batch-trimming lives in CallSession) so
        # Q4 Bank-0 KV prefix cache does NOT invalidate on every single turn after Turn 6!
        for turn in (history or [])[-32:]:
            role = turn.get("role")
            content = turn.get("content")
            for call in turn.get("did") or ():
                messages += [
                    {"role": "assistant", "content": None, "tool_calls": [{"id": call["id"], "type": "function", "function": {
                        "name": call["name"], "arguments": json.dumps(call["arguments"])}}]},
                    {"role": "tool", "tool_call_id": call["id"], "content": '{"ok": true}'},
                ]
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        if user_text:
            effective_user = f"[Live context]\n{turn_context}\n\n{user_text}" if turn_context else user_text
            if snapshot_b64:
                url = snapshot_b64 if snapshot_b64.startswith("data:") else f"data:image/jpeg;base64,{snapshot_b64}"
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": effective_user},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }
                )
            else:
                messages.append({"role": "user", "content": effective_user})
        return messages

    def _thinking(self, tools: Any) -> dict[str, Any]:
        """How the local model may think. With tools it gets a few tokens to choose in: without
        them it now and then does its choosing aloud, or describes a gesture instead of making it."""
        if not self.is_local_glitter or not self.reasoning_effort:
            return {}
        if self.reasoning_effort != "off":
            return {"reasoning_effort": self.reasoning_effort}
        if tools:
            return {"reasoning_effort": "low", "skip_thinking": False, "thinking_token_budget": 6}
        return {"reasoning_effort": "off", "skip_thinking": True}

    async def warm_prefix(
        self,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        kv_bank: int = 0,
        profile: str | None = None,
        **_known: Any,
    ) -> bool:
        if not self.is_local_glitter:
            return False
        messages = self._build_messages("", system_hint=system_hint, history=history)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "kv_bank": kv_bank,
        }
        payload.update(self._thinking(tools))
        if tools:
            payload["tools"] = tools
        headers = {
            "Content-Type": "application/json",
            "x-lloom-request-class": "foreground" if kv_bank == 0 else "background",
            "x-sparklive-bank": str(kv_bank),
            **self.extra_headers,
        }
        try:
            http = await self._http()
            async with http.post(
                self._warm_endpoint(),
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=READ_AHEAD_S),
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    @staticmethod
    def _normalize_tool_calls(acc: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx in sorted(acc.keys()):
            item = acc[idx]
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            raw_args = str(item.get("arguments") or "")
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(parsed, dict):
                    parsed = {"value": parsed}
            except json.JSONDecodeError:
                parsed = {"raw": raw_args}
            out.append(
                {
                    "id": str(item.get("id") or f"call_{idx + 1}"),
                    "name": name,
                    "arguments": parsed,
                    "raw_arguments": raw_args,
                }
            )
        return out

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        turn_context: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> AsyncIterator[BotEvent]:
        messages = self._build_messages(
            user_text,
            system_hint=system_hint,
            turn_context=turn_context,
            history=history,
            snapshot_b64=snapshot_b64,
        )
        headers = {"Content-Type": "application/json", **self.extra_headers, **(extra_headers or {})}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        payload.update(self._thinking(tools))
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        plain = {**payload, **(extra_body or {})}
        payload = {**payload, **self.default_extra_body, **(extra_body or {})}

        http = await self._http()
        try:
            resp = await http.post(self._endpoint(), json=payload, headers=headers)
            if resp.status in (400, 422) and payload != plain:
                # It may not know the extra fields. Without them it answers, or says what is really wrong.
                resp.release()
                resp = await http.post(self._endpoint(), json=plain, headers=headers)
                if resp.status == 200:
                    self.default_extra_body = {}
            async with resp:
                if resp.status != 200:
                    err_body = (await resp.text())[:300]
                    yield BotEvent(kind="error", error=f"upstream HTTP {resp.status}: {err_body}")
                    return
                ctype = (resp.content_type or "").lower()
                if "event-stream" not in ctype:
                    data = await resp.json()
                    msg = ((data.get("choices") or [{}])[0].get("message")) or {}
                    txt = msg.get("content") or ""
                    if txt:
                        yield BotEvent(kind="text_delta", text=txt)
                    raw_tcs = msg.get("tool_calls") or []
                    if raw_tcs:
                        acc_ns: dict[int, dict[str, Any]] = {}
                        for i, tc in enumerate(raw_tcs):
                            fn = tc.get("function") or tc
                            acc_ns[i] = {
                                "id": tc.get("id") or f"call_{i + 1}",
                                "name": fn.get("name") or "",
                                "arguments": fn.get("arguments") or "",
                            }
                        norm = self._normalize_tool_calls(acc_ns)
                        if norm:
                            yield BotEvent(kind="tool_call", tool_calls=norm)
                    yield BotEvent(kind="turn_end")
                    return

                tc_acc: dict[int, dict[str, Any]] = {}
                async for raw_line in resp.content:
                    if cancel_event and cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        yield BotEvent(kind="text_delta", text=content)
                    delta_tcs = delta.get("tool_calls")
                    if isinstance(delta_tcs, list):
                        for tc in delta_tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0) or 0)
                            slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    slot["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    slot["arguments"] += str(fn["arguments"])
                if tc_acc:
                    norm = self._normalize_tool_calls(tc_acc)
                    if norm:
                        yield BotEvent(kind="tool_call", tool_calls=norm)
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))


class AnthropicSSEAdapter(BotAdapter):
    """Direct Anthropic `/v1/messages` SSE streaming adapter with tool_use support."""

    name = "anthropic"
    supports_tools = True
    supports_turn_context = True

    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-5-5",
        base_url: str = "https://api.anthropic.com",
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
        max_tokens: int = 320,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._session: aiohttp.ClientSession | None = None

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _spoken_reply_settings(self) -> dict[str, Any]:
        """Current Claude models think before they answer unless told not to, and thinking is paid for out
        of max_tokens: the first word comes late and a short cap can cut the reply off. Turn it off the way
        each family accepts; where it cannot be turned off, ask for the least and leave it room."""
        if not self.model.startswith("claude-"):
            return {}
        if self.model.startswith(("claude-fable", "claude-mythos", "claude-opus-5-5")):
            return {"output_config": {"effort": "low"}, "max_tokens": self.max_tokens + 1024}
        if self.model.startswith("claude-sonnet-5-5"):
            return {"thinking": {"type": "between_tools"}}
        return {"thinking": {"type": "disabled"}}

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        turn_context: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
        tools: list[dict[str, Any]] | None = None,
        **_extra: Any,
    ) -> AsyncIterator[BotEvent]:
        sys_text = self.system_prompt
        if system_hint:
            sys_text = f"{sys_text}\n\n{system_hint}"
        messages: list[dict[str, Any]] = []
        for turn in (history or [])[-12:]:
            role = turn.get("role")
            content = turn.get("content")
            for call in (turn.get("did") or ()) if tools else ():  # refused in a request that has none
                messages += [
                    {"role": "assistant", "content": [{"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["arguments"]}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"]}]},
                ]
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        effective_user = f"[Live context]\n{turn_context}\n\n{user_text}" if turn_context else user_text
        if snapshot_b64:
            raw_b64 = snapshot_b64.split(",", 1)[1] if snapshot_b64.startswith("data:") and "," in snapshot_b64 else snapshot_b64
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": raw_b64}},
                        {"type": "text", "text": effective_user},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": effective_user})

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "system": sys_text,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": True,
            **self._spoken_reply_settings(),
        }
        if tools:
            anth_tools = []
            for t in tools:
                fn = t.get("function") or t
                if fn.get("name"):
                    anth_tools.append(
                        {
                            "name": fn["name"],
                            "description": fn.get("description") or "",
                            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                        }
                    )
            if anth_tools:
                payload["tools"] = anth_tools
        http = await self._http()
        try:
            async with http.post(f"{self.base_url}/v1/messages", json=payload, headers=headers) as resp:
                if resp.status != 200:
                    err_body = (await resp.text())[:300]
                    yield BotEvent(kind="error", error=f"anthropic HTTP {resp.status}: {err_body}")
                    return
                active_tools: dict[int, dict[str, Any]] = {}
                async for raw_line in resp.content:
                    if cancel_event and cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        evt = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    etype = evt.get("type")
                    if etype == "content_block_start":
                        blk = evt.get("content_block") or {}
                        if blk.get("type") == "tool_use":
                            idx = int(evt.get("index", 0) or 0)
                            active_tools[idx] = {
                                "id": str(blk.get("id") or f"toolu_{idx}"),
                                "name": str(blk.get("name") or ""),
                                "arguments": "",
                            }
                    elif etype == "content_block_delta":
                        delta = evt.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta" and delta.get("text"):
                            yield BotEvent(kind="text_delta", text=str(delta["text"]))
                        elif dtype == "input_json_delta" and delta.get("partial_json"):
                            idx = int(evt.get("index", 0) or 0)
                            if idx in active_tools:
                                active_tools[idx]["arguments"] += str(delta["partial_json"])
                    elif etype == "message_stop":
                        break
                if active_tools:
                    norm = OpenAISSEAdapter._normalize_tool_calls(active_tools)
                    if norm:
                        yield BotEvent(kind="tool_call", tool_calls=norm)
            yield BotEvent(kind="turn_end")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield BotEvent(kind="error", error=str(exc))


class ClaudeCodeAdapter(BotAdapter):
    """Persistent streaming Claude Code CLI session (`claude --input-format stream-json --output-format stream-json`)."""

    name = "claude-code"

    def __init__(
        self,
        binary: str = "claude",
        cwd: str | None = None,
        extra_args: list[str] | None = None,
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
    ) -> None:
        self.binary = binary
        self.cwd = cwd
        self.extra_args = list(extra_args or [])
        self.system_prompt = system_prompt
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._replying = False  # a message went in and its closing `result` has not come out yet

    async def _ensure_proc(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc
        self._replying = False
        cmd = [
            self.binary,
            "--print",
            "--verbose",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--include-partial-messages",
            "--append-system-prompt",
            self.system_prompt,
            *self.extra_args,
        ]
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self.cwd,
            limit=4 * 1024 * 1024,
        )
        return self._proc

    async def notify_barge_in(self) -> None:
        """Stop the reply in progress. The session, and what it remembers of the call, stays.

        An interrupt signal would end the whole session, so the stop is asked for on its input.
        """
        if self._replying and self._proc is not None:
            await self._ask_to_stop(self._proc)

    @staticmethod
    async def _send(proc: asyncio.subprocess.Process, line: dict[str, Any]) -> bool:
        """Write one line to the session. False when the session is no longer there to read it."""
        if proc.returncode is not None or proc.stdin is None:
            return False
        try:
            proc.stdin.write((json.dumps(line) + "\n").encode("utf-8"))
            await proc.stdin.drain()
        except (ConnectionError, RuntimeError):
            return False
        return True

    async def _ask_to_stop(self, proc: asyncio.subprocess.Process) -> None:
        stop = {"type": "control_request", "request_id": uuid.uuid4().hex, "request": {"subtype": "interrupt"}}
        await self._send(proc, stop)

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None
        self._replying = False

    async def _finish_last_reply(self, proc: asyncio.subprocess.Process) -> asyncio.subprocess.Process:
        """A reply that was cut short may still be running, and its tail is in the pipe.

        Stop it (a second request is harmless), read past it, or failing that start a new session.
        """
        await self._ask_to_stop(proc)

        async def tail_read() -> bool:
            assert proc.stdout is not None
            while raw := await proc.stdout.readline():
                try:
                    if json.loads(raw).get("type") == "result":
                        return True
                except json.JSONDecodeError:
                    continue
            return False

        try:
            if await asyncio.wait_for(tail_read(), timeout=5.0):
                self._replying = False
                return proc
        except asyncio.TimeoutError:
            pass
        await self.close()
        return await self._ensure_proc()

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        async with self._lock:
            proc = await self._ensure_proc()
            if self._replying:
                proc = await self._finish_last_reply(proc)
            assert proc.stdout is not None
            prompt = f"{system_hint}\n\n{user_text}" if system_hint else user_text
            msg = {
                "type": "user",
                "message": {"role": "user", "content": [{"type": "text", "text": prompt}]},
            }
            self._replying = True  # before the write: a stop that arrives while it drains still counts
            if not await self._send(proc, msg):
                await self.close()  # the next turn starts a new session
                yield BotEvent(kind="error", error="claude exited")
                return

            emitted_text = ""
            while True:
                if cancel_event and cancel_event.is_set():
                    await self.notify_barge_in()
                    return
                try:
                    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=0.25)
                except asyncio.TimeoutError:
                    if proc.returncode is not None:
                        yield BotEvent(kind="error", error=f"claude exited ({proc.returncode})")
                        return
                    continue
                if not raw:
                    await self.close()  # the session ended; the next turn starts a new one
                    yield BotEvent(kind="error", error="claude exited")
                    return
                try:
                    evt = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                etype = evt.get("type")
                if etype == "stream_event":
                    inner = evt.get("event") or {}
                    if inner.get("type") == "content_block_delta":
                        delta = inner.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            chunk = str(delta["text"])
                            emitted_text += chunk
                            yield BotEvent(kind="text_delta", text=chunk)
                elif etype == "assistant":
                    # Non-partial fallback if CLI emits complete assistant message
                    content = ((evt.get("message") or {}).get("content")) or []
                    full = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
                    if full and full.startswith(emitted_text) and len(full) > len(emitted_text):
                        diff = full[len(emitted_text) :]
                        emitted_text = full
                        yield BotEvent(kind="text_delta", text=diff)
                elif etype == "result":
                    self._replying = False
                    if evt.get("is_error"):
                        yield BotEvent(kind="error", error=str(evt.get("result") or "claude_error"))
                        return
                    yield BotEvent(kind="turn_end")
                    return


class CodexAdapter(BotAdapter):
    """Streaming Codex CLI adapter (`codex exec --json`) with instant cancellation on barge-in."""

    name = "codex"

    def __init__(
        self,
        binary: str = "codex",
        cwd: str | None = None,
        extra_args: list[str] | None = None,
        system_prompt: str = DEFAULT_VOICE_SYSTEM_PROMPT,
    ) -> None:
        self.binary = binary
        self.cwd = cwd
        self.extra_args = list(extra_args or [])
        self.system_prompt = system_prompt
        self._active_proc: asyncio.subprocess.Process | None = None

    async def notify_barge_in(self) -> None:
        proc = self._active_proc
        if proc is not None and proc.returncode is None:
            proc.terminate()

    async def close(self) -> None:
        await self.notify_barge_in()

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        ctx_lines = [self.system_prompt]
        if system_hint:
            ctx_lines.append(system_hint)
        for turn in (history or [])[-6:]:
            role = "User" if turn.get("role") == "user" else "Assistant"
            ctx_lines.append(f"{role}: {turn.get('content', '')}")
        ctx_lines.append(f"User: {user_text}")
        prompt = "\n".join(ctx_lines)

        cmd = [self.binary, "exec", "--json", "--skip-git-repo-check", *self.extra_args, prompt]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self.cwd,
            limit=4 * 1024 * 1024,
        )
        self._active_proc = proc
        assert proc.stdout is not None
        emitted_any_delta = False
        try:
            while True:
                if cancel_event and cancel_event.is_set():
                    proc.terminate()
                    return
                try:
                    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=0.25)
                except asyncio.TimeoutError:
                    if proc.returncode is not None:
                        break
                    continue
                if not raw:
                    break
                try:
                    evt = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                etype = str(evt.get("type") or "")
                if etype in ("item.agent_message.delta", "agent_message_delta", "item.completed"):
                    # Older CLI versions omit phase. Filter before tracking spoken deltas.
                    phase = (evt.get("item") or {}).get("phase") or evt.get("phase")
                    if phase and phase != "final_answer":
                        continue
                if etype in ("item.agent_message.delta", "agent_message_delta"):
                    delta = str(evt.get("delta") or evt.get("text") or "")
                    if delta:
                        emitted_any_delta = True
                        yield BotEvent(kind="text_delta", text=delta)
                elif etype == "item.completed":
                    item = evt.get("item") or {}
                    if item.get("type") == "agent_message" and item.get("text") and not emitted_any_delta:
                        yield BotEvent(kind="text_delta", text=str(item["text"]))
                elif etype == "turn.failed":
                    yield BotEvent(kind="error", error=str(evt.get("error") or "codex_turn_failed"))
                    return
            await proc.wait()
            yield BotEvent(kind="turn_end")
        finally:
            if self._active_proc is proc:
                self._active_proc = None
            if proc.returncode is None:
                proc.terminate()


class AgentWSAdapter(BotAdapter):
    """Thin 5-event bidirectional WebSocket adapter for custom personal bots & daemons.

    External bots connect to `ws://<host>:8790/ws/agent` (optional `?token=...`) and speak:
      Bridge -> Bot:
        {"type": "user.speech_start"}
        {"type": "user.turn", "turn_id": "...", "text": "...", "social_hint": "...", "snapshot_b64": "...", "avatar": "..."}
        {"type": "user.canvas", "canvas": {"id": "...", "state": "shown"}}
      Bot -> Bridge:
        {"type": "assistant.text_delta", "turn_id": "...", "text": "...", "tone": "..."}
        {"type": "assistant.direct", "mood": "smile", "gesture": "nod"}
        {"type": "assistant.overlay", "image_b64": "...", "caption": "..."}
        {"type": "assistant.clear_overlay"}
        {"type": "assistant.canvas", "canvas": {"op": "show", ...}}   (docs/CANVAS.md, also between turns)
        {"type": "assistant.turn_end", "turn_id": "..."}
    """

    name = "agent-ws"

    def __init__(self) -> None:
        self._ws: Any = None
        self._turn_queues: dict[str, asyncio.Queue[BotEvent]] = {}
        self._connected_evt = asyncio.Event()
        self.agent_info: dict[str, Any] = {}
        self.avatar: str = ""  # the avatar on the call, told to the bot with each turn
        self.on_agent_event: Any = None  # optional callable(msg) for proactive/background events

    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    def attach(self, ws: Any, info: dict[str, Any] | None = None) -> None:
        self._ws = ws
        self.agent_info = dict(info or {})
        self._connected_evt.set()

    def detach(self, ws: Any) -> None:
        if self._ws is ws:
            self._ws = None
            self._connected_evt.clear()
            for q in list(self._turn_queues.values()):
                q.put_nowait(BotEvent(kind="error", error="external agent disconnected"))

    def handle_incoming(self, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type") or "")
        turn_id = str(msg.get("turn_id") or "")
        if mtype == "agent.hello":
            self.agent_info.update({k: v for k, v in msg.items() if k != "type"})
            return
        if mtype == "assistant.canvas":
            if callable(self.on_canvas):
                self.on_canvas(msg.get("canvas"))
            return
        if mtype in ("assistant.proactive", "tool.started", "tool.progress", "tool.completed", "tool.failed", "tool.cancelled"):
            if callable(self.on_agent_event):
                self.on_agent_event(msg)
            return
        target_q = self._turn_queues.get(turn_id)
        if target_q is None and self._turn_queues:
            # Allow simple bots that omit turn_id to stream into the active turn
            target_q = next(iter(self._turn_queues.values()))
        if target_q is None:
            return
        if mtype == "assistant.text_delta":
            target_q.put_nowait(BotEvent(kind="text_delta", text=str(msg.get("text") or ""), tone=str(msg.get("tone") or "")))
        elif mtype == "assistant.direct":
            target_q.put_nowait(BotEvent(kind="direct", mood=str(msg.get("mood") or ""), gesture=str(msg.get("gesture") or ""),
                                         scene=str(msg.get("dream") or ""),
                                         text=str(msg.get("description") or "")[:600]))
        elif mtype == "assistant.overlay":
            target_q.put_nowait(BotEvent(kind="overlay", image_b64=str(msg.get("image_b64") or ""), caption=str(msg.get("caption") or "")))
        elif mtype == "assistant.clear_overlay":
            target_q.put_nowait(BotEvent(kind="clear_overlay"))
        elif mtype == "assistant.turn_end":
            target_q.put_nowait(BotEvent(kind="turn_end"))
        elif mtype == "assistant.error":
            target_q.put_nowait(BotEvent(kind="error", error=str(msg.get("error") or "agent_error")))

    async def canvas_state(self, state: dict[str, Any]) -> None:
        if self.connected:
            await self._ws.send_json({"type": "user.canvas", "canvas": state})

    async def notify_barge_in(self) -> None:
        if self.connected:
            try:
                await self._ws.send_json({"type": "user.speech_start"})
            except Exception:
                pass

    async def stream_turn(
        self,
        user_text: str,
        *,
        system_hint: str = "",
        history: list[dict[str, str]] | None = None,
        snapshot_b64: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[BotEvent]:
        if not self.connected:
            yield BotEvent(kind="error", error="No external bot connected to /ws/agent")
            return
        turn_id = uuid.uuid4().hex[:12]
        q: asyncio.Queue[BotEvent] = asyncio.Queue()
        self._turn_queues[turn_id] = q
        try:
            await self._ws.send_json(
                {
                    "type": "user.turn",
                    "turn_id": turn_id,
                    "text": user_text,
                    "social_hint": system_hint,
                    "snapshot_b64": snapshot_b64 or "",
                    "avatar": self.avatar,
                }
            )
            while True:
                if cancel_event and cancel_event.is_set():
                    await self.notify_barge_in()
                    return
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    if not self.connected:
                        yield BotEvent(kind="error", error="external agent disconnected")
                        return
                    continue
                yield ev
                if ev.kind in ("turn_end", "error"):
                    return
        finally:
            self._turn_queues.pop(turn_id, None)


def _configured_key(cfg: dict[str, Any], usual_env: str) -> str:
    """The key a config asks for. One that names its key, even an empty one, is never given the
    environment's: where it points may be a caller's choice, and that key is the box owner's."""
    if "api_key" in cfg:
        return str(cfg.get("api_key") or "")
    return os.environ.get(str(cfg.get("api_key_env") or usual_env), "")


LOCAL_KINDS = ("local", "local-glitter", "local_glitter", "glitter")  # the language model on this box


def on_this_network(base_url: str) -> bool:
    """Whether a model's address is this box or the local network (a self-hosted server, not a cloud API)."""
    host = urllib.parse.urlparse(base_url).hostname or ""
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or addr.is_private


def create_adapter_from_config(cfg: dict[str, Any], *, engine_url: str = "http://127.0.0.1:8791", agent_ws: AgentWSAdapter | None = None) -> BotAdapter:
    kind = str(cfg.get("kind") or "local-glitter").strip().lower()
    sys_prompt = str(cfg.get("system_prompt") or DEFAULT_VOICE_SYSTEM_PROMPT)
    if kind in LOCAL_KINDS:
        return OpenAISSEAdapter(
            base_url=engine_url,
            model=str(cfg.get("model") or "default"),
            system_prompt=sys_prompt,
            temperature=float(cfg.get("temperature", 0.7)),
            max_tokens=int(cfg.get("max_tokens", 256)),
            is_local_glitter=True,
            reasoning_effort=str(cfg.get("reasoning_effort") or "off"),
        )
    if kind in ("openai", "openai-sse", "openai_sse", "hermes", "openclaw", "ollama", "vllm"):
        api_key = _configured_key(cfg, "OPENAI_API_KEY")
        base_url = str(cfg.get("base_url") or "https://api.openai.com/v1")
        adapter = OpenAISSEAdapter(
            base_url=base_url,
            model=str(cfg.get("model") or "gpt-4o-mini"),
            api_key=api_key,
            system_prompt=sys_prompt,
            temperature=float(cfg.get("temperature", 0.7)),
            max_tokens=int(cfg.get("max_tokens", 256)),
        )
        if on_this_network(base_url) and str(cfg.get("reasoning_effort") or "off") == "off":
            # A self-hosted thinking model (Qwen3/Qwen4 on vLLM, SGLang, llama.cpp) thinks before its first word
            # unless its chat template is told not to. A cloud API is sent nothing it may not know, and a server
            # here that turns the field down is asked again without it.
            adapter.default_extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        return adapter
    if kind in ("anthropic", "claude", "claude-api", "claude_api"):
        api_key = _configured_key(cfg, "ANTHROPIC_API_KEY")
        return AnthropicSSEAdapter(
            api_key=api_key,
            model=str(cfg.get("model") or "claude-haiku-5-5"),
            base_url=str(cfg.get("base_url") or "https://api.anthropic.com"),
            system_prompt=sys_prompt,
            max_tokens=int(cfg.get("max_tokens", 320)),
        )
    if kind in ("claude-code", "claude_code"):
        extra = cfg.get("extra_args")
        if isinstance(extra, str):
            extra = shlex.split(extra)
        return ClaudeCodeAdapter(
            binary=str(cfg.get("binary") or "claude"),
            cwd=cfg.get("cwd") or None,
            extra_args=list(extra or []),
            system_prompt=sys_prompt,
        )
    if kind == "codex":
        extra = cfg.get("extra_args")
        if isinstance(extra, str):
            extra = shlex.split(extra)
        return CodexAdapter(
            binary=str(cfg.get("binary") or "codex"),
            cwd=cfg.get("cwd") or None,
            extra_args=list(extra or []),
            system_prompt=sys_prompt,
        )
    if kind in ("agent-ws", "agent_ws", "agent", "ws"):
        return agent_ws if agent_ws is not None else AgentWSAdapter()
    if kind == "enntity-runtime-lite":
        from .runtime_lite import LiteAdapter

        return LiteAdapter(cfg["presentation"], engine_url, registration=cfg.get("_registration"))
    if kind in ("enntity-runtime", "enntity_runtime", "enntity"):
        from .call_contract import Caller
        from .enntity_runtime import TOKEN_ENV, EnntityRuntimeAdapter, runtime_command_from_env

        if isinstance(cfg.get("_registration"), Caller):  # nothing of this machine's goes to a caller
            return EnntityRuntimeAdapter(registration=cfg["_registration"], presentation=cfg["presentation"])

        return EnntityRuntimeAdapter(
            command=runtime_command_from_env(), registration=cfg.get("_registration"),
            url=str(cfg.get("runtime_url") or ""),
            # the environment's token is for the local Runtime only, never an address a caller supplies
            token=str(cfg.get("api_key") or ("" if cfg.get("runtime_url") else os.environ.get(TOKEN_ENV, ""))),
            presentation=cfg.get("presentation") or None,
        )
    if kind == "echo":
        return EchoAdapter()
    raise ValueError(f"Unsupported bot adapter kind: {kind}")
