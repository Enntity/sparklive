# SPDX-License-Identifier: Apache-2.0
"""Enntity Runtime as an avatar's mind.

The Runtime's client contract is the Agent Client Protocol: newline-delimited JSON-RPC, carried
over the stdio of `enn acp` (local or through ssh) or over a WebSocket that relays the same frames.
SparkLive joins as a voice client. The Runtime stays the only owner of identity, memory, sessions
and voice preference: this adapter sends what the person said and performs what comes back
(speech text and `enntity/avatarAction` body language). It keeps no history of its own.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
from typing import Any, AsyncIterator

from .adapters import BotAdapter, BotEvent

try:
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

ACP_PROTOCOL_VERSION = 1
COMMAND_ENV = "SPARKLIVE_ENNTITY_RUNTIME_CMD"
TOKEN_ENV = "ENNTITY_RUNTIME_TOKEN"
CANCEL_GRACE_S = 2.0  # how long an interrupted turn may take to acknowledge before the call moves on


def runtime_command_from_env() -> list[str]:
    """The command is operator configuration only. It is never accepted over HTTP."""
    return shlex.split(os.environ.get(COMMAND_ENV, ""))


def avatar_action_to_event(action: Any) -> BotEvent | None:
    """Map the Runtime's semantic avatar command onto the live engine's mood and gesture."""
    if not isinstance(action, dict):
        return None
    kind = str(action.get("action") or "").strip().lower()
    name = str(action.get("name") or "").strip().lower()
    if not name or kind in ("", "none"):
        return None
    if kind == "gesture":
        return BotEvent(kind="direct", gesture=name, meta={"avatarAction": action})
    if kind in ("emotion", "idle"):
        return BotEvent(kind="direct", mood=name, meta={"avatarAction": action})
    return None


class EnntityRuntimeAdapter(BotAdapter):
    name = "enntity-runtime"

    def __init__(
        self,
        *,
        command: list[str] | None = None,
        url: str = "",
        token: str = "",
        presentation: dict[str, Any] | None = None,
        connect_timeout: float = 30.0,
    ) -> None:
        self.command = list(command or [])
        self.url = url.strip()
        self.token = token.strip()
        self.presentation = presentation
        self.connect_timeout = connect_timeout
        self.info: dict[str, Any] = {}
        self._proc: asyncio.subprocess.Process | None = None
        self._http: Any = None
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._session_id = ""
        self._updates: asyncio.Queue[dict[str, Any]] | None = None
        self._connect_lock = asyncio.Lock()

    # ---- transport ---------------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        if not self._session_id or self._reader is None or self._reader.done():
            return False
        return (self._proc is not None and self._proc.returncode is None) or (self._ws is not None and not self._ws.closed)

    def runtime_status(self) -> dict[str, Any]:
        return {"connected": self.connected, "runtime": "enntity", "name": "enntity-runtime", **self.info}

    async def _send(self, message: dict[str, Any]) -> None:
        line = json.dumps({"jsonrpc": "2.0", **message})
        if self._ws is not None:
            await self._ws.send_str(line)
        elif self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(line.encode("utf-8") + b"\n")
            await self._proc.stdin.drain()
        else:
            raise ConnectionError("Enntity Runtime is not connected")

    async def _frames(self) -> AsyncIterator[str]:
        if self._ws is not None:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    for line in str(msg.data).splitlines():
                        yield line
        elif self._proc is not None and self._proc.stdout is not None:
            while True:
                raw = await self._proc.stdout.readline()
                if not raw:
                    return
                yield raw.decode("utf-8", errors="replace")

    def _session_update(self, update: dict[str, Any]) -> None:
        if self._updates is not None:
            self._updates.put_nowait(update)

    async def _read_loop(self) -> None:
        try:
            async for line in self._frames():
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "method" in msg and "id" in msg:
                    await self._answer_request(msg)
                elif "method" in msg:
                    if msg["method"] == "session/update":
                        update = (msg.get("params") or {}).get("update") or {}
                        self._session_update(update)
                elif msg.get("id") in self._pending:
                    fut = self._pending.pop(msg["id"])
                    if not fut.done():
                        if msg.get("error"):
                            fut.set_exception(RuntimeError(str((msg["error"] or {}).get("message") or "Runtime error")))
                        else:
                            fut.set_result(msg.get("result") or {})
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("Enntity Runtime disconnected"))
            self._pending.clear()
            self._session_id = ""

    async def _answer_request(self, msg: dict[str, Any]) -> None:
        # A call has no review surface, so a permission request is declined, never granted.
        if msg["method"] == "session/request_permission":
            await self._send({"id": msg["id"], "result": {"outcome": {"outcome": "cancelled"}}})
        else:
            await self._send({"id": msg["id"], "error": {"code": -32601, "message": "not supported by SparkLive"}})

    async def _rpc(self, method: str, params: dict[str, Any]) -> asyncio.Future:
        self._next_id += 1
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[self._next_id] = fut
        await self._send({"id": self._next_id, "method": method, "params": params})
        return fut

    async def _connect(self) -> None:
        async with self._connect_lock:
            if self.connected:
                return
            await self.close()
            if self.url:
                self._http = aiohttp.ClientSession()
                headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
                self._ws = await self._http.ws_connect(self.url, headers=headers, heartbeat=20.0, max_msg_size=32 * 1024 * 1024)
            elif self.command:
                self._proc = await asyncio.create_subprocess_exec(
                    *self.command,
                    env=getattr(self, "child_env", None),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    limit=32 * 1024 * 1024,
                )
            else:
                raise ConnectionError(f"no Enntity Runtime configured: set a Runtime URL or {COMMAND_ENV}")
            self._reader = asyncio.create_task(self._read_loop())
            meta: dict[str, Any] = {
                "enntity/transport": "voice",
                "enntity/voiceProcessing": {"version": 1, "input": "stt", "output": "tts", "location": "local"},
            }
            if self.token:
                meta["enntity/authToken"] = self.token
            if self.presentation:
                meta["enntity/presentation"] = self.presentation
            init = await asyncio.wait_for(
                await self._rpc(
                    "initialize",
                    {
                        "protocolVersion": ACP_PROTOCOL_VERSION,
                        "clientInfo": {"name": "sparklive", "title": "SparkLive"},
                        "clientCapabilities": {},
                        "_meta": meta,
                    },
                ),
                timeout=self.connect_timeout,
            )
            imeta = init.get("_meta") or {}
            api = imeta.get("enntity/clientApi") or {}
            if int(api.get("version") or 1) > 1:
                raise ConnectionError("this Enntity Runtime speaks a newer client API than SparkLive understands")
            self.info = {
                "entity": str(imeta.get("enntity/entityName") or (init.get("agentInfo") or {}).get("title") or ""),
                "entity_id": str(imeta.get("enntity/entityId") or ""),
                "release": str(imeta.get("enntity/runtimeRelease") or ""),
                "classifier": api.get("callClassifier", "qwen4-bank2"),
                "features": sorted(k for k, v in (api.get("features") or {}).items() if v),
            }
            created = await asyncio.wait_for(
                await self._rpc("session/new", {"cwd": str(imeta.get("enntity/serverCwd") or "."), "mcpServers": []}),
                timeout=self.connect_timeout,
            )
            self._session_id = str(created.get("sessionId") or "")
            if not self._session_id:
                raise ConnectionError("Enntity Runtime opened no session")

    async def close(self) -> None:
        reader, self._reader = self._reader, None
        if reader and not reader.done():
            reader.cancel()
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        if self._http is not None:
            await self._http.close()
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._ws = self._http = self._proc = None
        self._session_id = ""

    # ---- turns -------------------------------------------------------------------------------

    async def preview(self, text: str) -> dict:
        """A private projection, never a prompt. Old runtimes stay commit-only."""
        await self._connect()
        if "voicePreview" not in self.info.get("features", ()):
            return {}
        response = await asyncio.wait_for(await self._rpc(
            "enntity/voice/preview", {"sessionId": self._session_id, "text": text}), timeout=1.6)
        return response.get("opening") or {}

    async def notify_barge_in(self) -> None:
        if self.connected:
            try:
                await self._send({"method": "session/cancel", "params": {"sessionId": self._session_id}})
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
        try:
            await self._connect()
        except Exception as exc:
            yield BotEvent(kind="error", error=f"Enntity Runtime: {exc or exc.__class__.__name__}")
            return
        prompt: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        if snapshot_b64:
            data = snapshot_b64.split(",", 1)[1] if snapshot_b64.startswith("data:") and "," in snapshot_b64 else snapshot_b64
            prompt.append({"type": "image", "mimeType": "image/jpeg", "data": data})
        params: dict[str, Any] = {"sessionId": self._session_id, "prompt": prompt}
        if system_hint:
            # How the words were said, as SparkLive heard it. Carried beside the prompt, never inside it.
            params["_meta"] = {"sparklive/delivery": system_hint}
        self._updates = updates = asyncio.Queue()
        try:
            done = await self._rpc("session/prompt", params)
        except Exception as exc:
            yield BotEvent(kind="error", error=f"Enntity Runtime: {exc}")
            return
        # Wake immediately on EOF or cancellation even for an empty final chunk.
        done.add_done_callback(lambda _: updates.put_nowait(None))
        async def wake_on_cancel():
            await cancel_event.wait()
            updates.put_nowait(None)
        watcher = asyncio.create_task(wake_on_cancel()) if cancel_event else None
        try:
            async for event in self._consume(updates, done, cancel_event):
                yield event
        finally:
            if watcher:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    async def _consume(self, updates, done, cancel_event):
        cancelled_at = 0.0
        loop = asyncio.get_running_loop()
        while True:
            if cancel_event and cancel_event.is_set() and not cancelled_at:
                cancelled_at = loop.time()
                await self.notify_barge_in()
            if (updates.empty() and done.done()) or (cancelled_at and loop.time() - cancelled_at > CANCEL_GRACE_S):
                break
            try:
                update = await asyncio.wait_for(updates.get(), timeout=max(
                    0.001, CANCEL_GRACE_S - (loop.time() - cancelled_at))) if cancelled_at else await updates.get()
                if update is None:
                    continue
            except asyncio.TimeoutError:
                continue
            if cancelled_at or update.get("sessionUpdate") not in ("agent_message_chunk", "tool_call_update"):
                continue
            umeta = update.get("_meta") or {}
            direct = avatar_action_to_event(umeta.get("enntity/avatarAction"))
            if direct is not None:
                yield direct
            content = update.get("content")
            text = content.get("text") if isinstance(content, dict) and content.get("type") == "text" else ""
            if update["sessionUpdate"] == "agent_message_chunk" and text and not umeta.get("enntity/replaceText"):
                tone = umeta.get("enntity/voiceTone")
                yield BotEvent(kind="text_delta", text=text, tone=tone if isinstance(tone, str) else "")
            if umeta.get("enntity/speechComplete"):
                yield BotEvent(kind="speech_complete")
        if not cancelled_at and done.exception() is not None:
            yield BotEvent(kind="error", error=f"Enntity Runtime: {done.exception()}")
            return
        yield BotEvent(kind="turn_end")
