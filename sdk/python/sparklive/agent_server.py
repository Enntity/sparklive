# SPDX-License-Identifier: Apache-2.0
"""Connect ANY custom Python bot (Hermes, LangGraph, PydanticAI, custom LLM loop) to SparkLive
over the thin 5-event bidirectional `/ws/agent` protocol with instant barge-in cancellation.

Example (~12 lines):
    import asyncio
    from sparklive import SparkLiveAgent, TurnContext

    agent = SparkLiveAgent("ws://127.0.0.1:8790/ws/agent", name="my-personal-bot")

    @agent.on_turn
    async def handle(ctx: TurnContext):
        await ctx.direct(mood="curious")
        async for token in my_bot_stream(ctx.text, social_hint=ctx.social_hint):
            if ctx.cancelled:
                return
            await ctx.emit_text(token)

    asyncio.run(agent.run_forever())
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Awaitable, Callable


@dataclass
class TurnContext:
    turn_id: str
    text: str
    social_hint: str = ""
    snapshot_b64: str = ""
    _send: Callable[[dict[str, Any]], Awaitable[None]] = field(repr=False, default=None)  # type: ignore[assignment]
    _cancel_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    async def emit_text(self, delta: str, *, tone: str = "") -> None:
        if not delta or self.cancelled:
            return
        await self._send({"type": "assistant.text_delta", "turn_id": self.turn_id, "text": delta, "tone": tone})

    async def direct(self, *, mood: str = "", gesture: str = "") -> None:
        if self.cancelled:
            return
        await self._send({"type": "assistant.direct", "turn_id": self.turn_id, "mood": mood, "gesture": gesture})

    async def show_overlay(self, image: Path | bytes, *, caption: str = "") -> None:
        if self.cancelled:
            return
        raw = image.read_bytes() if isinstance(image, Path) else image
        await self._send(
            {
                "type": "assistant.overlay",
                "turn_id": self.turn_id,
                "image_b64": base64.b64encode(raw).decode("ascii"),
                "caption": caption,
            }
        )

    async def clear_overlay(self) -> None:
        await self._send({"type": "assistant.clear_overlay", "turn_id": self.turn_id})

    async def canvas(self, op: str = "show", **command: Any) -> None:
        """Show something beside the avatar or in its picture, change it or hide it. See docs/CANVAS.md."""
        await self._send({"type": "assistant.canvas", "turn_id": self.turn_id, "canvas": {"op": op, **command}})


class SparkLiveAgent:
    """Bidirectional WebSocket connector for external Python bots (`ws://<host>:8790/ws/agent`)."""

    def __init__(self, ws_url: str = "ws://127.0.0.1:8790/ws/agent", *, name: str = "python-bot", token: str = "") -> None:
        normalized = ws_url.strip().rstrip("/")
        if normalized.startswith("http://"):
            normalized = "ws://" + normalized[len("http://") :]
        elif normalized.startswith("https://"):
            normalized = "wss://" + normalized[len("https://") :]
        if "/ws/agent" not in normalized:
            normalized = f"{normalized}/ws/agent"
        self.ws_url = normalized
        self.name = name
        self.token = token
        self._handler: Callable[[TurnContext], Awaitable[None]] | None = None
        self._active_ctx: TurnContext | None = None
        self._active_task: asyncio.Task | None = None

    def on_turn(self, fn: Callable[[TurnContext], Awaitable[None]]) -> Callable[[TurnContext], Awaitable[None]]:
        self._handler = fn
        return fn

    async def _run_turn(self, ctx: TurnContext) -> None:
        assert self._handler is not None
        try:
            await self._handler(ctx)
            if not ctx.cancelled:
                await ctx._send({"type": "assistant.turn_end", "turn_id": ctx.turn_id})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            try:
                await ctx._send({"type": "assistant.error", "turn_id": ctx.turn_id, "error": str(exc)})
            except Exception:
                pass

    async def run_once(self) -> None:
        import aiohttp

        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        sep = "&" if "?" in self.ws_url else "?"
        url = f"{self.ws_url}{sep}name={self.name}"
        async with aiohttp.ClientSession() as sess:
            async with sess.ws_connect(url, headers=headers, heartbeat=20.0) as ws:
                await ws.send_json({"type": "agent.hello", "name": self.name})
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    data = json.loads(msg.data)
                    mtype = data.get("type")
                    if mtype == "user.speech_start":
                        if self._active_ctx is not None:
                            self._active_ctx._cancel_event.set()
                        if self._active_task and not self._active_task.done():
                            self._active_task.cancel()
                    elif mtype == "user.turn" and self._handler is not None:
                        if self._active_ctx is not None:
                            self._active_ctx._cancel_event.set()
                        if self._active_task and not self._active_task.done():
                            self._active_task.cancel()
                        ctx = TurnContext(
                            turn_id=str(data.get("turn_id") or ""),
                            text=str(data.get("text") or ""),
                            social_hint=str(data.get("social_hint") or ""),
                            snapshot_b64=str(data.get("snapshot_b64") or ""),
                            _send=ws.send_json,
                        )
                        self._active_ctx = ctx
                        self._active_task = asyncio.create_task(self._run_turn(ctx))

    async def run_forever(self, reconnect_delay_s: float = 2.0) -> None:
        while True:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(reconnect_delay_s)
