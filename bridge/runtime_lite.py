# SPDX-License-Identifier: Apache-2.0
"""Local, call-scoped ACP transport for Enntity Runtime Lite."""
from __future__ import annotations

import asyncio
import os
import shlex
import uuid
from typing import Any, AsyncIterator

from .adapters import BotEvent
from .enntity_runtime import EnntityRuntimeAdapter, avatar_action_to_event


def enabled(avatar: str) -> bool:
    return bool(avatar and avatar == os.environ.get("SPARKLIVE_LITE_AVATAR") and os.environ.get("SPARKLIVE_LITE_CMD"))


class LiteAdapter(EnntityRuntimeAdapter):
    name = "enntity-runtime-lite"
    is_lite = True
    is_local_glitter = True
    supports_warm = True

    def __init__(self, presentation: dict[str, Any], engine_url: str):
        avatar = presentation["avatar"]
        if not enabled(avatar["packId"]):
            raise ValueError("Runtime Lite is not configured for this avatar")
        delivery = os.environ.get("SPARKLIVE_LITE_DELIVERY")
        self.autonomic = delivery == "autonomic"
        # Configured for this adapter's single opted-in avatar. Uncalibrated
        # avatars keep their existing anchor even when a cue is present.
        self.expressive_registers = frozenset(
            key.strip() for key in os.environ.get("SPARKLIVE_LITE_REGISTERS", "").split(",")
        ) & {"playful", "curious", "excited", "soft", "thoughtful"}
        self.casual = self.autonomic or delivery == "casual"
        super().__init__(
            command=shlex.split(os.environ["SPARKLIVE_LITE_CMD"]),
            presentation={**presentation, "avatar": {**avatar, "continuousPresence": False},
                          "litePalette": True, "liteDelivery": "casual" if self.casual else "default",
                          "liteAutonomic": self.autonomic},
            connect_timeout=4.0,
        )
        self.child_env = {k: os.environ[k] for k in (
            "PATH", "HOME", "LANG", "LITE_MEMORY", "LITE_MODEL", "LITE_TOOLS", "LITE_IMAGES",
            "LITE_WEB_KEY_FILE", "LITE_WEB_BASE", "LITE_WORKSPACE_IMAGE",
        ) if k in os.environ}
        self.child_env["LITE_MODEL_BASE"] = engine_url.rstrip("/") + "/v1"
        self._turn_id = ""
        self.on_job = None

    async def authorize(self, callback: Any) -> bool:
        await self._ready()
        result = await asyncio.wait_for(await self._rpc("session/authorize", {
            "sessionId": self._session_id, "_meta": {"enntity/tools": True},
        }), 4)
        if result.get("enabled"):
            self.on_job = callback
            return True
        return False

    async def control_job(self, op: str, data: dict[str, Any]) -> dict[str, Any]:
        if not self.on_job or not self.connected:
            return {}
        return await asyncio.wait_for(await self._rpc("session/" + op, {
            "sessionId": self._session_id, "data": data,
        }), 6)

    def _session_update(self, update: dict[str, Any]) -> None:
        if update.get("sessionUpdate") == "lite_job":
            if self.on_job and isinstance(update.get("job"), dict):
                self.on_job(update["job"])
            return
        super()._session_update(update)

    async def close(self) -> None:
        self.on_job = None
        await super().close()

    def runtime_status(self) -> dict[str, Any]:
        return {**super().runtime_status(), "name": self.name, "runtime": "lite"}

    async def _ready(self) -> None:
        await self._connect()
        if "liteDrafts" not in self.info["features"]:
            raise ConnectionError("Lite draft protocol unavailable")

    async def warm_prefix(self, **kwargs: Any) -> bool:
        try:
            await self._ready()
            result = await asyncio.wait_for(await self._rpc("session/warm", {"sessionId": self._session_id}), 3)
            return bool(result.get("ok"))
        except Exception:
            return False

    async def _control(self, op: str, turn_id: str) -> None:
        if self.connected and turn_id:
            await self._send({"method": "session/" + op, "params": {
                "sessionId": self._session_id, "_meta": {"enntity/turnId": turn_id},
            }})

    async def notify_barge_in(self) -> None:
        try:
            await self._control("cancel", self._turn_id)
        except ConnectionError:
            pass

    async def stream_turn(
        self, user_text: str, *, system_hint: str = "", cancel_event: asyncio.Event | None = None,
        commit_event: asyncio.Event | None = None, profile: str | None = None, **kwargs: Any,
    ) -> AsyncIterator[BotEvent]:
        turn_id = uuid.uuid4().hex
        updates = asyncio.Queue()
        controls = []
        done = None

        async def control(event: asyncio.Event, op: str) -> None:
            await event.wait()
            if op == "commit" and cancel_event and cancel_event.is_set():
                return
            await self._control(op, turn_id)

        try:
            await self._ready()
            if cancel_event and cancel_event.is_set():
                return
            self._updates = updates
            self._turn_id = turn_id
            draft = commit_event is not None and not commit_event.is_set()
            done = await self._rpc("session/prompt", {
                "sessionId": self._session_id, "prompt": [{"type": "text", "text": user_text}],
                "_meta": {"enntity/turnId": turn_id, "enntity/draft": draft,
                          "enntity/profile": profile, "sparklive/delivery": system_hint},
            })
            done.add_done_callback(lambda fut: updates.put_nowait(None))
            if draft:
                controls.append(asyncio.create_task(control(commit_event, "commit")))
            if cancel_event:
                controls.append(asyncio.create_task(control(cancel_event, "cancel")))
            while True:
                update = await asyncio.wait_for(updates.get(), timeout=33)
                if update is None:
                    break
                meta = update.get("_meta", {})
                if meta.get("enntity/turnId") != turn_id or (cancel_event and cancel_event.is_set()):
                    continue
                if meta.get("enntity/speechComplete"):
                    yield BotEvent(kind="speech_complete")
                if tool := meta.get("enntity/liteTool"):
                    yield BotEvent(kind="lite_tool", meta=tool)
                if direct := avatar_action_to_event(meta.get("enntity/avatarAction")):
                    yield direct
                if update.get("sessionUpdate") == "agent_message_chunk":
                    text = update.get("content", {}).get("text")
                    if text:
                        opening = meta.get("enntity/toolOpening")
                        hint = {"opening": opening} if self.autonomic and opening in (
                            "generate_image", "research", "workspace_shell", "restyle_chart"
                        ) else {}
                        yield BotEvent(kind="text_delta", text=text, meta=hint)
            if done.result().get("stopReason") != "cancelled":
                yield BotEvent(kind="turn_end")
        except Exception as exc:
            yield BotEvent(kind="error", error=f"Runtime Lite: {exc or exc.__class__.__name__}")
        finally:
            for task in controls:
                task.cancel()
            if self._turn_id == turn_id:
                self._updates = None
                self._turn_id = ""
            if done and not done.done():
                done.cancel()
                try:
                    await self._control("cancel", turn_id)
                except ConnectionError:
                    pass
