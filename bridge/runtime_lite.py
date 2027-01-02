# SPDX-License-Identifier: Apache-2.0
"""Local, call-scoped ACP transport for Enntity Runtime Lite."""
from __future__ import annotations

import asyncio
import os
import shlex
from typing import Any

from .adapters import READ_AHEAD_S
from .call_contract import CONTRACT
from .enntity_runtime import EnntityRuntimeAdapter


def avatars() -> set[str]:
    """The avatars the operator gave Runtime Lite, separated by commas. All of them when there is no list."""
    return {name.strip() for name in os.environ.get("SPARKLIVE_LITE_AVATAR", "").split(",")} - {""}


def enabled(avatar: str) -> bool:
    return bool(os.environ.get("SPARKLIVE_LITE_CMD")) and avatar in (avatars() or {avatar})


def command() -> list[str]:
    return shlex.split(os.environ["SPARKLIVE_LITE_CMD"])


class LiteAdapter(EnntityRuntimeAdapter):
    name = "enntity-runtime-lite"
    is_local_glitter = True
    supports_warm = True

    def __init__(self, presentation: dict[str, Any], engine_url: str, *, registration=None):
        avatar = presentation["avatar"]
        if not enabled(avatar["packId"]):
            raise ValueError("Runtime Lite is not configured for this avatar")
        delivery = os.environ.get("SPARKLIVE_LITE_DELIVERY", "autonomic")
        self.autonomic = delivery == "autonomic"
        # Configured for this adapter's single opted-in avatar. Uncalibrated
        # avatars keep their existing anchor even when a cue is present.
        self.expressive_registers = frozenset(
            key.strip() for key in os.environ.get("SPARKLIVE_LITE_REGISTERS", "").split(",")
        ) & {"playful", "curious", "excited", "soft", "thoughtful"}
        self.casual = self.autonomic or delivery == "casual"
        super().__init__(
            command=command(),
            presentation={**presentation, "avatar": {**avatar, "continuousPresence": False},
                          "litePalette": True},
            connect_timeout=4.0, registration=registration,
        )
        self.policy = dict(CONTRACT["policy"]["session"])
        self.child_env = {k: os.environ[k] for k in (
            "SPARKLIVE_CONFERENCE", "SPARKLIVE_SHARED_CALL", "SPARKLIVE_PERCEPTION", "PATH", "HOME", "LANG", "LITE_MEMORY", "LITE_MODEL", "LITE_TOOLS", "LITE_IMAGES",
            "LITE_WEB_KEY_FILE", "LITE_WEB_BASE", "LITE_WORKSPACE_IMAGE",
        ) if k in os.environ}
        self.child_env["LITE_MODEL_BASE"] = engine_url.rstrip("/") + "/v1"
        if registration:
            self.child_env["ENNTITY_CALL_BINDING"] = str(registration.path)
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

    async def close(self) -> None:
        self.on_job = None
        await super().close()

    def runtime_status(self) -> dict[str, Any]:
        return {**super().runtime_status(), "name": self.name, "runtime": "lite"}

    async def _ready(self) -> None:
        await self._connect()
        if "liteDrafts" not in self.info["features"]:
            raise ConnectionError("Lite draft protocol unavailable")

    async def pause_request(self, op: str, token: str = "", *, failed: str = "") -> dict[str, Any]:
        if not self.connected or "callPause" not in self.info.get("features", ()):
            return {}
        params = {"sessionId": self._session_id, "id": token, **({"failed": failed} if failed else {})}
        return await asyncio.wait_for(await self._rpc("session/" + op, params), 4.2)

    async def warm_prefix(self, **kwargs: Any) -> bool:
        try:
            await self._ready()
            result = await asyncio.wait_for(await self._rpc("session/warm", {
                "sessionId": self._session_id, "_meta": {
                    key: kwargs[name] for key, name in (
                        ("enntity/profile", "profile"), ("sparklive/scene", "scene"), ("enntity/canvas", "canvas")) if kwargs.get(name)}}), READ_AHEAD_S)
            return bool(result.get("ok"))
        except Exception:
            return False
