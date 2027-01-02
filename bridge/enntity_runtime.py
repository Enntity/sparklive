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
import contextlib
import json
import os
import shlex
import uuid
from .call_contract import HELLO, CONTRACT, Caller
from typing import Any, AsyncIterator

from .canvas import CONTRACT as CANVAS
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
        # In its own words, for a gesture the avatar is still to learn.
        return BotEvent(kind="direct", gesture=name, text=str(action.get("description") or "")[:600],
                        meta={"avatarAction": action})
    if kind == "forget":
        return BotEvent(kind="forget", gesture=name, meta={"avatarAction": action})
    if kind == "dream":
        return BotEvent(kind="direct", scene=name, text=str(action.get("description") or "")[:600], meta={"avatarAction": action})
    if kind in ("emotion", "idle"):
        return BotEvent(kind="direct", mood=name, meta={"avatarAction": action})
    return None


SNAPSHOT = "enntity/perception/snapshot"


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
        registration=None,
    ) -> None:
        self.registration = registration
        self._turn_id = self._last_turn = ""
        self.on_job = None
        self.on_look = None  # what its caller's camera shows, or it itself: a JPEG in base64
        self.sees = False
        self._looks: set[asyncio.Task] = set()
        self.policy = dict(CONTRACT["policy"]["persistent"], retainTranscript=not registration)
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
        self._one_turn = asyncio.Lock()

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
        meta = update.get("_meta") or {}
        job = meta.get(CONTRACT["job"]) or (update.get("job") if update.get("sessionUpdate") == "lite_job" else None)
        if isinstance(job, dict):
            if self.on_job and job.get("stage") and (job.get("id") or update.get("sessionUpdate") == "lite_job"):
                self.on_job(job)
            return
        if meta.get(CANVAS["meta"]) and self.on_canvas:
            self.on_canvas(meta[CANVAS["meta"]])
            return
        aside = meta.get("enntity/unprompted")
        if isinstance(aside, dict):
            if self.on_unprompted and (text := str(aside.get("text") or "").strip()):
                self.on_unprompted(text, str(aside.get("tone") or ""))
            return
        if self._updates is None or (self._turn_id and (self.registration or self.policy["preview"] == "draft")
                                     and meta.get(CONTRACT["turn"]) != self._turn_id):
            late = avatar_action_to_event(meta.get(CONTRACT["action"]))
            if late and late.scene and self.on_dream:  # its words were out already, and it makes them true
                self.on_dream(late.scene, late.text)
            return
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
                        data = msg.get("params") or {}
                        if not self._session_id or data.get("sessionId", None if self.registration else self._session_id) != self._session_id:
                            continue
                        update = data.get("update") or {}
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
        elif msg["method"] == SNAPSHOT and self.on_look and not isinstance(self.registration, Caller):
            # Not awaited here: what follows is read meanwhile.
            self._looks.add(task := asyncio.create_task(self._look(msg)))
            task.add_done_callback(self._looks.discard)
        else:
            await self._send({"id": msg["id"], "error": {"code": -32601, "message": "not supported by SparkLive"}})

    async def _look(self, msg: dict[str, Any]) -> None:
        params = msg.get("params") or {}
        with contextlib.suppress(ConnectionError):
            try:
                mine = params.get("sessionId") == self._session_id
                jpeg = await self.on_look(params.get("camera") == "self") if mine else None
            except Exception as exc:
                print(f"[call] no picture: {exc}", flush=True)
                jpeg = None
            await self._send({"id": msg["id"], "result": {"ok": True, "jpegBase64": jpeg} if jpeg else {"ok": False, "cameraOff": True}})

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
            if self.registration:
                self.registration.route_check("runtime", self.url, self.command)
                if (self.presentation or {}).get("avatar", {}).get("packId") != self.registration.pack:
                    raise ConnectionError("Pack registration mismatch")
            if isinstance(self.registration, Caller):
                self._ws = self.registration.join()
            elif self.url:
                self._http = aiohttp.ClientSession()
                headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
                self._ws = await self._http.ws_connect(self.url, headers=headers, heartbeat=20.0, max_msg_size=32 * 1024 * 1024)
            elif self.command:
                self._proc = await asyncio.create_subprocess_exec(
                    *self.command,
                    env=({**getattr(self, "child_env", os.environ),
                          "ENNTITY_CALL_BINDING": str(self.registration.path)}
                         if self.registration else getattr(self, "child_env", None)),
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
            if self.registration:
                meta[HELLO] = self.registration.offer()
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
                        "clientCapabilities": {HELLO: 1, **({SNAPSHOT: 1} if self.on_look and not isinstance(self.registration, Caller) else {})},
                        "_meta": meta,
                    },
                ),
                timeout=self.connect_timeout,
            )
            imeta = init.get("_meta") or {}
            hello = imeta.get(HELLO)
            try:
                if self.registration:
                    self.registration.verify(meta[HELLO], imeta)
                if hello is not None:
                    if not isinstance(hello, dict) or hello.get("version") != CONTRACT["version"]:
                        raise ConnectionError("Unsupported call protocol")
                    expected = self.policy["disconnect"]
                    if hello.get("disconnect") != expected:
                        raise ConnectionError("Unexpected runtime lifecycle")
                    if self.registration:
                        self.policy = {k: hello[k] for k in self.policy}
                    else:
                        self.policy["preview"] = hello.get("preview", "none")
            except Exception:
                await self.close()
                raise
            self.sees = not self.policy["exclusive"] or bool(
                ((init.get("agentCapabilities") or {}).get("promptCapabilities") or {}).get("image"))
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
            await asyncio.gather(reader, return_exceptions=True)
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        if self._http is not None:
            await self._http.close()
        if self._proc is not None and self._proc.returncode is None:
            # Let the child read the final heard/cancel notification before teardown.
            # A successful pipe drain only means the OS accepted the bytes.
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=.20)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    self._proc.terminate()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        self._proc.kill()
        self._ws = self._http = self._proc = None
        self._session_id = ""

    # ---- turns -------------------------------------------------------------------------------

    @staticmethod
    def _there(scene="", canvas=None, gesture=None, lull=0, **_) -> dict:
        """What the caller has in front of them, for a mind that is about to answer them, or for how long nobody has
        spoken, for one that may."""
        return {k: v for k, v in (("sparklive/scene", (scene or "")[:400]), (CANVAS["meta"], canvas), ("sparklive/gesture", gesture),
                                  ("sparklive/lull", lull)) if v}

    async def preview(self, text: str, *, turn_id: str = "", person=None, **there) -> dict:
        """A private projection, never a prompt. Old runtimes stay commit-only."""
        await self._connect()
        if self.policy["preview"] != "readonly" or "voicePreview" not in self.info.get("features", ()):
            return {}
        meta = self._there(**there)
        if person and self.registration:
            meta["sparklive/perception"] = {"version": 1, "person": person, "cues": []}
        response = await asyncio.wait_for(await self._rpc(
            CONTRACT["preview"], {"sessionId": self._session_id, "text": text,
                                  "_meta": {**({CONTRACT["turn"]: turn_id} if turn_id else {}), **meta}}), timeout=1.6)
        return response.get("opening") or {}

    async def _ready(self):
        await self._connect()

    async def _control(self, op: str, turn_id: str, **meta: str) -> None:
        if self.connected:
            params = {"sessionId": self._session_id}
            if turn_id:
                params["_meta"] = {CONTRACT["turn"]: turn_id, **meta}
            await self._send({"method": "session/" + op, "params": params})

    async def cancel_preview(self, turn_id: str) -> None:
        if self.registration and self.policy.get("preview") == "readonly" and turn_id:
            await self._control("cancel", turn_id)

    async def notify_barge_in(self) -> None:
        try:
            await self._control("cancel", self._turn_id)
        except ConnectionError:
            pass

    async def note_heard(self, text: str) -> None:
        if self._last_turn and self.policy["exclusive"]:
            with contextlib.suppress(ConnectionError):
                await self._control("cancel", self._last_turn, **{"sparklive/heard": text})

    async def stream_turn(
        self, user_text: str, *, system_hint: str = "", history=None, snapshot_b64=None,
        cancel_event=None, commit_event=None, profile=None, **kwargs,
    ) -> AsyncIterator[BotEvent]:
        tasks = []
        done = None
        mine = False
        turn_id = kwargs.get("preview_turn_id") or uuid.uuid4().hex
        updates = asyncio.Queue()

        async def control(event, op):
            await event.wait()
            if self._turn_id != turn_id:
                return
            if op == "cancel":
                updates.put_nowait(None)
            elif not (cancel_event and cancel_event.is_set()):
                self._last_turn = turn_id
                await self._control(op, turn_id)

        try:
            await self._ready()
            try:  # the one it replaces may still be closing
                mine = await asyncio.wait_for(self._one_turn.acquire(), CANCEL_GRACE_S + 0.5)
            except asyncio.TimeoutError:
                raise RuntimeError("Call already active") from None
            if cancel_event and cancel_event.is_set():
                return
            self._turn_id, self._updates = turn_id, updates
            draft = commit_event is not None and not commit_event.is_set()
            if not draft:
                self._last_turn = turn_id
            if draft and self.policy["preview"] != "draft":
                raise ValueError("Tentative prompts are disabled")
            prompt = [{"type": "text", "text": user_text}]
            if snapshot_b64 and self.sees:
                data = snapshot_b64.split(",", 1)[-1] if snapshot_b64.startswith("data:") else snapshot_b64
                prompt.append({"type": "image", "mimeType": "image/jpeg", "data": data})
            meta = {CONTRACT["turn"]: turn_id}
            if self.policy["preview"] == "draft":
                meta[CONTRACT["draft"]] = draft
            if self.policy["callerNotes"]:
                meta["enntity/profile"] = profile
            if system_hint:
                meta["sparklive/delivery"] = system_hint
            if observations := getattr(system_hint, "observations", None):
                meta["sparklive/perception"] = observations
            meta.update(self._there(**kwargs))
            done = await self._rpc("session/prompt", {"sessionId": self._session_id, "prompt": prompt, "_meta": meta})
            done.add_done_callback(lambda _: updates.put_nowait(None))
            if draft:
                tasks.append(asyncio.create_task(control(commit_event, "commit")))
            if cancel_event:
                tasks.append(asyncio.create_task(control(cancel_event, "cancel")))
            async for event in self._consume(updates, done, cancel_event):
                yield event
        except Exception as exc:
            yield BotEvent(kind="error", error=f"Enntity Runtime: {exc or exc.__class__.__name__}")
        finally:
            try:
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if self._turn_id == turn_id:
                    self._updates, self._turn_id = None, ""
                    if done and not done.done():
                        done.cancel()
                        await self._control("cancel", turn_id)
            finally:
                if mine:
                    self._one_turn.release()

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
                    0.001, CANCEL_GRACE_S - (loop.time() - cancelled_at))) if cancelled_at else await asyncio.wait_for(updates.get(), 33 if self.policy["exclusive"] else None)
                if update is None:
                    continue
            except asyncio.TimeoutError:
                if not cancelled_at:
                    raise
                continue
            if cancelled_at or update.get("sessionUpdate") not in ("agent_message_chunk", "tool_call_update"):
                continue
            umeta = update.get("_meta") or {}
            tool = umeta.get(CONTRACT["tool"]) or umeta.get("enntity/liteTool")
            if isinstance(tool, dict):
                yield BotEvent(kind="call_tool", meta=tool)
            direct = avatar_action_to_event(umeta.get(CONTRACT["action"]))
            if direct is not None:
                yield direct
            content = update.get("content")
            text = content.get("text") if isinstance(content, dict) and content.get("type") == "text" else ""
            if update["sessionUpdate"] == "agent_message_chunk" and text and not umeta.get("enntity/replaceText"):
                tone = umeta.get("enntity/voiceTone")
                opening = umeta.get("enntity/toolOpening")
                hint = {"opening": opening} if getattr(self, "autonomic", False) and opening in (
                    "generate_image", "generate_video", "research", "workspace_shell", "restyle_chart", "chart", "sample_palette") else {}
                yield BotEvent(kind="text_delta", text=text, tone=tone if isinstance(tone, str) else "", meta=hint)
            if umeta.get("enntity/speechComplete"):
                yield BotEvent(kind="speech_complete")
        if not cancelled_at and done.exception() is not None:
            yield BotEvent(kind="error", error=f"Enntity Runtime: {done.exception()}")
            return
        if cancelled_at and self.policy["preview"] == "draft":
            return
        yield BotEvent(kind="turn_end")
