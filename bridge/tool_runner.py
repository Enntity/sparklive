# SPDX-License-Identifier: Apache-2.0
"""Barge-in-tolerant background tool execution for SparkLive voice calls.

Design goals:
  1. Decouple tool execution from foreground speaking turns (`VoiceCallBridge._turn_task`):
     a user barge-in stops live TTS and cancels the current spoken reply WITHOUT killing
     running background tools.
  2. Speak-while-working: the mind can stream a natural spoken acknowledgment before emitting
     a tool call, then keep conversing freely while tools execute concurrently in the background.
  3. Live awareness & voice cancellation: every foreground turn receives a compact live snapshot
     of active/recently-completed background tasks so the avatar can answer status questions
     ("still checking...") or cancel a task on request (`cancel_background_task`).
  4. Non-intrusive completion delivery: when a background task finishes, results are queued
     for proactive delivery once the channel is quiet — or folded straight into the next
     foreground turn if the user is already speaking (no redundant double-announcement).
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import inspect
import json
import time
from typing import Any, Awaitable, Callable

from .canvas import CONTRACT as CANVAS

VOICE_BACKGROUND_TOOLS_HINT = (
    "You have background tools that run asynchronously while you keep talking. "
    "When you decide to invoke a tool, first speak a brief, natural one-sentence acknowledgment "
    "(for example, 'Let me check that for you right now.') before the tool call so there is no "
    "awkward silence. Do not narrate JSON or tool syntax. If the user interrupts or changes the "
    "subject while a background task is running, answer them naturally — the task will keep "
    "running unless they explicitly ask you to cancel it."
)

MAX_RESULT_CHARS = 1200


@dataclass
class ToolSpec:
    """Declarative tool registered with `BackgroundToolManager`."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Awaitable[Any] | Any]
    background: bool = True
    timeout_s: float = 45.0

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _on_camera(name: str, description: str, /, **properties: dict[str, Any]) -> dict[str, Any]:
    """A tool for something the caller sees the avatar do. The call carries it out; it never holds up the words."""
    return ToolSpec(name, description, {"type": "object", "properties": properties, "required": list(properties)},
                    handler=lambda _: None).to_openai_schema()


def _words(limit: int, about: str) -> dict[str, Any]:
    return {"type": "string", "maxLength": limit, "description": about}


def gesture_tool(moves: list[str]) -> dict[str, Any]:
    """The tool a mind asks for a gesture with, one the avatar has or one it is to learn."""
    return _on_camera(
        "gesture",
        "Make a gesture on camera when the caller asks for one. You can make any gesture at all. "
        f"You already know: {', '.join(moves) or 'none'}. Any other appears a few seconds after you ask for it.",
        name=_words(40, "Exactly the gesture asked for, in one to three words"),
        description=_words(300, "Under 15 words: what the camera sees you do, such as: "
                           "raises both open hands beside the face and wiggles the fingers, big grin. "
                           "The picture is only your head and shoulders, so hands go up beside or in front of the face"),
    )


def dream_tool(kinds: list[str]) -> dict[str, Any]:
    """The tool a mind changes the picture with: itself elsewhere, a scene to talk over, or home again."""
    about = {"me": "me: you, talking, but in another place, other clothes, other hair, other light, whatever you like. ",
             "scene": "scene: you leave the picture, and any place, creature or story you describe plays as live video while you talk. "}
    return _on_camera(
        "dream",
        "Dream on camera: change what the caller sees, when they ask or when you want to take them somewhere. "
        f"{''.join(about[k] for k in kinds)}home: wake up in your own room, as yourself.",
        comment=_words(140, "What you say as it begins, under 12 words. It drifts in within a few seconds"),
        show={"type": "string", "enum": [*kinds, "home"]},
        description=_words(500, "What the camera sees, in one vivid sentence under 30 words. For me: where you are, what you wear, "
                           "your hair, the light. For scene: the place, who or what is in it and how it moves. Empty for home"),
    )


def canvas_tool() -> dict[str, Any]:
    """The tool a mind that has no canvas of its own to speak of puts something on this one with."""
    limits = CANVAS["limits"]
    return ToolSpec(
        "canvas",
        "Your canvas: a surface beside your picture that the caller sees. Show them anything you can write, change it "
        "while you talk, and take it away when you are done with it. It stays until you do.",
        {"type": "object", "properties": {
            "op": {"type": "string", "enum": CANVAS["ops"]},
            "id": _words(40, "A short name you give it, such as plan. The same name again changes that one. hide without a name clears all"),
            "kind": {"type": "string", "enum": [k for k, v in CANVAS["kinds"].items() if "text" in v["takes"] or k == "link"],
                     "description": "markdown for notes, lists and tables. html for a drawing, diagram, chart, slide or small game: one page "
                                    "with its own SVG, CSS and scripts, no network. link is a card for a web page"},
            "title": _words(limits["title"], "One line above it"),
            "text": _words(limits["text"], "What is in it"),
            "append": {"type": "boolean", "description": "Add the text to what is there"},
            "url": _words(2000, "Only for a link: https"),
            "place": {"type": "string", "enum": [p for p in CANVAS["places"] if p != "video"],
                      "description": "beside: next to you. full: it has the stage, and you are small in the corner"},
            "seconds": {"type": "number", "description": "Only for something that is to go by itself"},
        }, "required": ["op"]},
        handler=lambda _: None).to_openai_schema()


@dataclass
class BackgroundTask:
    """Live state record for one spawned tool invocation."""

    task_id: str
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    status: str = "running"  # "running" | "completed" | "failed" | "cancelled"
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    result_text: str = ""
    error: str = ""
    progress_note: str = ""
    delivery_state: str = "pending"  # "pending" | "delivered" | "suppressed"
    origin_user_text: str = ""
    background: bool = True

    @property
    def elapsed_s(self) -> float:
        end = self.finished_at if self.finished_at > 0.0 else time.time()
        return max(0.0, end - self.started_at)

    def public_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments": self.arguments,
            "status": self.status,
            "elapsed_ms": round(self.elapsed_s * 1000.0, 1),
            "result": self.result_text if self.status == "completed" else "",
            "error": self.error if self.status == "failed" else "",
            "progress": self.progress_note,
            "delivery_state": self.delivery_state,
            "background": self.background,
        }


def _stringify_result(value: Any) -> str:
    if value is None:
        return "ok"
    if isinstance(value, str):
        text = value.strip()
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except TypeError:
            text = str(value)
    if len(text) > MAX_RESULT_CHARS:
        return text[: MAX_RESULT_CHARS - 3] + "..."
    return text


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": s}
    return {}


class BackgroundToolManager:
    """Owns registered tools and barge-in-independent background `asyncio.Task` lifecycles."""

    def __init__(
        self,
        *,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_task_finished: Callable[[BackgroundTask], Awaitable[None]] | None = None,
        max_history: int = 32,
    ) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._tasks: dict[str, BackgroundTask] = {}
        self._handles: dict[str, asyncio.Task[Any]] = {}
        self._order: deque[str] = deque(maxlen=max_history)
        self._seq = 0
        self._on_event = on_event
        self._on_task_finished = on_task_finished

        # Built-in instant task management tools (exposed whenever at least one user tool exists
        # or a background task is active).
        self._builtin_names = frozenset({"list_background_tasks", "cancel_background_task"})
        self._register_builtins()

    def _register_builtins(self) -> None:
        self.register(
            "list_background_tasks",
            "List currently running and recently finished background tasks.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            self._builtin_list,
            background=False,
            timeout_s=2.0,
        )
        self.register(
            "cancel_background_task",
            "Cancel a running background task by task_id (or 'all' to cancel every running task).",
            {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": "The task_id to cancel (e.g. 'task_1') or 'all'.",
                    }
                },
                "required": ["task_id"],
            },
            self._builtin_cancel,
            background=False,
            timeout_s=2.0,
        )

    def _builtin_list(self, _args: dict[str, Any]) -> dict[str, Any]:
        return {"tasks": [t.public_dict() for t in self.list_tasks()]}

    async def _builtin_cancel(self, args: dict[str, Any]) -> dict[str, Any]:
        tid = str(args.get("task_id") or "").strip()
        if tid.lower() == "all":
            n = await self.cancel_all(reason="user_request")
            return {"cancelled_count": n}
        ok = await self.cancel(tid, reason="user_request")
        return {"task_id": tid, "cancelled": ok}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any]], Awaitable[Any] | Any],
        *,
        background: bool = True,
        timeout_s: float = 45.0,
    ) -> ToolSpec:
        spec = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            background=background,
            timeout_s=timeout_s,
        )
        self._specs[name] = spec
        return spec

    def unregister(self, name: str) -> bool:
        if name in self._builtin_names:
            return False
        return self._specs.pop(name, None) is not None

    @property
    def has_user_tools(self) -> bool:
        return any(name not in self._builtin_names for name in self._specs)

    def openai_tools(self) -> list[dict[str, Any]]:
        """OpenAI function schemas; empty when no user tools or active tasks exist."""
        if not self.has_user_tools and not self.running_tasks():
            return []
        return [spec.to_openai_schema() for spec in self._specs.values()]

    def list_tasks(self, *, active_only: bool = False) -> list[BackgroundTask]:
        items = [self._tasks[tid] for tid in self._order if tid in self._tasks]
        if active_only:
            return [t for t in items if t.status == "running"]
        return items

    def running_tasks(self) -> list[BackgroundTask]:
        return self.list_tasks(active_only=True)

    def pending_deliveries(self) -> list[BackgroundTask]:
        return [
            t
            for t in self.list_tasks()
            if t.status in ("completed", "failed") and t.delivery_state == "pending"
        ]

    def mark_delivered(self, task_ids: list[str] | tuple[str, ...]) -> None:
        for tid in task_ids:
            t = self._tasks.get(tid)
            if t is not None and t.delivery_state == "pending":
                t.delivery_state = "delivered"

    def update_progress(self, task_id: str, note: str) -> None:
        t = self._tasks.get(task_id)
        if t is not None and t.status == "running":
            t.progress_note = note[:200]

    def get(self, task_id: str) -> BackgroundTask | None:
        return self._tasks.get(task_id)

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                await self._on_event(payload)
            except Exception:
                pass

    def _next_id(self) -> str:
        self._seq += 1
        return f"task_{self._seq}"

    def _evict_if_needed(self) -> None:
        keep = set(self._order)
        for tid in list(self._tasks.keys()):
            if tid not in keep and self._tasks[tid].status != "running":
                self._tasks.pop(tid, None)

    async def _invoke_spec(self, spec: ToolSpec, args: dict[str, Any]) -> Any:
        out = spec.handler(args)
        if inspect.isawaitable(out):
            return await asyncio.wait_for(out, timeout=spec.timeout_s)
        return out

    async def spawn(
        self,
        tool_call_id: str,
        name: str,
        arguments: dict[str, Any] | str,
        *,
        origin_user_text: str = "",
    ) -> BackgroundTask:
        """Start a tool call. Background tools run detached from the caller's turn task."""
        parsed_args = parse_tool_arguments(arguments)
        task_id = self._next_id()
        spec = self._specs.get(name)
        bg = spec.background if spec is not None else True
        task = BackgroundTask(
            task_id=task_id,
            tool_call_id=tool_call_id or task_id,
            name=name,
            arguments=parsed_args,
            origin_user_text=origin_user_text,
            background=bg,
        )
        self._tasks[task_id] = task
        self._order.append(task_id)
        self._evict_if_needed()

        if spec is None:
            task.status = "failed"
            task.error = f"unknown tool: {name}"
            task.finished_at = time.time()
            await self._emit({"type": "tool.failed", "task": task.public_dict()})
            return task

        await self._emit({"type": "tool.started", "task": task.public_dict()})

        if not spec.background:
            try:
                res = await self._invoke_spec(spec, parsed_args)
                task.status = "completed"
                task.result_text = _stringify_result(res)
                task.finished_at = time.time()
                await self._emit({"type": "tool.completed", "task": task.public_dict()})
            except Exception as exc:
                task.status = "failed"
                task.error = str(exc) or exc.__class__.__name__
                task.finished_at = time.time()
                await self._emit({"type": "tool.failed", "task": task.public_dict()})
            return task

        async def _runner() -> None:
            try:
                res = await self._invoke_spec(spec, parsed_args)
                task.status = "completed"
                task.result_text = _stringify_result(res)
                task.finished_at = time.time()
                await self._emit({"type": "tool.completed", "task": task.public_dict()})
            except asyncio.CancelledError:
                task.status = "cancelled"
                task.delivery_state = "suppressed"
                task.finished_at = time.time()
                await self._emit({"type": "tool.cancelled", "task": task.public_dict()})
                return
            except Exception as exc:
                task.status = "failed"
                task.error = str(exc) or exc.__class__.__name__
                task.finished_at = time.time()
                await self._emit({"type": "tool.failed", "task": task.public_dict()})
            finally:
                self._handles.pop(task_id, None)

            if self._on_task_finished is not None and task.status in ("completed", "failed"):
                try:
                    await self._on_task_finished(task)
                except Exception:
                    pass

        # Spawn onto the event loop independently of the foreground turn task!
        self._handles[task_id] = asyncio.create_task(_runner(), name=f"sparklive-tool-{task_id}")
        return task

    async def cancel(self, task_id: str, *, reason: str = "cancelled") -> bool:
        task = self._tasks.get(task_id)
        handle = self._handles.get(task_id)
        if task is None:
            return False
        if handle is not None and not handle.done():
            handle.cancel()
            try:
                await handle
            except asyncio.CancelledError:
                pass
            return True
        if task.status == "running":
            task.status = "cancelled"
            task.delivery_state = "suppressed"
            task.finished_at = time.time()
            await self._emit({"type": "tool.cancelled", "task": task.public_dict(), "reason": reason})
            return True
        return False

    async def cancel_all(self, *, reason: str = "shutdown") -> int:
        count = 0
        for tid in list(self._handles.keys()):
            if await self.cancel(tid, reason=reason):
                count += 1
        return count

    def format_context_block(self, *, include_pending_results: bool = True) -> tuple[str, list[str]]:
        """Build a concise live status block for the mind's system hint.

        Returns `(context_text, included_pending_task_ids)` so the caller can mark those
        completed tasks as delivered once the foreground reply finishes.
        """
        running = self.running_tasks()
        pending = self.pending_deliveries() if include_pending_results else []
        lines: list[str] = []
        included_ids: list[str] = []

        if self.has_user_tools:
            lines.append(VOICE_BACKGROUND_TOOLS_HINT)

        if running:
            lines.append("Background tasks currently running:")
            for t in running:
                args_s = json.dumps(t.arguments, ensure_ascii=False, sort_keys=True) if t.arguments else "{}"
                note = f" ({t.progress_note})" if t.progress_note else ""
                lines.append(f"- {t.task_id}: {t.name}({args_s}) — running for {t.elapsed_s:.1f}s{note}")

        if pending:
            lines.append("Background tasks that just finished (weave naturally into your reply if relevant):")
            for t in pending:
                included_ids.append(t.task_id)
                if t.status == "completed":
                    lines.append(f"- {t.task_id} ({t.name}): COMPLETED -> {t.result_text}")
                else:
                    lines.append(f"- {t.task_id} ({t.name}): FAILED -> {t.error}")

        return "\n".join(lines), included_ids
