# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from unittest.mock import AsyncMock, patch

from bridge.adapters import CodexAdapter


def _speak(events):
    async def run():
        proc = AsyncMock(returncode=0)
        proc.stdout.readline.side_effect = [json.dumps(e).encode() for e in events] + [b""]
        with patch("asyncio.create_subprocess_exec", return_value=proc) as spawn:
            result = [event async for event in CodexAdapter().stream_turn("Hi")]
        assert spawn.call_args.kwargs.get("stdin") == asyncio.subprocess.DEVNULL
        assert result[-1].kind == "turn_end"
        return [e.text for e in result if e.kind == "text_delta"]

    return asyncio.run(run())


def _message(text, **fields):
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text, **fields}}


def test_codex_skips_commentary_and_speaks_final_once():
    assert _speak([
        {"type": "agent_message_delta", "phase": "commentary", "delta": "Checking"},
        _message("Checking", phase="commentary"),
        _message("Hello", phase="final_answer"),
    ]) == ["Hello"]


def test_codex_streams_final_without_repeating_completion():
    assert _speak([
        {"type": "item.agent_message.delta", "item": {"phase": "commentary"}, "delta": "Working"},
        {"type": "agent_message_delta", "phase": "final_answer", "delta": "Hi"},
        _message("Hi", phase="final_answer"),
    ]) == ["Hi"]


def test_codex_legacy_message_without_phase():
    assert _speak([_message("Hello")]) == ["Hello"]
