# SPDX-License-Identifier: Apache-2.0
"""A local Claude Code session as an avatar's mind: one session for the whole call, whatever interrupts it."""

import asyncio
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from aiohttp import web
from aiohttp.test_utils import TestServer

from bridge.adapters import AnthropicSSEAdapter, ClaudeCodeAdapter, create_adapter_from_config

# Speaks the stream-json protocol the way Claude Code does: one session that counts its turns, a reply
# that streams word by word, an interrupt request that ends the reply with a `result`, and, like the
# real one, an interrupt *signal* that ends the session.
FAKE_CLAUDE = r'''#!/usr/bin/env python3
import json, sys, threading, time
stop = threading.Event(); out = threading.Lock(); turns = 0
def emit(obj):
    with out:
        sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()
def reply(n, words):
    for i in range(words):
        if stop.is_set():
            emit({"type": "result", "subtype": "error_during_execution", "is_error": True}); return
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": f"turn{n}-word{i} "}}})
        time.sleep(0.02)
    emit({"type": "result", "subtype": "success", "is_error": False})
for line in sys.stdin:
    msg = json.loads(line)
    if msg["type"] == "control_request" and msg["request"]["subtype"] == "interrupt":
        stop.set(); emit({"type": "control_response", "response": {"subtype": "success", "request_id": msg["request_id"]}})
    elif msg["type"] == "user":
        turns += 1; stop.clear()
        text = msg["message"]["content"][0]["text"]
        threading.Thread(target=reply, args=(turns, 200 if "long" in text else 3), daemon=True).start()
'''


class ClaudeCodeSession(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        binary = Path(tmp.name) / "claude"
        binary.write_text(FAKE_CLAUDE)
        os.chmod(binary, 0o755)
        self.bot = ClaudeCodeAdapter(binary=str(binary))
        self.addAsyncCleanup(self.bot.close)

    async def say(self, text: str, *, hear_only: int = 0, tell_it: bool = True) -> str:
        """One turn. With hear_only, walk away after that many words, as someone who starts talking does."""
        heard = ""
        turn = self.bot.stream_turn(text)
        async for ev in turn:
            self.assertNotEqual(ev.kind, "error", ev.error)
            heard += ev.text if ev.kind == "text_delta" else ""
            if hear_only and len(heard.split()) >= hear_only:
                if tell_it:
                    await self.bot.notify_barge_in()
                await turn.aclose()
                break
        return heard.strip()

    async def test_someone_starting_to_speak_between_turns_does_not_end_the_session(self):
        self.assertEqual(await self.say("hello"), "turn1-word0 turn1-word1 turn1-word2")
        await self.bot.notify_barge_in()  # the gateway says so every time the microphone hears speech
        await asyncio.sleep(0.1)
        self.assertEqual(await self.say("and again"), "turn2-word0 turn2-word1 turn2-word2")  # same session: it remembers

    async def test_a_reply_cut_short_stops_and_the_next_turn_hears_only_its_own_answer(self):
        heard = await self.say("a long one", hear_only=2)
        self.assertTrue(heard.startswith("turn1-word0"))
        self.assertEqual(await self.say("next"), "turn2-word0 turn2-word1 turn2-word2")
        self.assertEqual(await self.say("and next"), "turn3-word0 turn3-word1 turn3-word2")

    async def test_a_turn_dropped_without_a_word_does_not_hold_up_the_next(self):
        """A typed line replaces the turn in progress by cancelling it: nobody tells the session to stop."""
        await self.say("a long one", hear_only=2, tell_it=False)  # four seconds of reply still to come
        started = asyncio.get_running_loop().time()
        self.assertEqual(await self.say("next"), "turn2-word0 turn2-word1 turn2-word2")  # same session
        self.assertLess(asyncio.get_running_loop().time() - started, 2.0)

    async def test_a_session_that_died_is_started_again(self):
        await self.say("hello")
        self.bot._proc.kill()
        await self.bot._proc.wait()
        self.assertEqual(await self.say("still there?"), "turn1-word0 turn1-word1 turn1-word2")  # a new session


class ClaudeOverTheApi(unittest.IsolatedAsyncioTestCase):
    """A spoken reply wants its first word now, and thinking is paid for out of the reply's token cap."""

    async def asked(self, model: str, **turn) -> dict:
        seen: list[dict] = []

        async def messages(req: web.Request) -> web.Response:
            seen.append(await req.json())
            said = 'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi."}}\n\n'
            return web.Response(text=said + 'data: {"type": "message_stop"}\n\n', content_type="text/event-stream")

        api = web.Application()
        api.router.add_post("/v1/messages", messages)
        server = TestServer(api)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        bot = AnthropicSSEAdapter(api_key="sk-test", model=model, base_url=str(server.make_url("")), max_tokens=220)
        self.addAsyncCleanup(bot.close)
        self.assertEqual([ev.kind for ev in [ev async for ev in bot.stream_turn("hello", **turn)]], ["text_delta", "turn_end"])
        return seen[0]

    async def test_thinking_is_turned_off_the_way_each_model_accepts(self):
        haiku = await self.asked("claude-haiku-5-5")
        self.assertEqual((haiku["thinking"], haiku["max_tokens"]), ({"type": "disabled"}, 220))
        self.assertEqual((await self.asked("claude-sonnet-5-5"))["thinking"], {"type": "between_tools"})

    async def test_a_model_that_always_thinks_is_asked_for_little_and_given_room(self):
        opus = await self.asked("claude-opus-5-5")
        self.assertNotIn("thinking", opus)
        self.assertEqual(opus["output_config"], {"effort": "low"})
        self.assertGreater(opus["max_tokens"], 220)

    async def test_a_gesture_made_without_a_word_is_remembered_as_done(self):
        call = {"id": "toolu_1", "name": "gesture", "arguments": {"name": "thumbs-up"}}
        past = [{"role": "user", "content": "Thumbs up?"}, {"role": "assistant", "content": "", "did": [call]}]
        sent = await self.asked("claude-haiku-5-5", history=past, tools=[{"name": "gesture"}])
        self.assertEqual(sent["messages"], [
            {"role": "user", "content": "Thumbs up?"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "gesture", "input": {"name": "thumbs-up"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1"}]},
            {"role": "user", "content": "hello"}])
        # The API takes no such call from a request that has no tools.
        self.assertEqual([m["content"] for m in (await self.asked("claude-haiku-5-5", history=past))["messages"]], ["Thumbs up?", "hello"])

    async def test_another_makers_model_on_this_api_is_sent_nothing_it_may_not_know(self):
        other = await self.asked("some-other-model")
        self.assertEqual(sorted(other), ["max_tokens", "messages", "model", "stream", "system"])


class SelfHostedThinkingModels(unittest.IsolatedAsyncioTestCase):
    """A self-hosted Qwen thinks before its first word unless its chat template is told not to."""

    async def asked(self, cfg: dict) -> dict:
        seen: list[dict] = []

        async def chat(req: web.Request) -> web.Response:
            seen.append(await req.json())
            return web.Response(text='data: {"choices": [{"delta": {"content": "Hi."}}]}\n\ndata: [DONE]\n\n',
                                content_type="text/event-stream")

        api = web.Application()
        api.router.add_post("/v1/chat/completions", chat)
        server = TestServer(api)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        bot = create_adapter_from_config({"kind": "openai", **cfg, "base_url": str(server.make_url("/v1"))})
        self.addAsyncCleanup(bot.close)
        self.assertEqual([ev.kind for ev in [ev async for ev in bot.stream_turn("hello")]], ["text_delta", "turn_end"])
        return seen[0]

    async def test_a_model_on_this_box_is_asked_not_to_think_unless_told_it_may(self):
        self.assertEqual((await self.asked({}))["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("chat_template_kwargs", await self.asked({"reasoning_effort": "low"}))

    async def test_a_server_that_refuses_the_request_is_asked_again_without_it(self):
        """Being on this network does not mean that a server knows the field, and a refusal is silence on a call."""
        async def turns(refuse, count: int = 1) -> tuple[list[bool], list[str]]:
            seen: list[bool] = []

            async def chat(req: web.Request) -> web.Response:
                seen.append("chat_template_kwargs" in await req.json())
                status = refuse(seen[-1])
                if status:
                    return web.json_response({"error": "bad request"}, status=status)
                return web.Response(text='data: {"choices": [{"delta": {"content": "Hi."}}]}\n\ndata: [DONE]\n\n',
                                    content_type="text/event-stream")

            api = web.Application()
            api.router.add_post("/v1/chat/completions", chat)
            server = TestServer(api)
            await server.start_server()
            self.addAsyncCleanup(server.close)
            bot = create_adapter_from_config({"kind": "openai", "base_url": str(server.make_url("/v1"))})
            self.addAsyncCleanup(bot.close)
            return seen, [ev.kind for _ in range(count) for ev in [ev async for ev in bot.stream_turn("hello")]]

        for status in (400, 422):  # and it is not asked a second time in the turns that follow
            self.assertEqual(await turns(lambda sent: sent and status, count=2),
                             ([True, False, False], ["text_delta", "turn_end"] * 2))
        # One that refuses either way says why, once. Any other failure is not the field's doing.
        self.assertEqual(await turns(lambda sent: 400), ([True, False], ["error"]))
        self.assertEqual(await turns(lambda sent: 503), ([True], ["error"]))

    def test_a_cloud_api_is_sent_nothing_it_may_not_know(self):
        for url in ("https://api.openai.com/v1", "https://8.8.8.8/v1"):
            self.assertEqual(create_adapter_from_config({"kind": "openai", "base_url": url}).default_extra_body, {}, url)
        for url in ("http://localhost:11434/v1", "http://192.168.1.20:8000/v1"):
            self.assertTrue(create_adapter_from_config({"kind": "openai", "base_url": url}).default_extra_body, url)


if __name__ == "__main__":
    unittest.main()
