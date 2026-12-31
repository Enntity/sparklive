# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for SparkLive full-duplex turn engine, speculative eager drafting,
backchannel tolerance, post-turn KV warm, and barge-in-safe background tool execution."""

from __future__ import annotations

import asyncio
import json
import math
import struct
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

from bridge.adapters import BotEvent, OpenAISSEAdapter
from bridge.call_contract import Caller
from bridge.call_session import VOICE_BRIDGE_KEY, DraftTone, Reply, mount_bridge_routes, pcm16k_to_wav
from bridge.embodiment import StreamingSentenceSplitter
from bridge.minds import MindStore
from bridge.tool_runner import BackgroundToolManager
from bridge.turn_engine import (
    ATD_CHUNK_SAMPLES,
    ATD_FIRST_CHUNK_SAMPLES,
    AtdTurnDetector,
    TurnEvent,
    BG_SILENT,
    BG_SPEAK,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
    HybridFastVAD,
)


def make_silence(secs: float, sr: int = 16000) -> bytes:
    return b"\x00\x00" * int(round(secs * sr))


def make_sine(freq_hz: float, secs: float, amp: float = 0.25, sr: int = 16000) -> bytes:
    n = int(round(secs * sr))
    out = bytearray(n * 2)
    for i in range(n):
        v = int(max(-32767, min(32767, round(amp * 32767.0 * math.sin(2.0 * math.pi * freq_hz * i / sr)))))
        struct.pack_into("<h", out, i * 2, v)
    return bytes(out)


class TurnEngineUnitTests(unittest.TestCase):
    def test_quiet_endings_extend_speech_only_after_onset(self):
        vad = HybridFastVAD(clause_pause_ms=680)
        quiet = make_sine(220, 0.36, amp=0.014)
        loud = make_sine(220, 0.32, amp=0.3)
        self.assertFalse(vad.push_pcm(quiet, playing=False))
        vad = HybridFastVAD(clause_pause_ms=680)
        events = vad.push_pcm(loud + quiet + make_silence(0.32), playing=False)
        self.assertNotIn("turn_end", [e.kind for e in events])
        self.assertIn("turn_end", [e.kind for e in vad.push_pcm(make_silence(0.24), playing=False)])
        # A steady fan below the onset threshold must not extend a response.
        vad = HybridFastVAD(clause_pause_ms=680)
        events = vad.push_pcm(quiet + loud + quiet * 2, playing=False)
        self.assertIn("turn_end", [e.kind for e in events])

    def test_clause_pause_preserves_follow_up_and_short_turn_latency(self):
        vad = HybridFastVAD(clause_pause_ms=700, adaptive_floor=False)
        silence = make_silence(0.60)
        tone = make_sine(220, 0.40, amp=0.35)
        short = vad.push_pcm(tone + silence, playing=False)
        self.assertEqual([e.kind for e in short], ["speech_start", "eager_end", "turn_end"])
        events = vad.push_pcm(tone * 8 + silence, playing=False)
        self.assertEqual([e.kind for e in events], ["speech_start", "eager_end"])
        more = vad.push_pcm(tone + make_silence(0.72), playing=False)
        self.assertEqual([e.kind for e in more], ["turn_resumed", "eager_end", "turn_end"])
        self.assertGreater(len(more[-1].pcm_bytes), len(tone) * 9)

    def test_an_unfinished_sentence_gets_a_longer_pause_once(self):
        tone, kinds = make_sine(220, .4, amp=.35), lambda events: [e.kind for e in events]
        vad = HybridFastVAD(adaptive_floor=False, unfinished_pause_ms=1500)
        self.assertFalse(vad.wait())  # nobody spoke
        vad.push_pcm(tone, playing=False)
        self.assertFalse(vad.wait())  # nobody paused
        self.assertEqual(kinds(vad.push_pcm(make_silence(.3), playing=False)), ["eager_end"])
        self.assertTrue(vad.wait())
        self.assertAlmostEqual(vad.ends_in(), 1.2)
        self.assertEqual(kinds(vad.push_pcm(make_silence(1.1), playing=False)), [])
        # They go on. The next pause is an ordinary one, until somebody says otherwise.
        self.assertEqual(kinds(vad.push_pcm(tone + make_silence(.6), playing=False)), ["turn_resumed", "eager_end", "turn_end"])
        vad.push_pcm(tone + make_silence(.3), playing=False)
        vad.wait()
        ended = vad.push_pcm(make_silence(1.3), playing=False)  # they do not
        self.assertEqual((kinds(ended), ended[-1].same_speech_as_eager), (["turn_end"], True))
        self.assertEqual(kinds(vad.push_pcm(tone + make_silence(.6), playing=False)), ["speech_start", "eager_end", "turn_end"])
        never = HybridFastVAD(adaptive_floor=False, unfinished_pause_ms=0)
        never.push_pcm(tone + make_silence(.3), playing=False)
        self.assertFalse(never.wait())

    def test_an_utterance_starts_with_its_first_sound(self):
        wait, make_it = make_sine(220, .16, amp=.35), make_sine(330, .3, amp=.35)
        for quiet_since in (False, True):  # the avatar may fall silent at the first word
            for gap in (.3, .5):
                vad = HybridFastVAD(adaptive_floor=False)
                vad.push_pcm(make_silence(1), playing=True)
                heard = vad.push_pcm(wait + make_silence(gap), playing=True)
                self.assertNotIn("speech_start", [e.kind for e in heard])
                heard = vad.push_pcm(make_it, playing=not quiet_since)
                self.assertIn("speech_start", [e.kind for e in heard])
                self.assertIn(wait, vad.sound())
                self.assertLess(len(vad.sound()), len(wait + make_silence(gap) + make_it) + 32 * 300)
        vad = HybridFastVAD(adaptive_floor=False)  # long ago is another matter
        vad.push_pcm(wait + make_silence(1), playing=True)
        vad.push_pcm(make_it, playing=True)
        self.assertNotIn(wait, vad.sound())

    def test_hybrid_vad_tolerates_backchannel_during_playback_but_allows_sustained_barge_in(self):
        vad = HybridFastVAD(
            rms_threshold=300.0,
            onset_frames=3,
            barge_in_onset_frames=10,  # 200 ms sustained required while speaking
            backchannel_min_frames=3,
            eager_hangover_frames=8,
            commit_hangover_frames=16,
            adaptive_floor=False,
        )
        # Brief 120 ms "uh-huh" while assistant is speaking -> backchannel, NO speech_start!
        ev1 = vad.push_pcm(make_sine(220.0, 0.12, amp=0.35), playing=True)
        ev2 = vad.push_pcm(make_silence(0.08), playing=True)
        kinds = [e.kind for e in ev1 + ev2]
        self.assertIn("backchannel", kinds)
        self.assertNotIn("speech_start", kinds)
        self.assertFalse(vad.in_turn)

        # Sustained 260 ms interruption while speaking -> real speech_start barge-in!
        ev3 = vad.push_pcm(make_sine(220.0, 0.26, amp=0.35), playing=True)
        self.assertTrue(any(e.kind == "speech_start" for e in ev3))
        self.assertTrue(vad.in_turn)

    def test_a_soft_start_does_not_shut_out_an_interruption(self):
        # Half a second just under the raised threshold, then syllables with gaps between them.
        vad = HybridFastVAD(rms_threshold=420.0, barge_in_rms_ratio=2.0)
        vad.push_pcm(make_silence(0.4), playing=False)
        tone = lambda seconds, rms: make_sine(200.0, seconds, amp=rms * 2 ** .5 / 32768)
        self.assertEqual(vad.push_pcm(tone(0.5, 700), playing=True), [])
        heard = vad.push_pcm(tone(0.16, 1300) + tone(0.1, 200) + tone(0.12, 1300), playing=True)
        self.assertEqual([e.kind for e in heard], ["backchannel", "speech_start"])
        # Two short sounds of agreement are not one.
        vad.reset()
        for _ in range(2):
            self.assertNotIn("speech_start", [e.kind for e in vad.push_pcm(tone(0.1, 1300) + make_silence(0.6), playing=True)])

    def test_hybrid_vad_eager_end_resume_and_commit_semantics(self):
        vad = HybridFastVAD(
            rms_threshold=300.0,
            onset_frames=3,
            eager_hangover_frames=6,   # 120 ms
            commit_hangover_frames=14, # 280 ms
            resume_onset_frames=2,
            adaptive_floor=False,
        )
        # Speech -> brief pause (eager_end) -> resume speech (turn_resumed) -> final pause (eager_end + turn_end)
        e1 = vad.push_pcm(make_sine(200.0, 0.20, amp=0.25), playing=False)
        self.assertTrue(any(e.kind == "speech_start" for e in e1))

        e2 = vad.push_pcm(make_silence(0.16), playing=False)
        self.assertEqual([e.kind for e in e2], ["eager_end"])
        self.assertTrue(vad.eager_pending)
        self.assertAlmostEqual(vad.ends_in(), .12)

        e3 = vad.push_pcm(make_sine(220.0, 0.12, amp=0.25), playing=False)
        self.assertEqual([e.kind for e in e3], ["turn_resumed"])
        self.assertFalse(vad.eager_pending)
        self.assertEqual(vad.ends_in(), 0)

        e4 = vad.push_pcm(make_silence(0.32), playing=False)
        self.assertEqual([e.kind for e in e4], ["eager_end", "turn_end"])
        self.assertTrue(e4[-1].same_speech_as_eager)
        self.assertGreater(len(e4[-1].pcm_bytes), 4000)

    def test_splitter_early_clause_cuts_long_opening_sentence(self):
        sp = StreamingSentenceSplitter(first_min_chars=24, first_clause_chars=56)
        out = sp.push("Sure thing, I am pulling up the full forecast for Denver right now, ")
        out += sp.push("and I will also check your afternoon calendar. ")
        out += sp.flush()
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].endswith(","))
        self.assertIn("afternoon calendar.", out[1])

    def test_splitter_natural_conjunction_opening_clause_and_bracket_safety(self):
        sp = StreamingSentenceSplitter(first_min_chars=24, first_clause_chars=56)
        out = sp.push("KV prefix caching saves the earlier attention states from our chat because ")
        self.assertEqual(out, ["KV prefix caching saves the earlier attention states from our chat"])
        out += sp.push("reusing them avoids recomputing the whole prompt every turn. ")
        out += sp.flush()
        self.assertEqual(len(out), 2)
        self.assertTrue(out[1].startswith("because reusing them"))

        # Must never split inside an inline `[...]` delivery cue!
        sp2 = StreamingSentenceSplitter(first_min_chars=24, first_clause_chars=40)
        out2 = sp2.push("[laughs softly while smiling] That makes total sense when ")
        out2 += sp2.push("you put it like that. ")
        out2 += sp2.flush()
        self.assertTrue(out2[0].startswith("[laughs softly while smiling]"))


class RealtimeDuplexAndToolsE2ETests(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self.atd_enabled = False
        self.atd_script: list[str] = []
        self.atd_calls: list[dict] = []
        self.stt_calls: int = 0
        self.stt_text_queue: list[str] = []
        self.chat_requests: list[dict] = []
        self.warm_requests: list[dict] = []
        self.spoken_calls: list[dict] = []
        self.staged_enabled: bool = False
        self.early_headers = False
        self.promoted = asyncio.Event()
        self.stage_gate = asyncio.Event()
        self.stage_gate.set()
        self.stage_calls: list[dict] = []
        self.commit_staged_calls: list[dict] = []
        self.cancel_staged_calls: list[dict] = []
        self.keep_staged_calls: list[dict] = []
        self.active_staged: dict | None = None
        self.barge_count: int = 0
        self.voice_warm_calls: int = 0
        self.systemone_calls: int = 0
        self.call_order: list[str] = []
        # Scripted chat responses: each item is dict(text_chunks=[...], tool_calls=[...], delay_s=0.0)
        self.chat_script: list[dict] = []

        mock_app = web.Application()

        async def m_health(_req):
            return web.json_response(
                {
                    "ok": True,
                    "active_clip": self.active_clip,
                    "entity": "nova",
                    "capabilities": {
                        "tts": True,
                        "video": True,
                        "stt": True,
                        "atd": self.atd_enabled,
                        "scorer": False,
                        "llm": True,
                    },
                }
            )

        async def m_turn_step(req):
            if not self.atd_enabled:
                return web.json_response({"ok": False, "error": "ATD not loaded"}, status=503)
            raw = await req.read()
            playing = req.headers.get("X-Atd-Playing") == "1"
            idx = len(self.atd_calls)
            tok = self.atd_script[idx] if idx < len(self.atd_script) else BG_SILENT
            self.atd_calls.append({"bytes": len(raw), "playing": playing, "decoded_token": tok})
            return web.json_response(
                {
                    "ok": True,
                    "chunk": idx,
                    "raw_token": tok,
                    "aggregated_token": tok,
                    "decoded_token": tok,
                    "step_ms": 14.2,
                }
            )

        async def m_turn_reset(_req):
            return web.json_response({"ok": True})

        async def m_transcribe(req):
            self.stt_calls += 1
            self.stt_heard, self.stt_words = await req.read(), req.query.get("words")
            txt = self.stt_text_queue.pop(0) if self.stt_text_queue else "Check Denver weather please."
            return web.json_response({"ok": True, "text": txt, "prosody": {"rms_db": -18.0, "words_per_sec": 3.0}})

        async def m_warm(req):
            body = await req.json()
            self.warm_requests.append({"body": body, "headers": dict(req.headers)})
            return web.json_response({"ok": True, "cached_tokens": 128})

        async def m_chat(req):
            body = await req.json()
            self.call_order.append("chat")
            self.chat_requests.append({"body": body, "headers": dict(req.headers)})
            spec = self.chat_script.pop(0) if self.chat_script else {"text_chunks": ["Got it! "]}
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            for chunk in spec.get("text_chunks", []):
                if spec.get("delay_s"):
                    await asyncio.sleep(spec["delay_s"])
                ev = {"choices": [{"delta": {"content": chunk}}]}
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            for i, tc in enumerate(spec.get("tool_calls", [])):
                args_s = json.dumps(tc.get("arguments") or {})
                # Split arguments across two SSE chunks to verify incremental tool_calls reassembly!
                mid = max(1, len(args_s) // 2)
                c1 = {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": i,
                                        "id": tc.get("id") or f"call_{i + 1}",
                                        "type": "function",
                                        "function": {"name": tc["name"], "arguments": args_s[:mid]},
                                    }
                                ]
                            }
                        }
                    ]
                }
                c2 = {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": i, "function": {"arguments": args_s[mid:]}}
                                ]
                            }
                        }
                    ]
                }
                await resp.write(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
                await resp.write(f"data: {json.dumps(c2)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        self.motion_calls = []
        self.waits = []
        self.active_clip = ""
        self.mood_calls = []
        self.score_busy = 0
        self.dropped_moves = []
        self.motion_seen = asyncio.Event()

        async def m_direct(req):
            asked = await req.json()
            if "drop" in asked:
                self.dropped_moves.append(asked["drop"])
            elif "gesture" in asked:
                self.motion_calls.append(asked["gesture"])
                work = asked["gesture"].startswith("lookup")  # neither is done with a sad face
                self.assertEqual(asked.get("mood"), "warm" if work or asked.get("asked") else None)
            elif "wait_ms" in asked:
                self.waits.append(asked["wait_ms"])
            elif "mood" in asked:
                self.mood_calls.append(asked["mood"])
            return web.json_response({"ok": True})

        async def m_speak(req):
            self.spoken_calls.append(await req.json())
            return web.json_response({"ok": True})

        self.dreams: list[tuple[str, dict]] = []

        async def m_dream(req):
            self.dreams.append((req.path.rsplit("/", 1)[1], await req.json()))
            return web.json_response({"ok": True}, status=200 if req.path.endswith("wake") else 202)

        for route in ("dream", "world", "wake"):
            mock_app.router.add_post(f"/v1/live/{route}", m_dream)

        async def m_stage_speak(req):
            if not self.staged_enabled:
                return web.json_response({"ok": False, "error": "not found"}, status=404)
            body = await req.json()
            self.stage_calls.append(body)
            await self.stage_gate.wait()
            self.active_staged = dict(body)
            if self.early_headers and body.get("notify_prefill"):
                response = web.StreamResponse(headers={
                    "X-SparkLive-Stage": "ready", "Content-Type": "application/json"
                })
                await response.prepare(req)
                await asyncio.wait_for(self.promoted.wait(), timeout=1.5)
                await response.write_eof(b'{"ok":true,"staged":false}')
                return response
            return web.json_response(
                {"ok": True, "staged": True, "stage_id": body.get("stage_id"), "staged_pcm_ms": 975.2}
            )

        async def m_commit_staged(req):
            if not self.staged_enabled:
                return web.json_response({"ok": False, "error": "not found"}, status=404)
            body = await req.json()
            self.commit_staged_calls.append(body)
            if (
                self.active_staged is not None
                and self.active_staged.get("stage_id") == body.get("stage_id")
                and self.active_staged.get("text") == body.get("text")
            ):
                self.active_staged = None
                self.promoted.set()
                return web.json_response(
                    {"ok": True, "committed": True, "stage_id": body.get("stage_id"), "staged_pcm_ms": 975.2}
                )
            return web.json_response({"ok": True, "committed": False, "reason": "not_staged"})

        async def m_keep_staged(req):
            self.keep_staged_calls.append(await req.json())
            return web.json_response({"ok": True})

        async def m_cancel_staged(req):
            if not self.staged_enabled:
                return web.json_response({"ok": False, "error": "not found"}, status=404)
            body = await req.json()
            self.cancel_staged_calls.append(body)
            cancelled = self.active_staged is not None and (
                not body.get("stage_id") or self.active_staged.get("stage_id") == body.get("stage_id")
            )
            if cancelled:
                self.active_staged = None
            return web.json_response({"ok": True, "cancelled": cancelled})

        async def m_barge(_req):
            self.barge_count += 1
            return web.json_response({"ok": True})

        async def m_warm_voice(_req):
            self.voice_warm_calls += 1
            return web.json_response({"ok": True, "warmed": 1})

        self.score_choice, self.score_share = "warm", .9
        self.playful, self.agreed, self.means_stop, self.bursts = .9, .9, .9, .1  # shares of a vote, None for no answer

        self.unfinished, self.pauses = 0., []  # how much a pause sounds like the middle of a sentence

        async def m_systemone(_req):
            asked = await _req.json()
            if "mid" in asked.get("questions", {}).get("gesture", {}).get("criteria", {}):
                self.pauses.append(asked["state"])
                if self.unfinished is None:
                    return web.json_response({"ok": False}, status=503)
                return web.json_response({"backend": "qwen4-bank2", "answers": {"gesture": {"probabilities": {"mid": self.unfinished}}}})
            self.systemone_calls += 1
            self.score_request = asked
            self.call_order.append("systemone")
            if self.score_busy:
                self.score_busy -= 1
                return web.json_response({"ok": False, "error": "interactive_busy"}, status=503)
            if "gesture" in self.score_request.get("questions", {}):
                criteria = self.score_request["questions"]["gesture"]["criteria"]
                choice = next(({key: share} for key, share in (
                    ("stop", self.means_stop), ("play", self.playful), ("yes", self.agreed), ("now", self.bursts)) if key in criteria), {self.score_choice: self.score_share})
                if None in choice.values():
                    return web.json_response({"ok": False}, status=503)
                return web.json_response({"backend": "qwen4-bank2", "answers": {"gesture": {"probabilities": choice}}})
            return web.json_response({"ok": True, "backend": "qwen4-bank2", "answers": {"voiceTone": {"choice": self.score_choice, "confidence": 0.8}}})

        mock_app.router.add_get("/health", m_health)
        mock_app.router.add_post("/v1/turn/step", m_turn_step)
        mock_app.router.add_post("/v1/turn/reset", m_turn_reset)
        mock_app.router.add_post("/v1/audio/transcriptions", m_transcribe)
        mock_app.router.add_post("/v1/chat/warm", m_warm)
        mock_app.router.add_post("/v1/chat/completions", m_chat)
        mock_app.router.add_post("/v1/live/direct", m_direct)
        mock_app.router.add_post("/v1/live/speak", m_speak)
        mock_app.router.add_post("/v1/live/stage_speak", m_stage_speak)
        mock_app.router.add_post("/v1/live/commit_staged", m_commit_staged)
        mock_app.router.add_post("/v1/live/cancel_staged", m_cancel_staged)
        mock_app.router.add_post("/v1/live/keep_staged", m_keep_staged)
        mock_app.router.add_post("/v1/live/barge_in", m_barge)
        mock_app.router.add_post("/v1/live/warm_voice_registers", m_warm_voice)
        mock_app.router.add_post("/v1/systemone", m_systemone)

        self.mock_server = TestServer(mock_app)
        await self.mock_server.start_server()
        self.mock_url = str(self.mock_server.make_url("")).rstrip("/")

        app = web.Application()
        self.bridge = mount_bridge_routes(
            app,
            engine_url=self.mock_url,
            initial_config={
                "kind": "local-glitter",
                "model": "qwen4-35b-a3b",
                "entity": "nova",
                "enable_vision_perception": False,
                "enable_sparkscore_tone": False,
                "enable_eager_drafting": True,
                "enable_kv_warm": True,
                "turn_detector": "auto",
                "reasoning_effort": "off",
                "tool_ack_phrase": "On it — checking in the background.",
            },
        )
        # Tighten HybridFastVAD windows for fast deterministic tests
        self.bridge.fast_vad = HybridFastVAD(
            unfinished_pause_ms=1500,
            rms_threshold=300.0,
            onset_frames=3,
            barge_in_onset_frames=10,
            eager_hangover_frames=6,
            commit_hangover_frames=14,
            resume_onset_frames=2,
            adaptive_floor=False,
        )
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.mock_server.close()

    async def test_speculative_eager_draft_promotes_once_and_fires_kv_warm(self):
        self.stt_text_queue = ["How is the spark box doing?"]
        self.chat_script = [{"text_chunks": ["Everything is running smoothly on the Spark right now! "]}]

        # 1. Speak -> pause to trigger eager_end (160 ms)
        await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25))
        await self.bridge.ingest_mic_pcm16k(make_silence(0.14))
        # Give speculative draft a beat to complete STT + LLM streaming
        await asyncio.sleep(0.12)
        self.assertEqual(self.stt_calls, 1)
        self.assertEqual(len(self.chat_requests), 1)
        # CRITICAL: ZERO spoken output before turn_end commits!
        self.assertEqual(len(self.spoken_calls), 0)

        # Verify low-latency local Q4 defaults were sent
        chat_body = self.chat_requests[0]["body"]
        self.assertEqual(chat_body.get("reasoning_effort"), "off")
        self.assertTrue(chat_body.get("skip_thinking"))
        self.assertEqual(self.chat_requests[0]["headers"].get("x-sparklive-bank"), "0")

        # 2. Finish confirmation silence -> turn_end promotes speculative draft with ZERO re-run!
        await self.bridge.ingest_mic_pcm16k(make_silence(0.22))
        if self.bridge._turn_task:
            res = await asyncio.wait_for(self.bridge._turn_task, timeout=2.0)
            self.assertTrue(res["ok"])
            self.assertTrue(res["speculative_hit"])

        self.assertEqual(self.stt_calls, 1)
        self.assertEqual(len(self.chat_requests), 1)
        self.assertEqual(len(self.spoken_calls), 1)
        self.assertIn("running smoothly", self.spoken_calls[0]["text"])

        # Post-turn Bank-0 KV warm fires automatically
        for _ in range(30):
            if self.warm_requests:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(len(self.warm_requests), 1)
        self.assertEqual(self.warm_requests[0]["body"]["kv_bank"], 0)

    async def test_the_next_turn_is_read_ahead_while_the_last_reply_is_still_heard(self):
        read = []

        async def warm_prefix(**kw):
            read.append([m["content"] for m in kw["history"]])
            await asyncio.sleep(5)  # the engine is still making the voice
        self.bridge.adapter.warm_prefix = warm_prefix
        self.chat_script = [{"text_chunks": ["It is going well. "]}] * 2
        with patch.object(self.bridge, "_is_assistant_playing", lambda: True):
            await self.bridge.run_turn(text="How is it going?")
            await asyncio.sleep(0)
            self.assertEqual(read, [["How is it going?", "It is going well."]])
            ahead = self.bridge._reading_ahead
            await self.bridge._launch_turn(text="And you?")
            self.assertTrue(ahead.cancelled())
            await self.bridge.barge_in(reason="test")
            await asyncio.sleep(0)
            self.assertEqual(len(read), 3)

    async def test_a_request_whose_draft_failed_is_asked_again(self):
        from bridge.adapters import BotEvent
        self.stt_text_queue = ["Make me a picture."]
        self.chat_script = [{"text_chunks": ["One picture coming right up! "]}]
        answer, asked = self.bridge.adapter.stream_turn, []

        async def stream_turn(text, **kw):
            asked.append(text)
            if len(asked) == 1:
                yield BotEvent(kind="error", error="busy")
                return
            async for ev in answer(text, **kw):
                yield ev

        with patch.object(self.bridge.adapter, "stream_turn", stream_turn):
            await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25))
            await self.bridge.ingest_mic_pcm16k(make_silence(0.14))  # eager_end
            await asyncio.sleep(0.10)
            await self.bridge.ingest_mic_pcm16k(make_silence(0.32))
            res = await asyncio.wait_for(self.bridge._turn_task, timeout=2.0)
        self.assertTrue(res["ok"])
        self.assertEqual(asked, ["Make me a picture."] * 2)
        self.assertIn("One picture", self.spoken_calls[0]["text"])

    async def test_speculative_draft_cancels_silently_when_user_resumes_speaking(self):
        self.stt_text_queue = ["First half only.", "First half plus the second half."]
        self.chat_script = [
            {"text_chunks": ["Draft answer that must NOT be spoken! "]},
            {"text_chunks": ["Got both halves loud and clear! "]},
        ]

        await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25))
        await self.bridge.ingest_mic_pcm16k(make_silence(0.14))  # eager_end
        await asyncio.sleep(0.10)
        self.assertEqual(len(self.spoken_calls), 0)

        # User resumes speaking -> the draft waits for what they add, ZERO TTS leaked!
        await self.bridge.ingest_mic_pcm16k(make_sine(240.0, 0.16, amp=0.25))
        self.assertFalse(self.bridge._spec_draft.paused.is_set())
        self.assertEqual(len(self.spoken_calls), 0)

        # Now user finishes -> new utterance committed cleanly
        await self.bridge.ingest_mic_pcm16k(make_silence(0.32))
        if self.bridge._turn_task:
            res = await asyncio.wait_for(self.bridge._turn_task, timeout=2.0)
            self.assertTrue(res["ok"])
        self.assertEqual(len(self.spoken_calls), 1)
        self.assertIn("both halves", self.spoken_calls[0]["text"])

    async def test_atd_turn_detector_320ms_framing_backchannel_and_eager_promotion(self):
        self.atd_enabled = True
        self.bridge._atd_available = None
        # Chunk 0: 5360 samples -> backchannel while playing (must NOT barge in!)
        # Chunk 1: 5120 samples -> turn_taken
        # Chunk 2: 5120 samples -> eager_end
        # Chunk 3: 5120 samples -> turn_end
        self.atd_script = [EV_BACKCHANNEL, EV_TAKEN, EV_EAGER, EV_TURN_END]
        self.stt_text_queue = ["Run the benchmark."]
        self.chat_script = [{"text_chunks": ["Benchmark started right away! "]}]

        self.bridge._speaking_live = True
        await self.bridge.ingest_mic_pcm16k(make_silence(ATD_FIRST_CHUNK_SAMPLES / 16000.0))
        self.assertEqual(self.atd_calls[0]["bytes"], ATD_FIRST_CHUNK_SAMPLES * 2)
        self.assertTrue(self.atd_calls[0]["playing"])
        # Backchannel while speaking must NOT trigger barge-in!
        self.assertEqual(self.barge_count, 0)

        # Next chunk: real turn_taken -> triggers barge-in!
        await self.bridge.ingest_mic_pcm16k(make_silence(ATD_CHUNK_SAMPLES / 16000.0))
        self.assertEqual(self.atd_calls[1]["bytes"], ATD_CHUNK_SAMPLES * 2)
        self.assertEqual(self.barge_count, 1)

        # Eager end -> speculative draft starts without speaking
        await self.bridge.ingest_mic_pcm16k(make_silence(ATD_CHUNK_SAMPLES / 16000.0))
        await asyncio.sleep(0.10)
        self.assertEqual(self.stt_calls, 1)
        self.assertEqual(len(self.spoken_calls), 0)

        # Turn end -> promotes draft immediately
        await self.bridge.ingest_mic_pcm16k(make_silence(ATD_CHUNK_SAMPLES / 16000.0))
        if self.bridge._turn_task:
            res = await asyncio.wait_for(self.bridge._turn_task, timeout=2.0)
            self.assertTrue(res["speculative_hit"])
        self.assertEqual(self.stt_calls, 1)
        self.assertEqual(len(self.spoken_calls), 1)
        self.assertIn("Benchmark started", self.spoken_calls[0]["text"])

    async def test_barge_in_keeps_background_tool_alive_allows_concurrent_chat_and_delivers_when_quiet(self):
        weather_gate = asyncio.Event()
        weather_calls: list[dict] = []

        async def check_weather(args: dict) -> dict:
            weather_calls.append(dict(args))
            await weather_gate.wait()
            return {"city": args.get("city"), "temp_f": 42, "sky": "clear"}

        self.bridge.tool_manager.register(
            "check_weather",
            "Look up current weather for a city.",
            {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            check_weather,
            background=True,
            timeout_s=10.0,
        )

        # Turn 1: model speaks acknowledgment AND emits background tool call
        self.chat_script = [
            {
                "text_chunks": ["Sure, let me check Denver's weather right now. "],
                "tool_calls": [{"id": "call_w1", "name": "check_weather", "arguments": {"city": "Denver"}}],
            },
            # Turn 2 (while tool is STILL running after barge-in): user asks another question
            {"text_chunks": ["Two plus two is four, and I am still checking Denver for you! "]},
            # Turn 3 (proactive delivery once tool completes while quiet)
            {"text_chunks": ["Got that weather update — it is 42 degrees and clear in Denver. "]},
        ]

        res1 = await self.bridge.run_turn(text="What is the weather in Denver?")
        self.assertTrue(res1["ok"])
        self.assertEqual(len(res1["spawned_tasks"]), 1)
        task_id = res1["spawned_tasks"][0]["task_id"]
        self.assertEqual(res1["spawned_tasks"][0]["status"], "running")
        self.assertTrue(any("check Denver's weather" in c["text"] for c in self.spoken_calls))
        # OpenAI tools schema (including user tool + builtins) was passed to Q4!
        tool_names = [t["function"]["name"] for t in self.chat_requests[0]["body"]["tools"]]
        self.assertIn("check_weather", tool_names)
        self.assertIn("cancel_background_task", tool_names)

        # User BARGES IN while check_weather is running!
        await self.bridge.barge_in(reason="user_interrupt")
        self.assertEqual(self.barge_count, 1)
        # CRITICAL: Background tool MUST still be running!
        running = self.bridge.tool_manager.running_tasks()
        self.assertEqual(len(running), 1)
        self.assertEqual(running[0].task_id, task_id)

        # User chats concurrently while tool is still running!
        res2 = await self.bridge.run_turn(text="Quick question, what is two plus two?")
        self.assertTrue(res2["ok"])
        # Bank-0 KV prefix stability: system message[0] stays IDENTICAL across turns, while the
        # live running background task snapshot rides on the trailing user turn!
        self.assertEqual(
            self.chat_requests[0]["body"]["messages"][0]["content"],
            self.chat_requests[1]["body"]["messages"][0]["content"],
        )
        usr2 = self.chat_requests[1]["body"]["messages"][-1]["content"]
        self.assertIn("Background tasks currently running:", usr2)
        self.assertIn(task_id, usr2)
        self.assertIn("check_weather", usr2)

        # Release the background tool while the channel is quiet -> proactive delivery speaks!
        weather_gate.set()
        for _ in range(50):
            if any("42 degrees and clear in Denver" in c["text"] for c in self.spoken_calls):
                break
            await asyncio.sleep(0.02)
        self.assertTrue(any("42 degrees and clear in Denver" in c["text"] for c in self.spoken_calls))
        self.assertEqual(self.bridge.tool_manager.pending_deliveries(), [])
        self.assertEqual(self.bridge.tool_manager.get(task_id).delivery_state, "delivered")

    async def test_the_built_in_mind_can_ask_for_a_gesture_the_avatar_has_to_learn(self):
        asked = []
        self.bridge.learn_gesture = lambda *what: asked.append(what[:3])
        self.bridge._moves = ["nod"]
        self.chat_script = [{"text_chunks": [], "tool_calls": [{"id": "g", "name": "gesture", "arguments": {
            "comment": "Give me a moment to learn that.", "name": "blow a kiss", "description": "Blow a kiss."}}]}]
        res = await self.bridge.run_turn(text="Blow me a kiss!")
        # Nothing asks it for words, and any it adds stay unsaid: a voice would keep the machine from making it.
        self.assertEqual((self.spoken_calls, res["reply_text"], res["spawned_tasks"]), ([], "", []))
        tools = self.chat_requests[0]["body"]["tools"]
        self.assertEqual([t["function"]["name"] for t in tools], ["gesture"])
        self.assertEqual(tools[0]["function"]["parameters"]["required"], ["name", "description"])
        # A few tokens to choose in, which are not spoken. Without them it chooses aloud.
        self.assertEqual(self.chat_requests[0]["body"]["thinking_token_budget"], 6)
        self.assertIn("You already know: nod.", tools[0]["function"]["description"])
        for _ in range(50):
            if asked:
                break
            await asyncio.sleep(0.02)
        self.assertEqual([a[1:] for a in asked], [("blow a kiss", "Blow a kiss.")])
        # Once learned, it is one of the gestures the avatar knows, and the promise to learn it is kept.
        while self.bridge._learning:
            await asyncio.sleep(0.01)

        def learn(entity, name, description, show, scene=""):
            time.sleep(0.6)
            show("blow-a-kiss")
            return True
        self.bridge.learn_gesture = learn
        await self.bridge.perform("nova", "blow a kiss")
        self.chat_script = [{"text_chunks": ["Sure. "]}]
        await self.bridge.run_turn(text="Now nod.")
        body = self.chat_requests[-1]["body"]
        self.assertIn("You already know: nod, blow-a-kiss.", body["tools"][0]["function"]["description"])
        self.assertIn("now seen you make the gesture 'blow a kiss'", body["messages"][-1]["content"])
        # It is told once. Until the gesture is there, it is told that too: whoever answers "like this?" waits for it.
        self.chat_script = [{"text_chunks": ["Sure. "]}]
        await self.bridge.run_turn(text="And again.")
        self.assertNotIn("blow a kiss", self.chat_requests[-1]["body"]["messages"][-1]["content"])
        making = asyncio.create_task(self.bridge.perform("nova", "bow"))
        await asyncio.sleep(0.55)
        self.chat_script = [{"text_chunks": ["Okay. "]}]
        await self.bridge.run_turn(text="Yeah, like that.")
        self.assertIn("still working out how to make the gesture 'bow'", self.chat_requests[-1]["body"]["messages"][-1]["content"])
        await making

        def broken(*_):
            raise RuntimeError("the video model is gone")
        for learn_gesture in (lambda *_: False, broken):  # no film showed it, or there was none
            self.bridge.learn_gesture = learn_gesture
            await self.bridge.perform("nova", "curtsy")
            self.chat_script = [{"text_chunks": ["Sure. "]}]
            await self.bridge.run_turn(text="Did you do it?")
            self.assertIn("'curtsy' just now and it would not work", self.chat_requests[-1]["body"]["messages"][-1]["content"])
            self.assertNotIn("curtsy", self.bridge._moves)

    async def test_an_avatar_can_say_that_a_gesture_is_not_it(self):
        b, asked = self.bridge, []
        own = {"gestures": ["nod"], "learned": []}
        b.config["presentation"], b._moves = {"avatar": own}, ["nod"]
        making = threading.Event()

        def learn(entity, name, description, show, scene=""):
            show(name)
            return making.wait(5)
        b.learn_gesture, b.forget_gesture = learn, lambda *what: asked.append(what) or what[1] != "nod"
        made = asyncio.create_task(b.perform("nova", "bow"))
        await asyncio.sleep(.05)
        gone = asyncio.create_task(b.forget("nova", "bow"))  # as it sees it, before it is kept
        await asyncio.sleep(.05)
        making.set()
        await asyncio.gather(made, gone)
        self.assertEqual((asked, own, b._moves), ([("nova", "bow")], {"gestures": ["nod"], "learned": []}, ["nod"]))
        self.assertEqual(b._learned, {"name": "bow", "learned": False, "forgotten": True})
        self.assertIn("'bow' is gone", str(b._split_prompt_context(identity="", social_note="", bg_ctx="")))
        await b.forget("nova", "nod")
        self.assertEqual((own["gestures"], b._learned), (["nod"], {"name": "nod", "learned": True, "forgotten": False}))
        self.assertIn("'nod' came with you", str(b._split_prompt_context(identity="", social_note="", bg_ctx="")))
        b.forget_gesture = None  # a client without a studio keeps what it has
        await b.forget("nova", "nod")
        self.assertFalse(b._learned["forgotten"])

    async def test_a_gesture_made_without_a_word_is_remembered_as_done(self):
        # Asked for and not answered, it is made again whatever is said next: a thumbs up for a death in the family.
        self.bridge._moves = ["thumbs-up"]
        for cut_off in (False, True):
            self.bridge.history.clear()
            self.chat_script = [{"text_chunks": [], "tool_calls": [{"id": "g", "name": "gesture", "arguments": {"name": "thumbs-up"}}]}]
            self.assertEqual((await self.bridge.run_turn(text="Thumbs up?"))["reply_text"], "")
            if cut_off:
                await self.bridge.barge_in()
            self.chat_script = [{"text_chunks": ["I am sorry. "]}]
            await self.bridge.run_turn(text="My grandmother died.")
            asked = self.chat_requests[-1]["body"]["messages"][1:]
            self.assertEqual([m["role"] for m in asked], ["user", "assistant", "tool", "user"])
            self.assertEqual(asked[1]["tool_calls"], [{"id": "g", "type": "function", "function": {
                "name": "gesture", "arguments": '{"name": "thumbs-up"}'}}])
            self.assertEqual(asked[2]["tool_call_id"], "g")

    async def test_a_gesture_in_the_making_has_the_engine_to_itself(self):
        # The avatar waits where it will start, and starts nothing else that would have to end first. The next reply is got ready when it is made.
        warmed, filmed = [], threading.Event()
        self.bridge.config = {**self.bridge.config, "presentation": {"avatar": {"gestures": ["nod"]}}}

        async def warm_prefix(**_):
            warmed.append(filmed.is_set())
        self.bridge.adapter.warm_prefix = warm_prefix

        def learn(entity, name, description, show, scene=""):
            filmed.wait(5)
            show("bow")
            kept.wait(5)
            return True
        self.bridge.learn_gesture, kept = learn, threading.Event()
        making = asyncio.create_task(self.bridge.perform("nova", "bow"))
        await asyncio.sleep(0.6)
        await self.bridge.perform("nova", "bow")  # it plays when it is ready
        self.assertEqual((len(self.waits), self.motion_calls), (1, []))
        self.bridge._fire_kv_warm()
        await asyncio.sleep(0.05)
        self.assertEqual(warmed, [])
        filmed.set()
        while not self.motion_calls:
            await asyncio.sleep(0.01)
        await self.bridge.perform("nova", "bow")  # and again, though it is not kept yet
        self.assertEqual(self.motion_calls, ["bow"] * 2)
        kept.set()
        await making
        await asyncio.sleep(0.05)
        self.assertEqual(warmed, [True])

    async def test_the_mind_can_dream_itself_somewhere_dream_a_scene_and_come_home(self):
        self.bridge._dreams = ["me", "scene"]
        self.bridge.hub = SimpleNamespace(telemetry={"active_scene": "studio"}, note_async_scene_staging=lambda: None,
                                          begin_scene_transition=lambda **_: None)
        told, rests, dreamt = [], [], []
        self.bridge.rest_in = lambda *where: rests.append(where)
        self.bridge.dreamt = lambda *what: dreamt.append(what)

        async def hear(event):
            if event["type"] == "call.scene":
                told.append(event["stage"])
        self.bridge.broadcast = hear

        async def ask(show, words=""):
            self.chat_script = [{"text_chunks": [], "tool_calls": [{"id": "d", "name": "dream", "arguments": {
                "comment": "Close your eyes.", "show": show, "description": words}}]}]
            before = len(self.dreams)
            res = await self.bridge.run_turn(text="Take me somewhere.")
            self.assertEqual((res["reply_text"], res["spawned_tasks"]), ("Close your eyes.", []))
            for _ in range(100):
                if len(self.dreams) > before:
                    break
                await asyncio.sleep(0.01)
            return self.dreams[-1]

        route, body = await ask("me", "On a moonlit beach, silver hair in a long braid, a red coat.")
        self.assertEqual((route, body["prompt"], body["async"]), ("dream", "On a moonlit beach, silver hair in a long braid, a red coat.", True))
        self.assertEqual(told, ["coming"])
        self.assertEqual([t["function"]["name"] for t in self.chat_requests[0]["body"]["tools"]], ["dream"])
        # Once there, the mind knows where it is; the same dream again is the same scene, ready at once.
        self.bridge.hub.telemetry["active_scene"] = body["scene"]
        self.chat_script = [{"text_chunks": ["It is cold. "]}]
        await self.bridge.run_turn(text="How is it there?")
        self.assertIn("silver hair in a long braid", self.chat_requests[-1]["body"]["messages"][-1]["content"])
        self.assertEqual((await ask("me", body["prompt"]))[1]["scene"], body["scene"])
        there = {("nova", body["scene"])}
        # A gesture there is made for the dream, and is not one she knows at home. A painted scene has no one to make it.
        made = []
        self.bridge.learn_gesture = lambda *what: made.append((what[1], what[4])) or True
        self.bridge._moves = ["nod"]
        await self.bridge.perform("nova", "bow")
        self.assertEqual((made, self.bridge._moves), ([("bow", body["scene"])], ["nod"]))
        route, body = await ask("scene", "A whale swims between the stars.")
        self.assertEqual(route, "world")
        self.bridge.hub.telemetry["active_scene"] = body["scene"]
        await self.bridge.perform("nova", "bow")
        self.assertEqual((len(made), self.bridge._learned), (1, {"name": "bow", "learned": False}))
        await asyncio.sleep(0.15)
        self.assertEqual(set(rests), there)  # and nobody to rest in it
        self.assertEqual(set(dreamt), {*there, ("nova", body["scene"])})  # both kinds are kept, and age
        self.assertEqual(await ask("home"), ("wake", {}))

        # The call that dreamt it ends at home, whoever hangs up and however.
        await self.bridge.leave_scene()
        self.assertEqual((len(self.dreams), self.dreams[-1][0]), (5, "wake"))
        await self.bridge.leave_scene()
        self.assertEqual(len(self.dreams), 5)

        # Called off before it came, it is not missed.
        self.bridge.dream_seconds = 0.2
        told.clear()
        coming = asyncio.create_task(self.bridge.dream("nova", "me", "In a forest."))
        await asyncio.sleep(0.05)
        await self.bridge.dream("nova", "home")
        await coming
        self.assertEqual(told, ["coming", "home"])  # whoever shows that it is coming can stop

        # A dream that never comes is owned up to.
        told.clear()
        await self.bridge.dream("nova", "me", "In a library.")
        self.assertEqual(told, ["coming", "failed"])
        # Where she is still counts then: a gesture is made for the place she never left.
        read = []
        self.bridge._fire_kv_warm = lambda: read.append(self.bridge._scene_words())
        asked = asyncio.create_task(self.bridge.dream("nova", "me", "On the moon."))
        await asyncio.sleep(0.05)
        self.bridge.hub.telemetry["active_scene"] = moon = self.dreams[-1][1]["scene"]
        await asked
        # The next turn is read ahead with the place in it, there and at home again.
        asked = asyncio.create_task(self.bridge.dream("nova", "home"))
        await asyncio.sleep(0.05)
        self.assertEqual(read, ["On the moon."])
        self.bridge.hub.telemetry["active_scene"] = "studio"
        await asked
        self.assertEqual(read, ["On the moon.", ""])
        self.bridge.hub.telemetry["active_scene"] = moon
        await self.bridge.dream("nova", "scene", "A comet.")
        made.clear()
        await self.bridge.perform("nova", "bow")
        self.assertEqual(made, [("bow", self.bridge.hub.telemetry["active_scene"])])
        self.bridge._learned = {"name": "a dream", "learned": False}
        self.chat_script = [{"text_chunks": ["Sorry. "]}]
        await self.bridge.run_turn(text="Well?")
        self.assertIn("tried to show the caller 'a dream' just now and it would not work", self.chat_requests[-1]["body"]["messages"][-1]["content"])

        # "What was that?" has a "where did you get it?" after it. What was made unasked is known for three answers.
        self.bridge._learned, before = {"name": "rocking a toy kayak", "learned": True, "unasked": True}, len(self.chat_requests)
        self.chat_script = [{"text_chunks": ["Oh, that. "]}] * 4
        for asked in ("What was that?", "Where did you get it?", "Is it yours?", "Anyway."):
            await self.bridge.run_turn(text=asked)
        self.assertEqual(["rocking a toy kayak" in r["body"]["messages"][-1]["content"] for r in self.chat_requests[before:]],
                         [True, True, True, False])

    async def test_the_story_of_a_scene_is_told_over_the_scene(self):
        self.bridge._dreams = ["me", "scene"]
        stage = {"active_scene": "studio"}
        self.bridge.hub = SimpleNamespace(telemetry=stage, note_async_scene_staging=lambda: None)

        async def mind(text, **_):
            yield BotEvent("text_delta", text="Close your eyes")  # what it says first needs no full stop
            yield BotEvent("direct", scene="scene", text=f"A whale {text}.")
            yield BotEvent("text_delta", text="There it is, singing. ")
            yield BotEvent("turn_end")
        self.bridge.adapter.stream_turn = mind
        said = lambda: [c["text"] for c in self.spoken_calls]

        async def tell(text):
            self.spoken_calls.clear()
            turn = asyncio.create_task(self.bridge.run_turn(text=text))
            await asyncio.sleep(0.3)
            self.assertEqual(len(said()), 1)
            self.assertIn("Close your eyes", said()[0])
            return turn

        turn = await tell("sleeps")
        stage["active_scene"] = self.dreams[-1][1]["scene"]
        await turn
        self.assertIn("There it is", said()[1])

        # One that is not coming does not keep her quiet, and nor does a caller who cuts in.
        with patch("bridge.call_session.SCENE_ARRIVES", 0.5):
            await (await tell("dives"))
            self.assertIn("There it is", said()[1])
        turn = self.bridge._turn_task = await tell("leaps")
        await self.bridge.barge_in(reason="test")
        await asyncio.wait({turn}, timeout=1)
        self.assertTrue(turn.done())
        self.assertEqual(len(said()), 1)
        self.bridge._dream = ""

    async def test_completed_background_tool_defers_while_user_speaking_and_folds_into_next_turn(self):
        cal_gate = asyncio.Event()

        async def lookup_calendar(_args: dict) -> dict:
            await cal_gate.wait()
            return {"next_meeting": "2:00 PM Design Review"}

        self.bridge.tool_manager.register(
            "lookup_calendar",
            "Check upcoming calendar events.",
            {"type": "object", "properties": {}},
            lookup_calendar,
            background=True,
        )

        self.chat_script = [
            # Bare tool call remains silent.
            {"text_chunks": [], "tool_calls": [{"id": "call_c1", "name": "lookup_calendar", "arguments": {}}]},
            # Next foreground turn after user finishes speaking -> receives folded result!
            {"text_chunks": ["Sure! Also your calendar just came back — Design Review is at 2 PM. "]},
        ]

        res1 = await self.bridge.run_turn(text="Check my calendar.")
        self.assertTrue(res1["ok"])
        self.assertFalse(self.spoken_calls)
        spoken_before = len(self.spoken_calls)

        # Simulate user currently speaking when calendar lookup finishes
        self.bridge.fast_vad._active = True
        cal_gate.set()
        await asyncio.sleep(0.08)
        # MUST NOT interrupt the speaking user with proactive delivery!
        self.assertEqual(len(self.spoken_calls), spoken_before)
        self.assertEqual(len(self.bridge.tool_manager.pending_deliveries()), 1)

        # User finishes speaking and submits Turn 2 -> completed result folds into Turn 2's trailing user message
        # (keeping system message[0] static for Bank-0 KV prefix cache hits)!
        self.bridge.fast_vad._active = False
        res2 = await self.bridge.run_turn(text="And remind me to grab coffee.")
        self.assertTrue(res2["ok"])
        self.assertEqual(
            self.chat_requests[0]["body"]["messages"][0]["content"],
            self.chat_requests[1]["body"]["messages"][0]["content"],
        )
        usr2 = self.chat_requests[1]["body"]["messages"][-1]["content"]
        self.assertIn("2:00 PM Design Review", usr2)
        # Marked delivered so there is NO duplicate proactive follow-up!
        self.assertEqual(self.bridge.tool_manager.pending_deliveries(), [])

    async def test_http_task_listing_and_explicit_cancellation(self):
        never = asyncio.Event()

        async def slow_job(_args: dict) -> str:
            await never.wait()
            return "done"

        self.bridge.tool_manager.register(
            "slow_job",
            "Long-running background job.",
            {"type": "object", "properties": {}},
            slow_job,
            background=True,
        )
        t = await self.bridge.tool_manager.spawn("c1", "slow_job", {})
        async with self.client.get("/v1/bridge/tasks") as r:
            self.assertEqual(r.status, 200)
            data = await r.json()
        self.assertEqual(len(data["tasks"]), 1)
        self.assertEqual(data["tasks"][0]["status"], "running")

        async with self.client.post(f"/v1/bridge/tasks/{t.task_id}/cancel") as r:
            self.assertEqual(r.status, 200)
            cdata = await r.json()
        self.assertTrue(cdata["ok"])
        self.assertEqual(self.bridge.tool_manager.get(t.task_id).status, "cancelled")

    async def test_voice_command_cancels_running_background_task_via_builtin_tool(self):
        never = asyncio.Event()

        async def slow_research(_args: dict) -> str:
            await never.wait()
            return "never"

        self.bridge.tool_manager.register(
            "deep_research",
            "Run a deep background search.",
            {"type": "object", "properties": {"topic": {"type": "string"}}},
            slow_research,
            background=True,
        )
        t = await self.bridge.tool_manager.spawn("c_res", "deep_research", {"topic": "NVFP4"})
        self.assertEqual(t.status, "running")

        self.chat_script = [
            {
                "text_chunks": ["No problem, cancelling that search right now. "],
                "tool_calls": [
                    {"id": "call_cancel", "name": "cancel_background_task", "arguments": {"task_id": t.task_id}}
                ],
            }
        ]
        res = await self.bridge.run_turn(text="Actually never mind, cancel that search.")
        self.assertTrue(res["ok"])
        self.assertEqual(self.bridge.tool_manager.get(t.task_id).status, "cancelled")
        self.assertEqual(self.bridge.tool_manager.running_tasks(), [])

    async def test_barge_in_uses_zero_freeze_silence_audio_queues_and_skips_local_sparkscore_ambush(self):
        class _FakeHub:
            def __init__(self):
                self.speaking_hint = True
                self.silenced = 0
                self.flushed = 0

            def silence_audio_queues(self):
                self.silenced += 1
                self.speaking_hint = False

            def flush_media_queues(self):
                self.flushed += 1

        hub = _FakeHub()
        self.bridge.hub = hub
        await self.bridge.barge_in(reason="test_zero_freeze")
        self.assertEqual(hub.silenced, 1)
        self.assertEqual(hub.flushed, 0)

        # In default `sparkscore_tone_mode="auto"`, local Glitter adapter NEVER lets SparkScore
        # race ahead of `/v1/chat/completions` on the critical path; it runs post-turn off-path!
        self.call_order.clear()
        self.bridge.config["enable_sparkscore_tone"] = True
        self.bridge.config["sparkscore_tone_mode"] = "auto"
        self.chat_script = [{"text_chunks": ["Fast answer with zero SparkScore contention! "]}]
        res = await self.bridge.run_turn(text="Test fast local path.")
        self.assertTrue(res["ok"])
        self.assertEqual(self.call_order[0], "chat")
        for _ in range(30):
            if self.systemone_calls > 0:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(self.call_order, ["chat", "systemone"])
        self.assertIn("timing", res)
        self.assertIsNotNone(res["timing"]["llm_ttft_ms"])
        self.assertIsNotNone(res["timing"]["first_speak_ack_ms"])

        # Warm endpoint warms Drama 3 voice registers + Bank-0 KV prefix
        async with self.client.post("/v1/bridge/warm") as r:
            self.assertEqual(r.status, 200)
            wdata = await r.json()
        self.assertTrue(wdata["warmed_voice"])
        self.assertTrue(wdata["warmed_kv"])
        self.assertEqual(self.voice_warm_calls, 1)

    async def test_words_decide_what_interrupts_a_reply(self):
        class _Hub:
            speaking_hint, levels = True, []

            def lower_voice(self, lowered):
                self.levels.append(lowered)

        hub = self.bridge.hub = _Hub()
        soft, long = make_sine(220.0, 0.1, amp=0.35) + make_silence(0.06), make_sine(220.0, 0.24, amp=0.35)
        for sound, words, meant, stops in (
                (soft, "Espera.", .9, True), (soft, "Mm-hmm.", .1, False), (soft, "", .9, False),
                (soft, "was old and", .9, False),  # its own voice, from the speakers
                (long, "Genau, wow.", .1, False), (long, "待って", .9, True), (long, "", .1, True),
                (long, "|Yeah.", .1, False), (long, "||Wait", .9, True),  # no word yet at the first try
                # Nobody to judge: whoever says more than a word wants to say something.
                (soft, "How old is it?", None, True), (soft, "Tuesday", None, False), (long, "Yeah", None, True)):
            with self.subTest(words=words, meant=meant, long=sound is long):
                self.bridge.fast_vad.reset()
                self.bridge._reply = Reply("Tell me a story.", 0, ["Once upon a time.", "The dragon was old, and she liked it."])
                self.stt_text_queue[:], before, self.means_stop = words.split("|") if words else ["", "", ""], self.barge_count, meant
                hub.levels.clear()
                await self.bridge.ingest_mic_pcm16k(sound)
                await self.bridge._weighing
                self.assertEqual((self.barge_count - before, self.bridge.fast_vad.in_turn), (int(stops), stops))
                self.assertEqual(hub.levels, [True, False] if sound is long else [False])  # softly until it is clear
        self.assertEqual(self.score_request["state"], "Speaker: The dragon was old, and she liked it.\nListener, meanwhile: Yeah")
        self.assertEqual(self.score_request["priority"], "over_speech")  # an engine that speaks answers no other
        # A "yeah" that goes on into a question is one utterance, with its first word.
        self.bridge.fast_vad.reset()
        self.stt_text_queue[:] = ["Yeah", "Yeah, but why"]
        for self.means_stop in (.1, .9):
            await self.bridge.ingest_mic_pcm16k(long)
            await self.bridge._weighing
        self.assertTrue(self.bridge.fast_vad.in_turn)
        self.assertEqual(len(self.bridge.fast_vad.sound()), 2 * len(long))

    async def test_an_interrupted_reply_is_remembered_as_far_as_it_was_heard(self):
        class _Hub:
            speaking_hint, voice_frames = False, 1000

            def voice_frames_due(self):
                return self.voice_frames

            def silence_audio_queues(self):
                pass

        hub = self.bridge.hub = _Hub()
        self.bridge.adapter.note_heard = AsyncMock()
        for seconds, heard in ((1.5, "Her name was Sable, and"), (0, ""), (60, "Her name was Sable, and she was old.")):
            self.bridge.history.clear()
            self.chat_script = [{"text_chunks": ["Her name was Sable, and she was old."]}]
            self.assertTrue((await self.bridge.run_turn(text="Tell me a story."))["ok"])
            hub.voice_frames += int(seconds * 25)
            await self.bridge.barge_in()
            self.bridge.adapter.note_heard.assert_awaited_once_with(heard)
            self.bridge.adapter.note_heard.reset_mock()
            self.assertEqual([m["content"] for m in self.bridge.history], ["Tell me a story."] + [heard] * bool(heard))
        await self.bridge.barge_in()  # nothing is being said now
        self.bridge.adapter.note_heard.assert_not_awaited()

    async def test_a_tools_result_is_captioned_and_outlives_an_interruption(self):
        hub = self.bridge.hub = SimpleNamespace(speaking_hint=False, voice_frames=1000, silence_audio_queues=lambda: None, voice_left=lambda: None)
        hub.voice_frames_due = lambda: hub.voice_frames
        shown, broadcast = [], self.bridge.broadcast

        async def hear(event):
            if event["type"] == "assistant.saying":
                shown.append(event["text"])
            await broadcast(event)
        self.bridge.broadcast = hear

        async def weather(_args):
            return {"temp_f": 42}
        self.bridge.tool_manager.register("weather", "Weather.", {"type": "object", "properties": {}}, weather, background=True)
        self.chat_script = [
            {"text_chunks": ["Let me check. "], "tool_calls": [{"id": "w", "name": "weather", "arguments": {}}]},
            {"text_chunks": ["It is forty-two degrees and clear in Denver. "]}]
        await self.bridge.run_turn(text="Weather?")
        for _ in range(100):
            if len(self.bridge.history) == 4:
                break
            await asyncio.sleep(.02)
        hub.voice_frames += 25
        await asyncio.sleep(.25)
        self.assertEqual(shown[-1], "It is forty-two degrees and clear in Denver.")
        await self.bridge.barge_in()
        self.assertEqual([m["content"] for m in self.bridge.history], [
            "Weather?", "Let me check.", "[Background result: weather={\"temp_f\": 42}]", "It is forty-two"])

    def test_a_word_that_sounds_like_the_name_may_be_the_name(self):
        from bridge.call_session import misheard
        for heard, name, word in (
            ("Hi Villa, quick question.", "vela", ("Villa", "Vela")),
            ("Hey Bella, quick question.", "vela", ("Bella", "Vela")),
            ("Hey Fella, quick question.", "vela", ("Fella", "Vela")),
            ("Dis, Véla, tu viens ?", "vela", ("Véla", "Vela")),
            ("What do you think, Wren?", "Ren", ("Wren", "Ren")),
            ("Aye aye, Captain Bran.", "Captain Brann", ("", "")),  # one of its names is enough
            ("Hey Bran.", "Captain Brann", ("Bran", "Brann")),
            ("We rented a villa in Spain.", "vela", ("villa", "Vela")),  # who it means is not for spelling to say
            ("Hi Villa. Vela, I mean.", "vela", ("", "")),
            ("Hey, open the tests.", "ren", ("", "")),
            ("Hi Callie, it's me.", "vela", ("", "")),
            ("你好。", "vela", ("", "")), ("Hi there.", "", ("", "")),
        ):
            with self.subTest(heard):
                self.assertEqual(misheard(name, heard), word)

    async def test_the_recognizer_is_told_the_names_it_may_hear(self):
        with tempfile.TemporaryDirectory() as state:
            self.bridge.minds = MindStore(state)
            for mind, words in (({"name": "vela"}, "Vela"), ({"name": "Mary Ann", "words": "Enntity,  Mary\nSørensen"}, "Mary,Ann,Enntity,Sørensen"),
                                ({"words": ""}, "Mary,Ann")):
                self.bridge.minds.put("vela", mind)
                await self.bridge._sync_mind("vela")
                await self.bridge._transcribe(b"RIFF", 1.0)
                self.assertEqual(self.stt_words, words)
            await self.bridge._sync_mind("pixel", Caller("pixel", AsyncMock()))  # somebody else's: what this one was told stays here
            await self.bridge._transcribe(b"RIFF", 1.0)
            self.assertEqual(self.stt_words, "Pixel")

    async def test_whoever_they_speak_to_is_called_by_its_name(self):
        self.bridge.config["presentation"] = {"avatar": {"displayName": "Vela"}}
        self.assertEqual(await self.bridge._by_name("Hola Vila, ¿qué tal?"), "Hola Vela, ¿qué tal?")
        self.assertEqual(self.score_request["state"], "Said on the phone: Hola Vila, ¿qué tal?")
        self.assertEqual(self.score_request["priority"], "over_speech")  # a reply is being written already
        for self.agreed in (.2, None):
            self.assertEqual(await self.bridge._by_name("My aunt Viola called."), "My aunt Viola called.")
        asked = self.systemone_calls
        self.assertEqual(await self.bridge._by_name("Hi Vela, how are you?"), "Hi Vela, how are you?")
        self.assertEqual(self.systemone_calls, asked)  # most of what is said costs nothing

    def test_captions_turn_where_a_sentence_ends(self):
        from bridge.call_session import caption_pages
        tower = ("The caps tower like cathedral domes, breathing out soft teal light, and the spores drift down like slow "
                 "violet snow.")
        self.assertEqual(caption_pages(["Eyes closed.", f"Glowing forest, mushroom country. {tower} No sun here."]), [
            "Eyes closed.", "Glowing forest, mushroom country.",  # said before and after it opened
            "The caps tower like cathedral domes, breathing out soft teal",
            "light, and the spores drift down like slow violet snow. No sun here."])  # in halves, no leftover word
        self.assertEqual(caption_pages(["Pretty calm, thanks. How's yours going?"]), ["Pretty calm, thanks. How's yours going?"])
        self.assertEqual(caption_pages(["Six counts out, and if six feels forced,", "go to eight."]),  # one sentence in two breaths
                         ["Six counts out, and if six feels forced, go to eight."])
        for size in range(1, 400, 7):
            text = ("word " * 80)[:size].strip()
            pages = caption_pages([text])
            self.assertEqual(" ".join(pages), text)
            self.assertLessEqual(max(map(len, pages)), 100)

    async def test_captions_keep_to_what_is_being_said(self):
        hub = self.bridge.hub = SimpleNamespace(speaking_hint=False, voice_frames=500, voice_left=lambda: hub.left, left=None)
        hub.voice_frames_due = lambda: hub.voice_frames
        shown, last, spoken = [], [], []

        async def broadcast(event):
            if event["type"] == "assistant.saying" and event["text"] not in shown:
                shown.append(event["text"])
            if event.get("last"):
                last.append(event["text"])
            if event["type"] == "assistant.spoken":
                spoken.append(time.monotonic())

        self.bridge.broadcast = broadcast
        story = ("Her name was Sable, and she was old enough to remember when the peaks below were still under water. "
                 "Every morning she climbed the same route, because the warm air over the ridge carried her for free.")
        self.chat_script = [{"text_chunks": [story]}]
        self.assertTrue((await self.bridge.run_turn(text="Tell me a story."))["ok"])
        await asyncio.sleep(.25)
        self.assertEqual(shown, [])  # she has not begun
        for _ in range(16):
            hub.voice_frames += 25
            await asyncio.sleep(.12)
        self.assertEqual(" ".join(shown), story)  # each line once, in turn
        self.assertTrue(all(len(line) <= 100 for line in shown))
        hub.left = 9
        await asyncio.sleep(.1)
        self.assertEqual((last, spoken), (shown[-1:], []))  # she says how it ends, and not yet when
        hub.left, over = 8, time.monotonic()
        await asyncio.sleep(.15)
        self.assertEqual(len(spoken), 1)
        self.assertLess(spoken[0] - over, .1)
        self.assertFalse([t for t in self.bridge._aux_tasks if t.get_coro().__name__ == "_caption"])

    async def test_background_tool_delivery_queues_cleanly_while_assistant_still_playing(self):
        class _SpeakingHub:
            speaking_hint = True

        self.bridge.hub = _SpeakingHub()
        gate = asyncio.Event()

        async def quick_job(_args: dict) -> dict:
            await gate.wait()
            return {"status": "ready"}

        self.bridge.tool_manager.register(
            "quick_job", "Run quick job.", {"type": "object", "properties": {}}, quick_job, background=True
        )
        await self.bridge.tool_manager.spawn("c_q1", "quick_job", {})
        self.chat_script = [{"text_chunks": ["Quick update — your job is ready! "]}]
        gate.set()
        for _ in range(50):
            if any("your job is ready" in c["text"] for c in self.spoken_calls):
                break
            await asyncio.sleep(0.02)
        self.assertTrue(any("your job is ready" in c["text"] for c in self.spoken_calls))
        # Because hub.speaking_hint was True, Segment 0 MUST have `queue=True` (zero mid-sentence cutoff!)
        delivered = [c for c in self.spoken_calls if "your job is ready" in c["text"]][0]
        self.assertTrue(delivered["queue"])

    async def test_late_first_clause_goes_directly_to_live_speech(self):
        self.staged_enabled = True
        self.stt_text_queue = ["Did you get that?"]
        self.chat_script = [{"text_chunks": ["That was quite a surprise. "]}]
        # Both events in the same packet. The draft has no time to prepare.
        await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25) + make_silence(0.36))
        result = await asyncio.wait_for(self.bridge._turn_task, timeout=2)
        self.assertEqual(result["timing"]["stage_outcome"], "no_lead")
        self.assertEqual(result["timing"]["stage_waiting_for"], "transcript")
        self.assertIsNotNone(result["timing"]["draft_token_ms"])
        self.assertEqual(self.stage_calls, [])
        self.assertEqual(self.commit_staged_calls, [])
        self.assertEqual(len(self.spoken_calls), 1)

    async def test_stage_in_flight_does_not_race_commit(self):
        self.staged_enabled = True
        self.stage_gate.clear()
        self.stt_text_queue = ["How does it look?"]
        self.chat_script = [{"text_chunks": ["I like the one on the left. "]}]
        await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25) + make_silence(0.14))
        for _ in range(100):
            if self.stage_calls:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(len(self.stage_calls), 1)
        await self.bridge.ingest_mic_pcm16k(make_silence(0.22))
        await asyncio.sleep(0.02)
        self.assertEqual(self.commit_staged_calls, [])
        self.stage_gate.set()
        result = await asyncio.wait_for(self.bridge._turn_task, timeout=2)
        self.assertEqual(result["timing"]["stage_outcome"], "committed")
        self.assertEqual(len(self.commit_staged_calls), 1)
        self.assertEqual(self.spoken_calls, [])

    async def test_stalled_stage_falls_back_once_without_a_second_deadline(self):
        self.staged_enabled = True
        self.stage_gate.clear()
        self.stt_text_queue = ["Did you hear me?"]
        self.chat_script = [{"text_chunks": ["That was quite a surprise. "]}]
        await self.bridge.ingest_mic_pcm16k(make_sine(220., 0.20, amp=0.25) + make_silence(.14))
        for _ in range(100):
            if self.stage_calls:
                break
            await asyncio.sleep(.01)
        self.assertEqual(len(self.stage_calls), 1)
        # The prefill budget elapsed before the caller finished speaking.
        self.bridge._spec_draft.stage.started_at -= 1
        await self.bridge.ingest_mic_pcm16k(make_silence(.22))
        try:
            result = await asyncio.wait_for(self.bridge._turn_task, .65)
        finally:
            self.stage_gate.set()
        self.assertEqual(result["timing"]["stage_outcome"], "stage_timeout")
        self.assertEqual(self.commit_staged_calls, [])
        self.assertEqual(len(self.spoken_calls), 1)

    async def test_prefill_header_allows_commit_before_stage_body(self):
        self.staged_enabled = self.early_headers = True
        self.stt_text_queue = ["How did it go?"]
        self.chat_script = [{"text_chunks": ["It went better than I expected. "]}]
        await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25) + make_silence(0.14))
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), timeout=0.75)
        self.assertFalse(self.bridge._spec_draft.stage.task.done())
        await self.bridge.ingest_mic_pcm16k(make_silence(0.22))
        result = await asyncio.wait_for(self.bridge._turn_task, timeout=0.75)
        self.assertTrue(self.promoted.is_set())
        self.assertEqual(result["timing"]["stage_outcome"], "committed")
        self.assertEqual(self.spoken_calls, [])

    async def test_background_work_waits_for_the_renderer(self):
        self.bridge.hub = type("BusyHub", (), {"speaking_hint": True})()
        self.bridge.config.update(enable_sparkscore_tone=True, sparkscore_tone_mode="auto")
        await self.bridge.run_turn(text="What a day!")
        await asyncio.sleep(0.02)
        self.assertEqual(self.systemone_calls, 0)
        self.bridge.hub.speaking_hint = False
        for _ in range(100):
            if self.systemone_calls:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(self.systemone_calls, 1)

    def _enable_autonomic_lite(self):
        self.staged_enabled = True
        self.stt_text_queue = ["I might have to get him a little raincoat."]
        self.bridge.config.update(enable_sparkscore_tone=True, sparkscore_tone_mode="auto",
                                  voice_consistency_mode="anchored")
        self.bridge.fast_vad.commit_hangover_frames = 33
        self.bridge.adapter.is_lite = self.bridge.adapter.casual = self.bridge.adapter.autonomic = True
        self.caller_hints = []
        self.text_ready = asyncio.Event()

        async def spoken(_text, *, commit_event=None, system_hint, **kwargs):
            self.caller_hints.append(system_hint)
            await self.text_ready.wait()
            yield BotEvent(kind="text_delta", text="Good call, that'll help")
            yield BotEvent(kind="speech_complete")
            if commit_event:
                await commit_event.wait()
            yield BotEvent(kind="turn_end")

        self.bridge.adapter.stream_turn = spoken

    def _enable_phone_clips(self):
        self._enable_autonomic_lite()
        self.bridge.config["presentation"] = {"avatar": {
            "gestures": ["nod", "lookup-note", "lookup-scroll", "lookup-phone"],
            "working": {"lookup-note": "writes in a notebook", "lookup-scroll": "scrolls on a phone",
                        "lookup-phone": "looks something up on a phone"}}}
        self.bridge._call_owner = SimpleNamespace(closed=False, send_json=self._ignore_job)
        return self.bridge._call_owner

    async def _ignore_job(self, event):
        pass

    def _enable_pauses(self):
        ws = self._enable_phone_clips()
        self.bridge.adapter.info = {"features": ["callPause"]}
        self.requests = []

        async def request(op, token="", failed=""):
            self.requests.append((op, token or failed))
            if op == "pause_spoken":
                return {"ok": True}
            return {"line": "The picture would make a great card.", "id": "candidate"}
        self.bridge.adapter.pause_request = request
        return ws

    async def test_one_directed_word_without_a_new_caller_turn(self):
        self._enable_pauses()
        warmed = asyncio.Event()
        self.bridge._fire_kv_warm = warmed.set
        self.bridge._consider_pause(after=.8)
        await self.bridge._pause_task
        await self.bridge._turn_task
        await asyncio.wait_for(warmed.wait(), 1)
        self.assertEqual(self.requests, [("pause", ""), ("pause_spoken", "candidate")])
        self.assertEqual(len(self.spoken_calls), 1)
        self.assertEqual(self.bridge.history, [])  # The session owns its transcript.
        self.assertEqual(self.systemone_calls, 1)
        self.bridge._consider_pause()  # a lull is for a mind with moments of its own
        self.assertEqual(len(self.requests), 2)

    async def test_the_first_phrase_is_short_enough_to_be_ready_in_time(self):
        self._enable_pauses()
        sp = self.bridge._sentence_splitter()
        self.assertEqual(sp.push("Oh, a cabin in the snow? I would "), ["Oh, a cabin in the snow?"])
        sp = self.bridge._sentence_splitter()
        self.assertEqual(sp.push("Hmm. That would "), [])  # too little to fill the time the rest takes

    async def test_long_work_begins_with_a_word_and_then_the_hands(self):
        ws = self._enable_pauses()
        b, self.score_choice = self.bridge, "lookup-note"
        b.work_gesture_seconds = 60
        await b._call_job(ws, dict(stage="progress", id="a", name="draw", label="Drawing", long=True))
        await asyncio.sleep(.3)
        self.assertEqual((self.requests, self.motion_calls), ([], []))  # hands in the air would hold the line up
        await b._on_playback_drained("Draw me a boat", "", False, "One boat.")  # the reply before it adds none
        await b._pause_task
        await b._turn_task
        self.assertEqual(self.requests, [("pause", ""), ("pause_spoken", "candidate")])
        await asyncio.sleep(.1)
        self.assertEqual((self.motion_calls, len(self.spoken_calls)), (["lookup-note"], 1))
        await asyncio.sleep(1)
        self.assertEqual(len(self.requests), 2)  # once is enough

    async def test_what_is_found_soon_is_not_talked_away(self):
        ws = self._enable_pauses()
        b, self.score_choice = self.bridge, "lookup-note"
        b._manner = {"pause": .8}
        await b._call_job(ws, dict(stage="progress", id="a", name="research", label="Searching"))
        await b._on_playback_drained("What is in the news?", "", False, "Let me see.")
        await asyncio.sleep(1)
        self.assertEqual((self.requests, self.spoken_calls), ([], []))
        self.assertEqual(self.motion_calls, ["lookup-note"])

    async def test_a_word_to_pass_the_time_is_dropped_when_the_time_is_over(self):
        ws = self._enable_pauses()
        b = self.bridge
        answer = b.adapter.pause_request

        async def slow(op, token="", failed=""):
            if op == "pause":  # on screen before the line is written
                await b._call_job(ws, dict(stage="display", id="a", name="draw"))
            return await answer(op, token, failed)
        b.adapter.pause_request = slow
        await b._call_job(ws, dict(stage="progress", id="a", name="draw", label="Drawing", long=True))
        await b._pause_task
        self.assertEqual(self.requests, [("pause", ""), ("discard_pause", "")])
        self.assertEqual(self.spoken_calls, [])

    async def test_a_word_is_asked_for_when_the_hands_are_down(self):
        self._enable_pauses()
        b, down = self.bridge, asyncio.Event()
        b._staging = asyncio.create_task(down.wait())
        b._consider_pause(after=.8)
        await asyncio.sleep(1)
        self.assertEqual(self.requests, [])  # what it was about may be over by then
        down.set()
        await b._pause_task
        await b._turn_task
        self.assertEqual(len(self.spoken_calls), 1)

    async def test_a_gesture_that_would_not_work_is_owned_up_to(self):
        self._enable_pauses()
        self.bridge._manner = {"pause": 60}  # which does not hold this up
        self.bridge.learn_gesture = lambda *_: False
        await self.bridge.perform("nova", "bow")
        self.assertEqual(self.bridge._learned, {"name": "bow", "learned": False})
        await self.bridge._pause_task
        await self.bridge._turn_task
        self.assertEqual(self.requests, [("pause", "bow"), ("pause_spoken", "candidate")])
        self.assertEqual((len(self.spoken_calls), self.bridge._learned), (1, {}))  # said, so not to be said again

    async def test_resumption_cancels_inflight_pause_and_prevents_delivery(self):
        self._enable_pauses()
        b = self.bridge
        started = asyncio.Event()
        discarded = asyncio.Event()

        async def request(op, token="", failed=""):
            if op == "pause":
                started.set()
                await asyncio.sleep(2)
                return {"id": "late", "line": "Too late."}
            self.assertEqual(op, "discard_pause")
            discarded.set()
        b.adapter.pause_request = request
        b._consider_pause(after=.8)
        await asyncio.wait_for(started.wait(), 2)
        await b.ingest_mic_pcm16k(make_sine(240, .18))
        await asyncio.wait_for(discarded.wait(), 1)
        self.assertEqual(self.spoken_calls, [])
        self.assertEqual(self.barge_count, 0)

    async def test_pause_respects_owner_caller_and_tool_boundaries(self):
        ws = self._enable_pauses()
        b = self.bridge
        b._answers = ["job"]
        b._consider_pause(after=.8)
        await b._pause_task
        self.assertEqual(self.requests, [])
        b._answers, b._pause_task = [], None
        b.adapter.info = {"features": []}
        b._consider_pause(after=.8)
        self.assertIsNone(b._pause_task)
        b.adapter.info = {"features": ["callMoments"]}
        b._manner = {"pause": 0}
        b._consider_pause()
        self.assertIsNone(b._pause_task)
        b.adapter.info = {"features": ["callPause"]}
        b._consider_pause(after=.8)
        await asyncio.sleep(.02)
        ws.closed = True
        await b._pause_task
        self.assertEqual(self.requests, [])
        ws.closed = False
        b._consider_pause()
        await asyncio.sleep(.02)
        await b.ingest_mic_pcm16k(make_sine(240, .18))
        self.assertIsNone(b._pause_task)
        self.assertEqual(self.spoken_calls, [])

    def _free_to_speak(self, *lines):
        """A mind of its own on the call: it answers, and in a lull it may say something or nothing."""
        b = self.bridge
        self._listen_closely()
        adapter, self.turns, self.told = b.adapter, [], []
        adapter.casual = adapter.autonomic = False
        adapter.registration, adapter.info = object(), {"features": ["callMoments"], "classifier": False}
        b._manner = {"pause": .8}
        lines = list(lines)

        async def stream_turn(text, *, lull=0, cancel_event=None, **_):
            self.turns.append((text, lull))
            if line := lines.pop(0) if lines else "":
                yield BotEvent(kind="text_delta", text=line)
            yield BotEvent(kind="turn_end")

        async def preview(text, **_):
            return {"text": "No way, that was my idea!", "tone": ""}
        adapter.stream_turn, adapter.preview, adapter.cancel_preview = stream_turn, preview, AsyncMock()
        kept = patch("bridge.call_session.policy", return_value={
            "disconnect": "detach", "preview": "readonly", "retainTranscript": False})
        kept.start()
        self.addCleanup(kept.stop)
        tell, b.broadcast = b.broadcast, lambda event: (self.told.append(event["type"]), tell(event))[1]
        return b

    async def test_in_a_lull_the_mind_may_say_something_of_its_own_as_often_as_it_likes(self):
        b = self._free_to_speak("Hello there.", "That song is still in my head.", "", "And another thing!")
        await b._launch_turn(text="Hi")
        for _ in range(3):
            await asyncio.sleep(0)
            await b._pause_task
            await b._turn_task
        self.assertEqual([text for text, _ in self.turns], ["Hi", "", "", ""])
        lulls = [lull for _, lull in self.turns]
        self.assertEqual(lulls[0], 0)
        self.assertTrue(.7 < lulls[1] < lulls[2] < lulls[3], lulls)  # it is asked less often the longer nobody speaks
        self.assertEqual([call["text"] for call in self.spoken_calls],
                         ["Hello there.", "That song is still in my head.", "And another thing!"])
        self.assertEqual(self.told.count("user.transcript"), 1)  # nobody said anything
        self.assertEqual(b.history, [])

    async def test_a_lull_is_offered_after_every_turn_whatever_came_of_it(self):
        b = self._free_to_speak("", "Still here.")
        turn = b._launch_turn(text="Hm.")
        await turn
        await asyncio.sleep(0)
        await b._pause_task
        await b._turn_task
        self.assertEqual([text for text, _ in self.turns], ["Hm.", ""])
        await b.ingest_mic_pcm16k(make_sine(240, .18), owner=b._call_owner)
        self.assertEqual(b._lulls, 0)
        self.assertIsNone(b._pause_task)  # they talk

    async def test_the_quiet_comes_after_a_reply_that_was_ready_ahead(self):
        b = self._free_to_speak("Still here.")
        b.hub = SimpleNamespace(speaking_hint=False)
        b._consider_pause(after=.8)  # the turn has ended, and its voice is only on its way
        await asyncio.sleep(.3)
        b.hub.speaking_hint = True
        await asyncio.sleep(.9)
        self.assertEqual(self.turns, [])
        b.hub.speaking_hint = False
        await asyncio.sleep(.5)
        self.assertEqual(self.turns, [])
        await asyncio.wait_for(b._pause_task, 1)
        await b._turn_task
        self.assertEqual([text for text, _ in self.turns], [""])

    async def test_whoever_is_called_may_speak_first(self):
        b = self._free_to_speak("Oh, hi!")
        b._lulls = 6  # the call before ended in silence
        there = b.hub = SimpleNamespace(speaking_hint=False, has_live_frame=False, has_active_viewers=lambda: True)
        b._consider_pause(began=True)
        await asyncio.sleep(1)
        self.assertEqual(self.turns, [])  # they neither see nor hear anybody yet
        there.has_live_frame = True
        await asyncio.wait_for(b._pause_task, 1.5)
        await b._turn_task
        self.assertEqual([text for text, _ in self.turns], [""])
        self.assertEqual([call["text"] for call in self.spoken_calls], ["Oh, hi!"])
        self.assertEqual(b._lulls, 1)

    async def test_a_hello_that_came_by_itself_is_not_followed_by_another(self):
        b = self._free_to_speak("Oh, hi!")
        b._consider_pause(began=True)
        first = b._pause_task
        self.assertTrue(await b._speak_proactive_text("Hey, you."))
        await asyncio.wait({first})
        self.assertEqual(self.turns, [])

    async def test_a_lull_is_offered_after_what_is_said_outside_a_turn_too(self):
        b = self._free_to_speak("So, how was it?", "Anyway.")
        self.assertTrue(await b._speak_proactive_text("Hey, you."))  # a hello, or what came of a job
        await b._pause_task
        await b._turn_task
        self.assertEqual([text for text, _ in self.turns], [""])

    async def test_a_mind_with_both_says_a_word_to_pass_the_time_and_has_the_lulls_after_it(self):
        self._enable_pauses()
        request = self.bridge.adapter.pause_request
        b = self._free_to_speak("Nearly there, I think.")
        b.adapter.info, b.adapter.pause_request = {"features": ["callPause", "callMoments"], "classifier": False}, request
        with patch.object(b, "_direct_delivery", return_value=True):
            await b._call_job(b._call_owner, dict(stage="progress", id="a", name="draw", label="Drawing", long=True))
            await b._pause_task
            await b._turn_task
            self.assertEqual(self.requests, [("pause", ""), ("pause_spoken", "candidate")])
            await b._pause_task
            await b._turn_task
        self.assertEqual([text for text, _ in self.turns], [""])
        self.assertEqual(len(self.requests), 2)

    async def test_a_mind_that_drafts_its_turns_cuts_in_as_well(self):
        b = self._free_to_speak()
        self.bursts, confirmed = .9, []

        async def stream_turn(text, *, commit_event=None, cancel_event=None, **_):
            yield BotEvent(kind="text_delta", text="No way, that was my idea!")
            yield BotEvent(kind="text_delta", text=" You know it was.")
            await commit_event.wait()
            confirmed.append(text)
            yield BotEvent(kind="turn_end")
        b.adapter.stream_turn = stream_turn
        self._stage()
        self.stt_text_queue = ["So then I told them the whole thing was mine"] * 9
        with patch("bridge.call_session.policy", return_value={"disconnect": "dispose", "preview": "draft", "retainTranscript": False}):
            await self._say(.3)
            for _ in range(100):
                if b._turn_task:
                    break
                await asyncio.sleep(.01)
            await asyncio.wait_for(b._turn_task, 2)
        self.assertEqual(confirmed, ["So then I told them the whole thing was mine"])

    async def test_whoever_speaks_in_a_lull_takes_it(self):
        b = self._free_to_speak()
        started, stopped = asyncio.Event(), asyncio.Event()

        async def slow(text, *, lull=0, cancel_event=None, **_):
            started.set()
            await cancel_event.wait()
            stopped.set()
            yield BotEvent(kind="turn_end")
        b.adapter.stream_turn = slow
        b._consider_pause()
        await asyncio.wait_for(started.wait(), 2)
        await b.ingest_mic_pcm16k(make_sine(240, .18), owner=b._call_owner)
        self.assertTrue(b._turn_task.done())
        self.assertEqual(self.spoken_calls, [])

    async def _hear(self, seconds, level=.25):
        """Their voice, in the small pieces it comes in."""
        for _ in range(round(seconds / .02)):
            await self.bridge.ingest_mic_pcm16k(make_sine(220, .02, level), owner=self.bridge._call_owner)
            await asyncio.sleep(0)

    async def test_it_can_cut_in_and_be_cut_in_on(self):
        b = self._free_to_speak("No way, that was my idea!")
        self.stt_text_queue = ["So then I told them the whole thing was mine"] * 9
        self.bursts, self.means_stop = .9, .9
        self._stage()
        hub = b.hub
        await self._say(.3)
        while b._turn_task is None:
            await asyncio.sleep(.01)
        await asyncio.wait_for(b._turn_task, 2)
        self.assertEqual(self.turns, [("So then I told them the whole thing was mine", 0)])
        self.assertFalse(b.fast_vad.in_turn)
        # They need a moment to notice, and what they say in it stops nothing.
        await self._hear(.5)
        self.assertEqual((self.barge_count, b.fast_vad.in_turn), (0, False))
        hub.speaking_hint = hub._last_broadcast_was_speaking = True
        hub.voice_frames = 10
        await self._hear(.5)
        self.assertEqual(self.barge_count, 0)
        # They go on all the same: the floor is theirs again.
        hub.voice_frames = 30
        self.stt_text_queue = ["and nobody believed me at all"] * 9
        await self._hear(.5)
        for _ in range(40):
            if self.barge_count:
                break
            await asyncio.sleep(.02)
        self.assertEqual(self.barge_count, 1)
        self.assertTrue(b.fast_vad.in_turn)

    async def test_it_lets_them_finish_unless_it_cannot_hold_it(self):
        b = self._free_to_speak("Mine!")
        self._stage()
        self.stt_text_queue = ["So then I told them"] * 9
        await self._say(.3)
        await asyncio.sleep(.1)
        self.assertEqual(self.score_request["priority"], "over_speech")
        self.assertIn("So then I told them", self.score_request["state"])
        self.assertIn("No way, that was my idea!", self.score_request["state"])
        self.assertEqual((self.turns, b.fast_vad.in_turn), ([], True))

    async def test_a_mind_without_moments_never_cuts_in(self):
        b = self._free_to_speak("Mine!")
        self._stage()
        b.adapter.info, self.bursts = {"features": [], "classifier": False}, .9
        self.stt_text_queue = ["So then I told them"] * 9
        await self._say(.3)
        await asyncio.sleep(.1)
        self.assertEqual((self.turns, self.systemone_calls), ([], 0))
        b._consider_pause()
        self.assertIsNone(b._pause_task)

    async def test_a_hello_is_said_even_while_they_talk(self):
        b = self._free_to_speak()
        self.stt_text_queue = ["Hello?"] * 9
        await self._say(.3)
        self.assertTrue(b._is_user_speaking())
        await b._speak_up("Hey, you.", "warm")
        self.assertEqual([call["text"] for call in self.spoken_calls], ["Hey, you."])
        self.assertTrue(b._is_user_speaking())  # and none of their words is lost

    async def test_a_long_story_is_heard_from_its_first_word_to_its_last(self):
        b = self._free_to_speak("What a day.")
        b.fast_vad.max_frames = HybridFastVAD().max_frames
        clips = []

        async def read(wav, timeout):
            clips.append(len(wav) / 32000)
            return {"text": f"part {len(clips)}"}
        with patch.object(b, "_read", side_effect=read):
            voice = b.fast_vad
            for _ in range(65):
                self.assertNotIn("turn_end", [event.kind for event in voice.push_pcm(make_sine(220, 1))])
            self.assertGreater(len(voice.partial_audio()), 64 * 32000)
            # Quietest 25 seconds in, so that is where it is cut.
            pcm = make_sine(220, 25) + make_silence(.2) + make_sine(220, 30)
            self.assertEqual((await b._transcribe(pcm16k_to_wav(pcm), 1))["text"], "part 1 part 2 part 3")
            self.assertAlmostEqual(clips[0], 25.1, delta=.15)
            self.assertTrue(all(seconds < 28.1 for seconds in clips), clips)
            self.assertAlmostEqual(sum(clips), 55.2, delta=.1)
            # What has been read once is not read again as the story goes on.
            self.assertEqual((await b._transcribe(pcm16k_to_wav(pcm + make_sine(220, 1)), 1))["text"], "part 1 part 2 part 4")
            self.assertEqual((await b._transcribe(pcm16k_to_wav(make_sine(220, 3)), 1))["text"], "part 5")

    async def test_a_gesture_somebody_waited_for_is_not_talked_over(self):
        self.active_clip = "idle-warm"
        await self.bridge.perform("nova", "bow")
        self.chat_script = [{"text_chunks": ["Like that? "]}]
        turn = asyncio.create_task(self.bridge.run_turn(text="Yeah, exactly."))
        for clip in ("idle-warm", "forged_bow", "forged_bow"):  # on its way, then on screen
            self.active_clip = clip
            await asyncio.sleep(0.25)
            self.assertEqual(self.spoken_calls, [])
        self.active_clip = "idle-warm"
        await turn
        self.assertEqual([c["text"] for c in self.spoken_calls], ["Like that?"])
        # One that never appears holds nobody up for long.
        self.bridge.gesture_arrives = 0.2
        await self.bridge.perform("nova", "curtsy")
        self.chat_script = [{"text_chunks": ["Hm. "]}]
        began = time.monotonic()
        await self.bridge.run_turn(text="Well?")
        self.assertLess(time.monotonic() - began, 1)

    async def test_a_gesture_made_without_a_word_is_a_whole_turn(self):
        told, warmed = [], []

        async def hear(event):
            told.append(event)
        self.bridge.broadcast, self.bridge._moves = hear, ["nod"]
        self.bridge._fire_kv_warm = lambda: warmed.append(1)
        self.chat_script = [{"text_chunks": [], "tool_calls": [{"id": "g", "name": "gesture", "arguments": {
            "name": "nod", "description": "Nod."}}]}]
        await self.bridge.run_turn(text="Nod for me.")
        for _ in range(100):
            if warmed and self.motion_calls:
                break
            await asyncio.sleep(0.02)
        self.assertEqual((self.spoken_calls, self.motion_calls, warmed), ([], ["nod"], [1]))
        self.assertEqual([e["text"] for e in told if e["type"] == "assistant.turn_end"], [""])

    async def test_a_gesture_somebody_asked_for_has_the_stage_to_itself(self):
        self._enable_pauses()
        b, self.score_choice = self.bridge, "nod"

        async def turn(gesture=""):
            b._turn_task = asyncio.current_task()
            if gesture:
                await b.perform(b.config["entity"], gesture)
            await b._on_playback_drained("Make a heart", "", False, "Here it is.")
            await asyncio.sleep(.1)
        await asyncio.create_task(turn("heart-hands"))
        self.assertEqual(self.motion_calls, ["heart-hands"])  # no nod on top of it
        await asyncio.create_task(turn())
        self.assertEqual(self.motion_calls, ["heart-hands", "nod"])

    async def test_a_mind_that_keeps_its_own_memory_has_the_same_body(self):
        b, self.score_choice = self.bridge, "nod"
        self._enable_pauses()
        with patch("bridge.call_session.policy", return_value={"disconnect": "detach", "preview": "readonly"}):
            await b._on_playback_drained("Hi", "", False, "Hello there.")
            await asyncio.sleep(.1)
        self.assertEqual(self.motion_calls, ["nod"])
        self.assertIsNone(b._pause_task)  # it speaks up when it wants to

    async def test_what_a_mind_says_unasked_waits_for_the_line_before_it(self):
        b = self.bridge
        with patch.object(b, "_is_assistant_playing", side_effect=[True, True] + [False] * 50), \
                patch.object(b, "_speak_proactive_text", AsyncMock(return_value=True)) as spoken:
            b._listen_to_mind()
            b.adapter.on_unprompted("Look, snow!", "excited")
            await asyncio.sleep(.05)
            spoken.assert_not_awaited()
            await asyncio.sleep(.2)
            spoken.assert_awaited_once_with("Look, snow!", tone="excited", requested=False, over=True)

    async def test_motion_only_on_current_pack_vote(self):
        ws = self._enable_phone_clips()
        self.score_choice = "lookup-note"
        job = dict(stage="progress", id="a", name="background", label="Running")
        await self.bridge._call_job(ws, job)
        await self.bridge._call_job(ws, job)
        await asyncio.sleep(.08)
        self.assertEqual(self.motion_calls, ["lookup-note"])
        self.assertEqual(self.systemone_calls, 1)
        for choice in ("none", "unknown"):
            self.score_choice = choice
            self.assertFalse(await self.bridge._choose_motion(ws, "Continuing"))
        self.score_choice = "lookup-phone"
        await self.bridge._call_job(ws, dict(job, stage="done"))
        self.assertFalse(await self.bridge._choose_motion(ws, "Stale", job="a"))
        ws.closed = True
        self.assertFalse(await self.bridge._choose_motion(ws, "After disconnect"))
        self.assertEqual(self.motion_calls, ["lookup-note"])

    async def test_work_looks_like_work_until_it_is_done(self):
        ws = self._enable_phone_clips()
        self.bridge.work_gesture_seconds = .05
        self.score_choice = "lookup-note"
        job = dict(stage="progress", id="a", name="background", label="Running")
        await self.bridge._call_job(ws, job)
        await asyncio.sleep(.2)
        self.assertNotIn("lookup-note", self.score_request["questions"]["gesture"]["criteria"])  # not twice in a row
        self.assertNotIn("none", self.score_request["questions"]["gesture"]["criteria"])
        self.assertNotIn("nod", self.score_request["questions"]["gesture"]["criteria"])
        self.score_choice = "lookup-phone"
        await asyncio.sleep(.1)
        self.assertEqual(self.motion_calls[0], "lookup-note")
        self.assertIn("lookup-phone", self.motion_calls)
        for one, next_one in zip(self.motion_calls, self.motion_calls[1:]):  # also when the choice was no help
            self.assertNotEqual(one, next_one)
        self.bridge.hub = SimpleNamespace(speaking_hint=True)  # talking over it is enough to look at
        await asyncio.sleep(.06)
        before = len(self.motion_calls)
        await asyncio.sleep(.15)
        self.assertEqual(len(self.motion_calls), before)
        self.bridge.hub = None
        last = self.motion_calls[-1]
        await self.bridge._call_job(ws, dict(job, stage="display"))
        await self.bridge._call_job(ws, dict(job, stage="done"))
        await asyncio.sleep(.1)
        self.assertEqual(len(self.motion_calls), before)
        self.assertEqual(self.dropped_moves, [last])  # what has not begun yet would come too late

    async def test_an_answer_never_waits_for_hands_nobody_asked_to_see(self):
        ws = self._enable_phone_clips()
        self.score_choice = self.active_clip = "lookup-note"
        self.text_ready.set()
        await self.bridge._call_job(ws, dict(stage="progress", id="a", name="background", label="Running"))
        await asyncio.sleep(.25)
        self.assertFalse(self.bridge._staging.done())
        began = time.monotonic()
        await self.bridge.run_turn(text="How is it going?")
        self.assertTrue(self.spoken_calls)
        self.assertLess(time.monotonic() - began, 1)
        # One the caller asked for is what they are looking at.
        self.active_clip = "nod"
        await self.bridge.perform("nova", "nod")
        spoken = len(self.spoken_calls)
        answer = asyncio.create_task(self.bridge.run_turn(text="How is it going?"))
        await asyncio.sleep(.6)
        self.assertEqual(len(self.spoken_calls), spoken)
        self.active_clip = "idle-warm"
        await answer
        self.assertGreater(len(self.spoken_calls), spoken)

    async def test_a_result_waits_until_the_work_is_put_down(self):
        ws = self._enable_phone_clips()
        self.score_choice, self.active_clip = "lookup-note", "idle-warm"
        self.bridge.adapter.control_job = AsyncMock()
        job = dict(stage="progress", id="a", name="background", label="Running")
        await self.bridge._call_job(ws, job)
        await asyncio.sleep(.15)
        self.active_clip = "lookup-note"
        await asyncio.sleep(.25)
        told = asyncio.create_task(self.bridge._call_job(ws, dict(job, stage="done", message="It is on Tuesday.")))
        await asyncio.sleep(.8)
        self.assertEqual(self.spoken_calls, [])  # with a phone in the hand
        self.active_clip = "idle-warm"
        await told
        self.assertEqual(len(self.spoken_calls), 1)
        # A move that had not begun by then holds nothing up.
        await self.bridge._call_job(ws, dict(job, id="b"))
        await asyncio.sleep(.15)
        began = time.monotonic()
        await self.bridge._call_job(ws, dict(job, id="b", stage="done", message="It is on Friday."))
        self.assertEqual(len(self.spoken_calls), 2)
        self.assertLess(time.monotonic() - began, 1.2)

    def _enable_surprises(self):
        ws, b = self._enable_phone_clips(), self.bridge
        b.config["entity"] = "nova"
        b.config["presentation"]["avatar"].update(
            gestures=["nod", "stylus", "air-guitar"], learned=["stylus", "air-guitar"], working={"stylus": "taps a stylus"})
        b._manner = {"like": "a retired pirate", "surprises": 100}
        self.filmed = []
        b.hub = SimpleNamespace(telemetry={"active_scene": "studio"}, speaking_hint=False)
        b.scenes = {"dream-1": "a beach"}
        b.learn_gesture = lambda *what: self.filmed.append(what[1:4]) or True
        self.score_choice = self.active_clip = "air-guitar"
        return ws

    async def _line_over(self, ws, said="Caller: We were a terrible band.\nJust said: I bet you were loud."):
        """What the hands did once a line was over."""
        before = len(self.motion_calls)
        self.bridge._recent_reactions.clear()
        await self.bridge._idle_hands(ws, said)
        return self.motion_calls[before:]

    async def test_a_playful_moment_gets_a_gesture_nobody_asked_for_once_in_a_while(self):
        ws, b = self._enable_surprises(), self.bridge
        b._surprise_at = time.monotonic() + 30
        self.assertEqual(await self._line_over(ws, "Caller: Hi!"), [])  # not as soon as somebody says hello
        b._surprise_at, self.playful = 0, .4
        self.assertEqual(await self._line_over(ws, "Caller: What time is it?"), [])
        self.playful = .6
        self.assertEqual(await self._line_over(ws, "Caller: The dog ate it!"), ["air-guitar"])
        self.assertNotIn("Caller: Hi!", self.score_request["state"])  # what fits now is a matter of the last words
        # One it learned before, and not one of its work. Nothing is filmed for it while they talk.
        self.assertEqual(set(self.score_request["questions"]["gesture"]["criteria"]), {"none", "air-guitar"})
        self.assertEqual(b._learned, {})  # not seen yet
        await asyncio.sleep(.25)
        self.assertFalse(b._staging.done())  # the hands are still up when they ask what that was
        self.assertEqual(b._learned, {"name": "air guitar", "learned": True, "unasked": True})
        with patch("bridge.call_session.policy", return_value={}):  # any mind hears of it, in words
            self.assertIn("unless they bring it up", str(b._split_prompt_context(identity="", social_note="", bg_ctx="")))
        self.active_clip = "idle-warm"
        await b._staging  # her next line does not cut it off
        self.assertEqual(self.filmed, [("air-guitar", "", None)])  # played, so not the first to be forgotten
        self.assertAlmostEqual(b._surprise_at, time.monotonic() + 100, delta=3)  # the pack says how often
        self.assertEqual(await self._line_over(ws), [])
        b._surprise_at = 0
        self.assertEqual(await self._line_over(ws), [])  # not the same twice on a call

    async def test_an_avatar_that_never_plays_or_cannot_has_no_surprises(self):
        ws, b = self._enable_surprises(), self.bridge
        avatar = b.config["presentation"]["avatar"]
        for bad in ({"_manner": {"surprises": 0}}, {"hub": SimpleNamespace(telemetry={"active_scene": "dream-1"}, speaking_hint=False)}):
            with patch.multiple(b, **bad):
                self.assertEqual(await self._line_over(ws), [], bad)
        with patch.dict(avatar, gestures=["stylus"], learned=["stylus"]):
            self.assertEqual(await self._line_over(ws), [])  # nothing but its work
        self.score_choice = "none"
        self.assertEqual(await self._line_over(ws), [])  # none of them has to do with it
        self.score_choice, b._surprise_at = "air-guitar", 0
        b.learn_gesture = lambda *what: what[3]("air-guitar") or True
        await b.perform("nova", "air-guitar")
        self.assertEqual(self.motion_calls[-1:], ["air-guitar"])
        self.assertEqual(await self._line_over(ws), [])  # what somebody has just asked for is no surprise

    async def test_the_mind_hears_only_of_what_was_seen(self):
        ws, b = self._enable_surprises(), self.bridge
        b.gesture_arrives, self.active_clip = .2, "idle-warm"
        self.assertEqual(await self._line_over(ws), ["air-guitar"])
        await b._staging
        self.assertEqual((b._learned, self.filmed), ({}, []))

    async def test_working_gesture_is_reported_to_mind_once_seen(self):
        ws = self._enable_phone_clips()
        b = self.bridge
        b._call_job_id = "job-1"
        b.config["presentation"]["avatar"]["working"] = {"lookup-phone": "looks something up on a phone"}
        self.score_choice = "lookup-phone"
        self.active_clip = "lookup-phone"
        self.assertTrue(await b._choose_motion(ws, "Searching", job="job-1"))
        b._call_job_id = ""
        await b._staging
        self.assertEqual(b._learned, {"name": "looks something up on a phone", "learned": True, "working": True})

    async def test_autonomic_reactions_have_a_per_call_rotation(self):
        ws = self._enable_phone_clips()
        self.bridge.config["presentation"]["avatar"]["gestures"] = ["nod", "shrug"]
        self.score_choice = "nod"
        self.assertTrue(await self.bridge._choose_motion(ws, "First"))
        self.assertFalse(await self.bridge._choose_motion(ws, "Next"))
        options = self.score_request["questions"]["gesture"]["criteria"]
        self.assertEqual(set(options), {"none", "shrug"})
        self.assertFalse(await self.bridge._choose_motion(ws, "Another"))
        self.assertTrue(await self.bridge._choose_motion(ws, "Later"))
        self.assertEqual(self.motion_calls, ["nod", "nod"])
        # Shaking the head says no, whatever was just said.
        self.bridge.config["presentation"]["avatar"].update(gestures=["nod", "head-shake"])
        self.bridge._recent_reactions.clear()
        await self.bridge._choose_motion(ws, "And then")
        self.assertEqual(set(self.score_request["questions"]["gesture"]["criteria"]), {"none", "nod"})
        # Nor does it pick up a phone, or put more to the engine than one question holds.
        self.bridge.config["presentation"]["avatar"].update(
            gestures=["lookup-note", *(f"move-{i}" for i in range(40))], working={"lookup-note": "writes"})
        self.bridge._recent_reactions.clear()
        await self.bridge._choose_motion(ws, "And then")
        options = self.score_request["questions"]["gesture"]["criteria"]
        self.assertEqual(len(options), 7)
        self.assertNotIn("lookup-note", options)

    async def test_a_job_that_ends_without_words_leaves_the_call_as_it_was(self):
        ws = self._enable_phone_clips()
        job = dict(id="a", name="workspace_shell", label="Running a command")
        await self.bridge._call_job(ws, dict(job, stage="progress"))
        await self.bridge._call_job(ws, dict(stage="display", id="b", artifacts=[]))
        await self.bridge._call_job(ws, dict(job, stage="done"))
        self.assertEqual(self.bridge._call_job_id, "")
        # What it printed is shown after that, and is no work in hand.
        await self.bridge._call_job(ws, dict(stage="display", id="c", artifacts=[]))
        self.assertEqual(self.bridge._call_job_id, "")

    async def test_the_next_turn_is_read_ahead_once_a_job_is_over_and_told(self):
        ws, events = self._enable_phone_clips(), []
        self.bridge._fire_kv_warm = lambda: events.append("read")

        async def speak(text, **_):
            events.append("said")
            return True

        async def control(op, data):
            events.append(op)
        self.bridge._speak_proactive_text, self.bridge.adapter.control_job = speak, control
        job = dict(id="a", name="research", label="Reading")
        await self.bridge._call_job(ws, dict(job, stage="progress"))
        self.assertEqual(events, [])
        await self.bridge._call_job(ws, dict(job, stage="done", message="Sunny."))
        self.assertEqual(events, ["read", "said", "spoken", "read"])

    async def test_a_page_shown_on_the_way_does_not_end_the_work(self):
        ws = self._enable_phone_clips()
        job = dict(id="a", name="research", label="Reading")
        await self.bridge._call_job(ws, dict(job, stage="progress"))
        await self.bridge._call_job(ws, dict(job, stage="display", sources=[{"url": "https://a.example"}]))
        self.assertEqual(self.bridge._call_job_id, "a")
        await self.bridge._call_job(ws, dict(job, stage="error"))

    async def test_every_answer_is_given_once_the_caller_lets_her(self):
        ws = self._enable_phone_clips()
        said, noted, talking = [], [], True

        async def speak(text, **_):
            said.append(text)
            return len(said) != 1  # the caller cut in before the first word of the first try

        async def control(op, data):
            noted.append((op, data["id"]))
        self.bridge._speak_proactive_text, self.bridge.adapter.control_job = speak, control
        self.bridge._is_user_speaking = lambda: talking
        jobs = [asyncio.create_task(self.bridge._call_job(ws, dict(id="a", name="research", stage="done", message="Sunny.")))]
        await asyncio.sleep(.1)
        # Meanwhile she runs a command for them, and paints them a picture.
        shell = dict(id="b", name="workspace_shell", label="Running a command")
        await self.bridge._call_job(ws, dict(shell, stage="progress"))
        await self.bridge._call_job(ws, dict(shell, stage="done"))
        jobs.append(asyncio.create_task(self.bridge._call_job(ws, dict(id="c", name="generate_image", stage="done", message="Look."))))
        await asyncio.sleep(.1)
        self.assertEqual(said, [])
        talking = False
        await asyncio.wait_for(asyncio.gather(*jobs), 5)
        self.assertEqual((said, noted), (["Sunny.", "Sunny.", "Look."], [("spoken", "a"), ("spoken", "c")]))
        self.assertFalse(self.bridge._call_job_id or self.bridge._answers)

    async def test_uncommitted_workspace_draft_never_moves_avatar(self):
        self._enable_phone_clips()

        async def shell(_text, *, commit_event, **kw):
            yield BotEvent(kind="text_delta", text="Let me see.", meta={"opening": "workspace_shell"})
            yield BotEvent(kind="speech_complete")
            await commit_event.wait()
            yield BotEvent(kind="turn_end")

        self.bridge.adapter.stream_turn = shell
        await self.bridge.ingest_mic_pcm16k(make_sine(220, .2) + make_silence(.14))
        draft = self.bridge._spec_draft
        await asyncio.wait_for(draft.stage.ack.wait(), 1)
        await asyncio.sleep(.08)
        self.assertEqual(self.motion_calls, [])
        self.bridge._cancel_speculative_draft(reason="test")

    async def test_local_partial_is_ephemeral_and_scoped_to_the_call_owner(self):
        self._enable_autonomic_lite()
        seen = []

        async def receive(event):
            seen.append(event)

        ws = SimpleNamespace(closed=False, send_json=receive)
        self.bridge._call_owner = ws
        self.bridge._partial_enabled = True
        try:
            await self.bridge.ingest_mic_pcm16k(make_sine(220, .20), owner=ws)
            self.bridge._partial_started = 0
            await self.bridge.ingest_mic_pcm16k(make_sine(220, .10), owner=ws)
            await self.bridge._partial_task
            self.assertEqual(seen, [{"type": "user.partial", "text": "I might have to get him a little raincoat."}])
            self.assertTrue(self.stt_heard.endswith(bytes(6400)))  # it tells the last word by the quiet after it
            self.assertFalse(self.bridge.history)
            self.assertFalse(self.caller_hints or self.stage_calls)
            # Losing ownership while transcription is in flight discards the result.
            self.bridge._partial_started = 0
            await self.bridge.ingest_mic_pcm16k(make_sine(220, .12), owner=ws)
            self.bridge._call_owner = None
            await self.bridge._partial_task
            self.assertEqual(len(seen), 1)
        finally:
            self.bridge._call_owner = None

    def _listen_closely(self, *heard):
        """A call in which the caller is heard to say more and more."""
        self._enable_autonomic_lite()
        self.early_headers = True
        self.text_ready.set()
        self.stt_text_queue = list(heard)
        self.bridge.config["_registration"] = object()
        self.bridge._partial_enabled = True
        self.bridge._call_owner = SimpleNamespace(closed=False, send_json=self._ignore_job)
        self.addCleanup(setattr, self.bridge, "_call_owner", None)
        self.asked, answer = [], self.bridge.adapter.stream_turn

        def stream_turn(text, **kwargs):
            self.asked.append(text)
            return answer(text, **kwargs)

        self.bridge.adapter.stream_turn = stream_turn

    async def _say(self, seconds):
        for part in (seconds - .04, .04):
            self.bridge._partial_started = math.inf if part != .04 else 0
            await self.bridge.ingest_mic_pcm16k(make_sine(220, part), owner=self.bridge._call_owner)
        await self.bridge._partial_task

    async def test_a_reply_and_its_voice_are_under_way_before_the_caller_stops(self):
        self._listen_closely("I might have to get him", "I might have to get him a little raincoat",
                             "I might have to get him a little raincoat.", "I might have to get him a little raincoat.")
        for _ in range(3):
            await self._say(.12)
        await asyncio.sleep(.05)
        self.assertEqual(self.asked, ["I might have to get him", "I might have to get him a little raincoat"])
        # The longer one begins the same, so the voice of the first will do.
        self.assertEqual(len(self.stage_calls), 1)
        self.assertEqual([call["stage_id"] for call in self.keep_staged_calls], [self.stage_calls[0]["stage_id"]])
        self.assertFalse(self.commit_staged_calls or self.cancel_staged_calls)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertTrue(res["staged_tts_hit"])
        self.assertEqual((len(self.asked), len(self.stage_calls)), (2, 1))

    async def test_a_mind_that_only_looks_ahead_is_asked_while_the_caller_speaks(self):
        """It hears the words it was asked about, so that it can go on with what it had begun."""
        self._listen_closely("I might have to get him a raincoat", *["I might have to get him a raincoat."] * 3)
        adapter = self.bridge.adapter
        adapter.casual = adapter.autonomic = False
        looked = []

        async def preview(text, *, turn_id="", **kwargs):
            looked.append((text, turn_id))
            return {"text": "Good call, that'll help", "tone": ""}

        async def cancel(turn_id):
            looked.append(("dropped", turn_id))

        adapter.preview, adapter.cancel_preview, adapter.registration = preview, cancel, object()
        with patch("bridge.call_session.policy", return_value={"disconnect": "detach", "preview": "readonly"}):
            await self._say(.2)
            await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
            await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
            self.assertFalse(self.asked)
            await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
            res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertEqual([text for text, _ in looked], ["I might have to get him a raincoat"])
        self.assertEqual(self.asked, ["I might have to get him a raincoat"])
        self.assertTrue(res["staged_tts_hit"])

    async def test_a_reply_that_begins_another_way_gets_another_voice(self):
        self._listen_closely("I might have to get him", *["I might have to get him a raincoat."] * 2)

        async def reply(text, *, commit_event=None, **kwargs):
            yield BotEvent(kind="text_delta", text="A raincoat? Do it." if "raincoat" in text else "Get him what?")
            yield BotEvent(kind="speech_complete")
            if commit_event:
                await commit_event.wait()
            yield BotEvent(kind="turn_end")

        self.bridge.adapter.stream_turn = reply
        self._stage()
        await self._say(.2)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        await self._say(.2)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        self.assertEqual([call["text"] for call in self.stage_calls], ["Get him what?", "A raincoat?"])
        await self.bridge.ingest_mic_pcm16k(make_silence(.72), owner=self.bridge._call_owner)
        self.assertTrue((await asyncio.wait_for(self.bridge._turn_task, 2))["staged_tts_hit"])
        self.assertEqual([call["text"] for call in self.commit_staged_calls], ["A raincoat?"])
        self.assertEqual([call["text"] for call in self.spoken_calls], ["Do it."])

    async def test_a_look_waits_for_a_word_to_end(self):
        """Each look takes the chip, and each new word one begins a reply. Between looks nothing is lost: the next hears all."""
        self._listen_closely(*(f"word {n}" for n in range(9)))
        looks = []
        self.bridge._keep_up = lambda ws, sample, answer: asyncio.sleep(0, looks.append(len(sample)))
        hear = lambda pcm: self.bridge.ingest_mic_pcm16k(pcm, owner=self.bridge._call_owner)
        await hear(make_sine(220, .2))
        self.assertEqual(len(looks), 0)
        self.bridge._partial_started = time.monotonic() - .2
        await hear(make_sine(220, .1))
        self.assertEqual(len(looks), 0)  # in the middle of a word
        await hear(make_silence(.04))
        await asyncio.sleep(.01)
        self.assertEqual(len(looks), 1)
        self.bridge._partial_started = 0
        await hear(make_silence(.02))
        await asyncio.sleep(.01)
        self.assertEqual(len(looks), 1)  # nothing was said since
        await hear(make_sine(220, .1))
        await asyncio.sleep(.01)
        self.assertEqual(len(looks), 2)  # somebody who does not pause is looked at too
        self.assertGreater(looks[1], looks[0])

    async def test_for_a_caller_with_more_to_say_no_reply_is_written_unless_the_avatar_cannot_wait(self):
        self._listen_closely("I might have to", "I might have to get him", "I might have to get him a raincoat.", "He is a duck.", "He is a duck. Stop!", "He is a duck. Stop!")
        self.bridge.hub = SimpleNamespace(voice_frames=0, speaking_hint=False, voice_frames_due=lambda: 0)
        self.bridge._feature = lambda name: name == "callMoments"
        votes, shares, answers = [], [.2, .9], []

        async def vote(state, criteria, instructions, priority="interactive"):
            votes.append(state)
            return {"now": shares.pop(0)}

        self.bridge._vote, self.bridge._answer = vote, answers.append
        vad = self.bridge.fast_vad
        vad.holding = True

        async def hear(pcm, ago=.2):
            self.bridge._partial_started = time.monotonic() - ago
            await self.bridge.ingest_mic_pcm16k(pcm, owner=self.bridge._call_owner)
            if self.bridge._partial_task:
                await self.bridge._partial_task
            await asyncio.sleep(.01)

        await hear(make_sine(220, .2), 1)
        await hear(make_sine(220, .1), 1)
        await hear(make_silence(.1), .2)
        self.assertEqual((self.asked, votes), ([], []))  # words, and the gap after one
        await hear(make_silence(.08), 1)
        self.assertEqual((self.asked, len(votes), answers), ([], 1, []))  # the end of a sentence. It can wait
        vad.closing = True  # its last lines: now a reply is due soon
        await hear(make_sine(220, .1), 1)
        self.assertEqual((len(self.asked), len(votes)), (1, 1))
        self.assertTrue(vad.holding)
        vad.closing = False
        await hear(make_sine(220, .1), 0)
        await hear(make_silence(.18), 1)
        self.assertEqual((len(votes), len(self.asked), len(answers)), (2, 2, 1))
        self.assertFalse(vad.in_turn or vad.holding)

    async def test_a_caller_that_says_when_it_is_done_may_be_quiet_until_then(self):
        vad = self.bridge.fast_vad
        vad.push_pcm(make_sine(220, .3))
        vad.holding = True
        self.assertFalse(vad.push_pcm(make_silence(2)))
        self.assertTrue(vad.in_turn)
        vad.holding = False
        self.assertEqual([e.kind for e in vad.push_pcm(make_silence(1))], ["eager_end", "turn_end"])

    async def test_a_caller_that_says_it_is_done_is_answered_at_once(self):
        vad = self.bridge.fast_vad
        self.bridge._caller_turn({"open": True})
        vad.push_pcm(make_sine(220, .3))
        self.bridge._caller_turn({"open": False})
        self.assertFalse(vad.push_pcm(make_sine(220, .1)))  # the last of it is still on its way
        self.assertEqual([e.kind for e in vad.push_pcm(make_silence(.06))], ["eager_end", "turn_end"])
        vad.push_pcm(make_sine(220, .3))
        self.assertFalse(vad.push_pcm(make_silence(.06)))  # that was for one turn

    async def test_the_words_a_caller_hands_over_are_not_transcribed_and_not_answered_too_soon(self):
        words = "I might have to get him a raincoat, and boots."
        self._listen_closely()
        self.bridge._transcribe = AsyncMock(side_effect=AssertionError("nobody has to listen"))
        self.bridge._caller_turn({"open": True})
        self.bridge._caller_turn({"open": True, "last": True, "text": words})
        await self._say(.2)
        self.assertEqual((self.asked, self.bridge._turn_task), ([words], None))
        self.bridge._caller_turn({"open": False})
        await self.bridge.ingest_mic_pcm16k(make_silence(.1), owner=self.bridge._call_owner)
        self.assertTrue((await asyncio.wait_for(self.bridge._turn_task, 2))["ok"])
        self.assertEqual((self.asked[-1], self.bridge._told), (words, None))
        self.bridge._caller_turn({"open": True, "last": True, "text": words})
        self.bridge._caller_turn({"open": False, "text": None})  # it was cut short, so what was heard counts
        self.assertIsNone(self.bridge._told)

    async def test_the_words_said_so_far_are_enough_to_break_in_on(self):
        b, said = self._free_to_speak("No way!"), "So I told them the whole thing was mine."
        b._transcribe = AsyncMock(side_effect=AssertionError("nobody has to listen"))
        self.bursts = .9
        self._stage()
        b._caller_turn({"open": True, "text": ""})
        await self._say(.3)
        self.assertEqual((self.turns, b._turn_task), ([], None))
        b._caller_turn({"open": True, "text": said})
        await self._say(.2)
        for _ in range(100):
            if self.turns:
                break
            await asyncio.sleep(.01)
        self.assertEqual(self.turns, [(said, 0)])

    async def test_an_answer_that_is_ready_begins_with_the_last_word_and_not_after_it(self):
        words = "I might have to get him a raincoat."
        self._listen_closely(*[words] * 2)
        self._stage()
        self.bridge._caller_turn({"open": True})
        self.bridge._caller_turn({"open": True, "last": True, "text": words})
        await self._say(.2)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        self.bridge._caller_turn({"open": False})  # its last sound is still on its way
        turn = self.bridge._turn_task
        self.assertTrue(turn and self.bridge._talks_over() and not self.bridge.fast_vad.in_turn)
        self.assertTrue((await asyncio.wait_for(turn, 2))["staged_tts_hit"])
        # All of it is written, and none of it is heard yet: they still have the rest of their sentence to say.
        self.bridge.hub.speaking_hint = True
        self.bridge._over = time.monotonic() - 4, 0
        await self._hear(.3)
        self.assertEqual((self.barge_count, self.bridge.fast_vad.in_turn), (0, False))

    async def test_words_heard_once_are_not_unheard(self):
        self._listen_closely("It was about money.", "It was about", "It was about mon", "It was about mo ney")
        for _ in range(3):
            await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.72), owner=self.bridge._call_owner)
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertEqual((self.asked, len(self.stage_calls)), (["It was about money."], 1))
        self.assertTrue(res["staged_tts_hit"])

    async def test_a_reply_to_fewer_words_is_never_heard(self):
        self._listen_closely("I might have to get him", "I might have to get him a raincoat.")
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.sleep(.05)
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertEqual(self.asked, ["I might have to get him", "I might have to get him a raincoat."])
        self.assertEqual(res["user_text"], self.asked[1])
        self.assertEqual(len(self.stage_calls), 1)

    async def test_more_words_found_after_the_turn_was_over_are_answered_too(self):
        self._listen_closely("I might have to get him", "I might have to get him a raincoat.")
        await self._say(.2)
        hear, gate = self.bridge._transcribe, asyncio.Event()

        async def slow(*args):
            await gate.wait()
            return await hear(*args)

        self.bridge._transcribe = slow
        await self.bridge.ingest_mic_pcm16k(make_silence(.72), owner=self.bridge._call_owner)
        gate.set()
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertEqual((res["user_text"], self.asked[-1]), ("I might have to get him a raincoat.",) * 2)

    async def test_the_last_look_before_the_pause_counts(self):
        self._listen_closely("I might have to get him")
        await self._say(.2)
        hear, looks = self.bridge._transcribe, [asyncio.get_running_loop().create_future() for _ in range(2)]
        left = iter(looks)

        async def slow(*args):
            return {"text": await next(left)}

        self.bridge._transcribe = slow
        self.bridge._partial_started = 0
        await self.bridge.ingest_mic_pcm16k(make_sine(220, .04), owner=self.bridge._call_owner)
        await asyncio.sleep(0)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.sleep(0)
        looks[0].set_result("I might have to get him a raincoat")
        await asyncio.sleep(.05)
        self.assertEqual(self.asked, ["I might have to get him", "I might have to get him a raincoat"])
        self.assertFalse(self.bridge._spec_draft.paused.is_set())  # the look at the whole of it decides
        looks[1].set_result("I might have to get him a raincoat.")
        await asyncio.sleep(.05)
        self.assertTrue(self.bridge._spec_draft.paused.is_set())
        self.bridge._transcribe = hear
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertEqual((res["user_text"], len(self.asked)), ("I might have to get him a raincoat.", 2))

    async def test_a_breath_does_not_start_the_reply_over(self):
        self._listen_closely("I might have to get", "I might have to get him a raincoat",
                             "I might have to get him a raincoat", "I might have to get him a raincoat.")
        self.text_ready.clear()
        kept_free = self.bridge._reserve = Mock()
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        kept_free.assert_called_with(True)
        await asyncio.sleep(.05)
        self.bridge._partial_started = math.inf
        await self.bridge.ingest_mic_pcm16k(make_sine(220, .06), owner=self.bridge._call_owner)
        kept_free.assert_called_with(False)  # while they talk is the time for other work
        await self._say(.14)
        self.assertFalse(self.bridge._spec_draft.paused.is_set())
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.sleep(.05)
        self.assertTrue(self.bridge._spec_draft.paused.is_set())
        self.assertEqual(self.asked, ["I might have to get", "I might have to get him a raincoat"])

    async def _made_ahead(self):
        """The line is ready and the pause is heard, in either order. Only then is it made."""
        async with asyncio.timeout(1):
            while self.bridge._ahead is None:
                await asyncio.sleep(.001)
            await self.bridge._ahead

    def _stage(self):
        seen = self.stage = []
        self.bridge.hub = SimpleNamespace(
            speaking_hint=False, voice_frames=0, voice_frames_due=lambda: 0, telemetry={},
            **{name: lambda *args, name=name: seen.append(name) for name in (
                "hold_voice", "release_voice", "trim_idle_for_speech_onset", "silence_audio_queues")})

    async def test_a_line_is_made_in_the_pause_and_shown_when_the_turn_is_over(self):
        self._listen_closely(*["I might have to get him a raincoat."] * 2)
        self._stage()
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        await self._made_ahead()
        self.assertEqual((len(self.commit_staged_calls), self.stage), (1, ["hold_voice", "trim_idle_for_speech_onset"]))
        # The engine hears when it may be shown with the line itself. It could be at work on her next pictures already.
        self.assertTrue(300 < self.commit_staged_calls[0]["hold_ms"] <= 600)
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        self.assertTrue((await asyncio.wait_for(self.bridge._turn_task, 2))["staged_tts_hit"])
        self.assertEqual((len(self.commit_staged_calls), self.stage[2:]), (1, ["release_voice"]))
        self.assertFalse(self.spoken_calls)

    async def test_a_line_is_not_begun_while_the_hands_it_waits_for_are_up(self):
        self._listen_closely(*["I might have to get him a raincoat."] * 2)
        self._stage()
        up = asyncio.Event()
        self.bridge._asked_to_see = asyncio.create_task(up.wait())
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        await asyncio.sleep(.05)
        self.assertEqual((self.commit_staged_calls, self.stage), ([], []))  # her last picture would stand meanwhile
        up.set()
        self.assertTrue((await asyncio.wait_for(self.bridge._turn_task, 2))["staged_tts_hit"])
        self.assertEqual((len(self.commit_staged_calls), self.commit_staged_calls[0]["hold_ms"]), (1, 0))

    async def _begin_ahead(self):
        self._listen_closely(*["I might have to get him a raincoat."] * 2)
        self._stage()
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        await self._made_ahead()

    async def test_a_line_that_was_begun_does_not_wait_for_hands_that_go_up_after_it(self):
        await self._begin_ahead()
        never = self.bridge._asked_to_see = asyncio.create_task(asyncio.Event().wait())  # they wait for the line
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        self.assertTrue((await asyncio.wait_for(self.bridge._turn_task, 2))["staged_tts_hit"])
        never.cancel()

    async def test_a_line_that_was_begun_is_not_left_behind_when_the_mind_fails(self):
        await self._begin_ahead()
        self.bridge._spec_draft.queue = asyncio.Queue()
        self.bridge._spec_draft.queue.put_nowait(BotEvent(kind="tool_status", text=""))
        self.bridge._spec_draft.queue.put_nowait(BotEvent(kind="error", error="gone"))
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        self.assertFalse((await asyncio.wait_for(self.bridge._turn_task, 2))["ok"])
        await self.bridge._taking_back
        self.assertEqual((self.stage[2:], self.barge_count), (["silence_audio_queues"], 1))

    async def test_a_line_made_too_early_is_taken_back_unheard(self):
        self._listen_closely("I might have to get him a raincoat.", "I might have to get him a raincoat.",
                             *["I might have to get him a raincoat and boots."] * 2)
        self._stage()
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        await self._made_ahead()
        await self._say(.2)
        await self.bridge._taking_back
        self.assertEqual((self.stage[2:], self.barge_count), (["silence_audio_queues"], 1))
        self.assertEqual(self.asked, ["I might have to get him a raincoat.", "I might have to get him a raincoat and boots."])
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), 1)
        await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertEqual((res["user_text"], res["staged_tts_hit"]), ("I might have to get him a raincoat and boots.", True))
        self.assertEqual(len(self.commit_staged_calls), 2)

    async def test_a_caller_in_the_middle_of_a_sentence_is_given_time(self):
        self.unfinished, self.bridge._said = .9, "What are you up to?"
        self._listen_closely(*["I was thinking we could."] * 2)
        self._stage()
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        await asyncio.sleep(.2)
        # The recognizer ends everything with a full stop, so that is not shown.
        self.assertEqual(self.pauses, ["Avatar: What are you up to?\nCaller: I was thinking we could"])
        if self.commit_staged_calls:  # what was on its way is taken back, or her last picture would stand all the while
            self.assertEqual(self.stage[-1], "silence_audio_queues")
        begun = len(self.commit_staged_calls)
        await self.bridge.ingest_mic_pcm16k(make_silence(.7), owner=self.bridge._call_owner)
        self.assertTrue(self.bridge.fast_vad.in_turn)
        # They say no more. The line is made in the last part of the pause, and is there when it ends.
        await asyncio.sleep(.8)
        await self._made_ahead()
        self.assertEqual(len(self.commit_staged_calls), begun + 1)
        self.assertTrue(300 < self.commit_staged_calls[-1]["hold_ms"] <= 700)
        await self.bridge.ingest_mic_pcm16k(make_silence(.7), owner=self.bridge._call_owner)
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertEqual((res["user_text"], res["staged_tts_hit"]), ("I was thinking we could.", True))
        self.assertEqual(len(self.pauses), 1)

    async def test_a_caller_who_is_done_or_whom_nobody_can_judge_is_answered_as_ever(self):
        for self.unfinished in (.4, None):
            self._listen_closely(*["I might have to get him a raincoat."] * 2)
            self._stage()
            await self._say(.2)
            await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
            await asyncio.sleep(.1)
            await self.bridge.ingest_mic_pcm16k(make_silence(.58), owner=self.bridge._call_owner)
            self.assertFalse(self.bridge.fast_vad.in_turn)
            self.assertTrue((await asyncio.wait_for(self.bridge._turn_task, 2))["staged_tts_hit"])
            self.assertNotIn("silence_audio_queues", self.stage)
        self.assertEqual(len(self.pauses), 2)

    async def test_a_line_is_not_given_up_for_an_earlier_one_that_was_taken_back(self):
        await self._begin_ahead()
        draft = self.bridge._spec_draft
        await self.bridge._not_yet(draft)
        with patch.object(self.bridge, "_cancel_speculative_draft") as given_up:
            await asyncio.sleep(1.7)
            given_up.assert_called_once()  # for the one that took its place

    async def test_a_line_taken_back_is_ready_again_when_there_were_no_more_words(self):
        self._listen_closely(*["I might have to get him a raincoat."] * 4)
        self._stage()
        await self._say(.2)
        await self.bridge.ingest_mic_pcm16k(make_silence(.14), owner=self.bridge._call_owner)
        first = self.bridge._spec_draft.stage
        await asyncio.wait_for(first.ack.wait(), 1)
        await self._made_ahead()
        await self._say(.1)  # the end of a word, or a breath
        await self.bridge._taking_back
        await asyncio.sleep(.05)
        self.assertIsNot(self.bridge._spec_draft.stage, first)
        self.assertEqual((self.stage[2:], self.barge_count), (["silence_audio_queues"], 1))
        self.assertEqual(len(self.commit_staged_calls), 1)  # they may go on
        await self.bridge.ingest_mic_pcm16k(make_silence(.72), owner=self.bridge._call_owner)
        res = await asyncio.wait_for(self.bridge._turn_task, 2)
        self.assertTrue(res["staged_tts_hit"])
        self.assertEqual(self.asked, ["I might have to get him a raincoat."])
        self.assertEqual(len({call["stage_id"] for call in self.stage_calls}), 2)
        self.assertEqual(len({call["text"] for call in self.stage_calls}), 1)
        self.assertEqual(self.commit_staged_calls[-1]["stage_id"], self.stage_calls[-1]["stage_id"])

    async def test_the_mood_comes_from_what_she_says_and_only_concern_carries_over(self):
        self._enable_autonomic_lite()
        state = lambda: self.score_request["state"]
        for prior, carried in (("playful", False), ("excited", False), ("soft", True), ("whisper", True)):
            vote = DraftTone(prior=prior)
            await self.bridge._classify_draft("She fell on Tuesday.", "", vote, reply="Oh no. Is she okay?")
            self.assertEqual("Previous mood" in state(), carried)
            self.assertTrue(state().endswith("Caller: She fell on Tuesday.\nYou: Oh no. Is she okay?"))
        # Without an answer to that, what the caller's words said stands.
        self.score_choice = "excited"
        await self.bridge._classify_draft("She said yes!", "", vote := DraftTone())
        self.bridge.engine_url = "http://127.0.0.1:1"
        await self.bridge._classify_draft("She said yes!", "", vote, reply="Oh my god!")
        self.assertEqual(vote.freeze(), "excited")

    async def test_a_worried_face_is_not_called_soft(self):
        """A mind takes that for tender, and would look worried as it says goodnight."""
        self._enable_autonomic_lite()
        self.score_choice = "concerned"
        await self.bridge._classify_draft("My dog died.", "", vote := DraftTone(prior="soft"))
        criteria = self.score_request["questions"]["voiceTone"]["criteria"]
        self.assertIn("concerned", criteria)
        self.assertNotIn("soft", criteria)
        self.assertIn("Previous mood: concerned\n", self.score_request["state"])
        self.assertEqual(vote.freeze(), "soft")
        said = DraftTone()
        self.assertTrue(said.write("concerned"))
        self.assertEqual(said.freeze(), "soft")
        self.assertEqual(self.bridge.embodiment.plan_segment("Oh no.", explicit_tone="concerned").voice_register, "soft")

    async def test_a_vote_the_mind_holds_up_is_asked_again_and_then_taken_from_the_face(self):
        self._enable_autonomic_lite()
        self.score_choice = "excited"
        self.score_busy = 3
        await self.bridge._read_reply("I got the job!", "", vote := DraftTone(), "That's huge!")
        self.assertEqual((vote.freeze(), self.systemone_calls), ("excited", 4))
        # It never answers in time: she speaks as she listened, or stays concerned.
        self.score_choice = "soft"
        await self.bridge._listen_along("She fell on Tuesday and they", "nova")
        for heard, prior, expected in (("soft", "", "soft"), ("", "soft", "soft"), ("", "playful", "")):
            self.score_busy = 1000
            self.assertEqual(self.bridge._heard, "soft")
            self.bridge._heard = heard
            began = time.monotonic()
            await self.bridge._read_reply("She fell.", "", vote := DraftTone(prior=prior), "Oh no.")
            self.assertEqual(vote.freeze(), expected)
            self.assertLess(time.monotonic() - began, .4)
            self.bridge._heard = "soft"
        # A joke is asked about once, for what the line itself says. Nothing else a mind says of itself is.
        async def reads(state, _criteria, _question, *how):
            asked.append((state, *how))
            return {"sarcastic": share}
        asked = []
        with patch.object(self.bridge, "_vote", reads):
            for tone, share, expected in (("playful", .9, "sarcastic"), ("playful", .4, "playful"), ("angry", .9, "angry"), ("upset", .9, "upset")):
                (vote := DraftTone()).write(tone)
                await self.bridge._read_reply("I baked.", "", vote, "A brick with ambition.")
                self.assertEqual(vote.freeze(), expected)
        self.assertEqual(asked, [("You: A brick with ambition.", "over_speech", .2)] * 2)
        self.bridge._tone_from = None
        # A mind that says how it means its replies is not asked about one it says nothing of.
        await self.bridge._read_reply("Hi.", "", DraftTone(backend="mind"), "Hey!")
        calls, began = self.systemone_calls, time.monotonic()
        await self.bridge._read_reply("She fell.", "", vote := DraftTone(prior="soft"), "Oh no.")
        self.assertEqual((vote.freeze(), self.systemone_calls), ("soft", calls))
        self.assertLess(time.monotonic() - began, .1)
        self.score_busy = 0
        self.bridge._heard = "soft"
        await self.bridge._handle_turn_events([TurnEvent(kind="speech_start", source="hybrid_vad")])
        self.assertEqual(self.bridge._heard, "")

    async def test_her_face_follows_a_story_while_it_is_told(self):
        self._enable_autonomic_lite()
        for choice, mood in (("soft", "soft"), ("playful", "smile"), ("excited", "amped"), ("warm", None), ("thoughtful", None)):
            self.score_choice = choice
            self.mood_calls = []
            await self.bridge._listen_along("My grandma is in the hospital.", "nova")
            self.assertEqual(self.mood_calls, [mood] if mood else [])
        # Who has just said they are hurt is not cheered up by how the story sounds, only moved by a sad one.
        self.bridge.embodiment.remember_delivery("nova", "upset")
        for choice, moods in (("playful", []), ("soft", ["soft"])):
            self.score_choice, self.mood_calls = choice, []
            await self.bridge._listen_along("I was dancing around and the soup went over.", "nova")
            self.assertEqual(self.mood_calls, moods)
        self.bridge.embodiment.clear_delivery()
        # "Oh god, we were called" is no bad news to somebody who had just asked for a band's name.
        self.bridge._said = "What was it called?"
        await self.bridge._listen_along("Oh god we were called", "nova")
        self.assertTrue(self.score_request["state"].endswith("You: What was it called?\nCaller: Oh god we were called"))

    async def test_preview_punctuation_can_stage_but_cannot_commit_an_incomplete_number(self):
        self._enable_autonomic_lite()
        self.score_choice = "warm"
        more = asyncio.Event()
        first = "The total for both tickets comes to 58."

        async def reply(_text, *, commit_event, **kwargs):
            await self.text_ready.wait()
            yield BotEvent(kind="text_delta", text=first)
            await more.wait()
            yield BotEvent(kind="text_delta", text="50 dollars.")
            yield BotEvent(kind="speech_complete")
            await commit_event.wait()
            yield BotEvent(kind="turn_end")

        self.bridge.adapter.stream_turn = reply
        await self.bridge.ingest_mic_pcm16k(make_sine(220, .2) + make_silence(.14))
        draft = self.bridge._spec_draft
        await asyncio.wait_for(draft.ready_evt.wait(), timeout=1)
        self.text_ready.set()
        await asyncio.wait_for(draft.stage.ack.wait(), timeout=1)
        self.assertFalse(self.spoken_calls or self.commit_staged_calls)
        self.assertEqual(self.stage_calls[0]["text"], first)
        more.set()
        await self.bridge.ingest_mic_pcm16k(make_silence(.58))
        await asyncio.wait_for(self.bridge._turn_task, timeout=2)
        self.assertFalse(self.commit_staged_calls)
        self.assertEqual([row["text"] for row in self.spoken_calls], [first + "50 dollars."])

    async def test_autonomic_tone_races_lite_and_reaches_staged_speech_once(self):
        self._enable_autonomic_lite()
        self.score_choice = "amused"
        await self.bridge.ingest_mic_pcm16k(make_sine(220, 0.2) + make_silence(0.14))
        draft = self.bridge._spec_draft
        await asyncio.wait_for(draft.ready_evt.wait(), timeout=1)
        self.assertEqual((len(self.caller_hints), self.systemone_calls), (1, 0))
        self.text_ready.set()
        await asyncio.wait_for(draft.stage.ack.wait(), timeout=1)
        self.assertEqual(self.score_request["model"], "qwen4-bank2")
        self.assertEqual(self.score_request["priority"], "interactive")
        self.assertEqual(len(self.stage_calls), 1)
        staged = self.stage_calls[0]
        self.assertEqual(staged["text"], "[smiling] Good call, that'll help")
        self.assertEqual((staged["voice_register"], staged["mood"]), ("warm", "smile"))
        self.assertFalse(self.spoken_calls or self.commit_staged_calls)
        await self.bridge.ingest_mic_pcm16k(make_silence(0.58))
        res = await asyncio.wait_for(self.bridge._turn_task, timeout=2)
        self.assertTrue(res["staged_tts_hit"])
        self.assertEqual(self.commit_staged_calls[0]["text"], staged["text"])
        self.assertFalse(self.spoken_calls)
        self.assertEqual(self.systemone_calls, 1)
        self.assertEqual(self.bridge.embodiment.last_delivery[0], "playful")
        self.bridge.embodiment.reset()
        self.assertEqual(self.bridge.embodiment.last_delivery[0], "")

    async def _reply_in(self, tone):
        self._enable_autonomic_lite()
        self.score_choice = "amused"

        async def reply(_text, *, commit_event=None, **kwargs):
            yield BotEvent(kind="text_delta", text="Good call, ", tone=tone)
            yield BotEvent(kind="text_delta", text="that'll help", tone=tone)
            yield BotEvent(kind="speech_complete")
            if commit_event:
                await commit_event.wait()
            yield BotEvent(kind="turn_end")

        self.bridge.adapter.stream_turn = reply
        await self.bridge.ingest_mic_pcm16k(make_sine(220, 0.2) + make_silence(0.14))
        await asyncio.wait_for(self.bridge._spec_draft.stage.ack.wait(), timeout=1)
        votes = self.systemone_calls
        await self.bridge.ingest_mic_pcm16k(make_silence(0.58))
        res = await asyncio.wait_for(self.bridge._turn_task, timeout=2)
        self.assertTrue(res["staged_tts_hit"])
        self.assertEqual([call["text"] for call in self.stage_calls], [self.commit_staged_calls[0]["text"]])
        return votes, self.stage_calls[0]["text"]

    async def test_a_tone_the_mind_writes_needs_no_vote(self):
        self.assertEqual(await self._reply_in("soft"), (0, "[softly] Good call, that'll help"))

    async def test_a_tone_nobody_knows_is_left_to_the_vote(self):
        self.assertEqual(await self._reply_in("bored"), (1, "[smiling] Good call, that'll help"))

    async def test_one_followup_with_a_pending_classifier_reuses_staged_plan(self):
        self._enable_autonomic_lite()
        self.bridge.adapter.expressive_registers = {"playful"}
        text = "She brought her own trophy."
        calls = []

        async def stalled(*args, **kwargs):
            calls.append(args[-1].prior)
            await asyncio.Event().wait()

        async def reply(_text, **kwargs):
            if kwargs.get("commit_event"):
                self.assertEqual(calls, [])  # nothing holds up the reply
            yield BotEvent(kind="text_delta", text=text)
            yield BotEvent(kind="speech_complete")
            if kwargs.get("commit_event"):
                await kwargs["commit_event"].wait()
            yield BotEvent(kind="turn_end")

        self.bridge._classify_draft = stalled
        self.bridge.adapter.stream_turn = reply
        planner = Mock(wraps=self.bridge.embodiment.plan_segment)
        self.bridge.embodiment.plan_segment = planner
        self.bridge.embodiment.remember_delivery("nova", "playful")
        await self.bridge.ingest_mic_pcm16k(make_sine(220, 0.2) + make_silence(0.14))
        draft = self.bridge._spec_draft
        await asyncio.wait_for(draft.stage.ack.wait(), timeout=1)
        self.assertEqual(calls, ["playful"])
        self.assertEqual(draft.delivery.status, "late")
        self.assertEqual(self.stage_calls[0]["voice_register"], "warm")
        self.assertEqual(self.stage_calls[0]["text"], text)
        # Expiration between staging and confirmation must not trigger another synthesis.
        self.bridge.embodiment.last_delivery = ("playful", 0)
        await self.bridge.ingest_mic_pcm16k(make_silence(0.58))
        result = await asyncio.wait_for(self.bridge._turn_task, timeout=1)
        self.assertTrue(result["staged_tts_hit"])
        self.assertEqual(self.commit_staged_calls[0]["text"], self.stage_calls[0]["text"])
        planner.assert_called_once()
        self.assertFalse(self.spoken_calls)
        self.assertEqual(self.bridge.embodiment.last_delivery[0], "warm")
        await self.bridge.run_turn(text="Another round.")
        self.assertEqual(self.spoken_calls[0]["voice_register"], "warm")

    async def test_last_fresh_cue_wins_and_interruption_clears_it(self):
        self._enable_autonomic_lite()
        self.bridge.adapter.expressive_registers = {"playful", "soft"}

        async def reply(_text, **kwargs):
            for text in ("[laughs] Oh wow.", "[softly] She must miss him."):
                yield BotEvent(kind="text_delta", text=text)
                yield BotEvent(kind="speech_complete")
            yield BotEvent(kind="turn_end")

        self.bridge.adapter.stream_turn = reply
        await self.bridge.run_turn(text="How was it?")
        self.assertEqual(self.bridge.embodiment.last_delivery[0], "soft")
        await self.bridge.barge_in()
        self.assertEqual(self.bridge.embodiment.last_delivery[0], "")

    async def test_staged_lite_opening_does_not_color_tool_result(self):
        self._enable_autonomic_lite()
        self.bridge.adapter.expressive_registers = {"curious", "playful"}
        self.score_choice = "amused"

        async def image(_text, *, commit_event, **kwargs):
            await self.text_ready.wait()
            yield BotEvent(kind="text_delta", text="Let me try.", meta={"opening": "generate_image"})
            yield BotEvent(kind="speech_complete")
            await commit_event.wait()
            yield BotEvent(kind="call_tool", meta={"name": "generate_image", "ok": True})
            yield BotEvent(kind="text_delta", text="Is that closer?")
            yield BotEvent(kind="speech_complete")
            yield BotEvent(kind="turn_end")

        self.bridge.adapter.stream_turn = image
        await self.bridge.ingest_mic_pcm16k(make_sine(220, 0.2) + make_silence(0.14))
        draft = self.bridge._spec_draft
        await asyncio.wait_for(draft.ready_evt.wait(), timeout=1)
        self.text_ready.set()
        await asyncio.wait_for(draft.stage.ack.wait(), timeout=1)
        self.assertFalse(self.spoken_calls or self.commit_staged_calls)
        await self.bridge.ingest_mic_pcm16k(make_silence(0.58))
        res = await asyncio.wait_for(self.bridge._turn_task, timeout=2)
        self.assertTrue(res["staged_tts_hit"])
        self.assertEqual(self.systemone_calls, 1)
        self.assertEqual(self.stage_calls[0]["text"], "[smiling] Let me try.")
        self.assertEqual(self.stage_calls[0]["voice_register"], "playful")
        self.assertEqual(self.commit_staged_calls[0]["text"], self.stage_calls[0]["text"])
        self.assertEqual(len(self.spoken_calls), 1)
        result = self.spoken_calls[0]
        self.assertEqual((result["text"], result["voice_register"]), ("Is that closer?", "warm"))
        self.assertTrue(result["queue"])
        self.assertFalse(result["continue_conversation"])

    async def test_confirmed_lite_turn_never_waits_for_unfinished_score(self):
        self._enable_autonomic_lite()
        started, stopped = asyncio.Event(), asyncio.Event()

        async def slow(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        self.bridge._classify_draft = slow
        await self.bridge.ingest_mic_pcm16k(make_sine(220, 0.2) + make_silence(0.14))
        await self.bridge.ingest_mic_pcm16k(make_silence(0.58))
        self.text_ready.set()
        await asyncio.wait_for(self.bridge._turn_task, timeout=1)
        self.assertTrue(stopped.is_set())
        # A missing vote leaves the voice alone.
        self.assertEqual(self.spoken_calls[0]["text"], "Good call, that'll help")
        self.assertEqual(self.spoken_calls[0]["voice_register"], "warm")
        self.assertFalse(self.stage_calls)

    async def test_resumed_caller_cancels_uncommitted_delivery(self):
        self._enable_autonomic_lite()
        started, stopped = asyncio.Event(), asyncio.Event()

        async def slow(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        self.bridge._classify_draft = slow
        await self.bridge.ingest_mic_pcm16k(make_sine(220, 0.2) + make_silence(0.14))
        self.text_ready.set()
        await asyncio.wait_for(started.wait(), timeout=1)
        await self.bridge.ingest_mic_pcm16k(make_sine(220, 0.15))
        await asyncio.wait_for(stopped.wait(), timeout=1)
        self.assertFalse(self.stage_calls or self.spoken_calls)

    async def test_staged_tts_commits_atomically_on_turn_end_and_queues_followup_segments(self):
        self.staged_enabled = True
        self.stt_text_queue = ["Give me a quick two-sentence update."]
        self.chat_script = [
            {
                "text_chunks": [
                    "Everything is green across the cluster right now. ",
                    "All benchmarks finished with zero underruns.",
                ]
            }
        ]

        # Speak -> eager_end -> speculative draft stages Segment 0 in private buffer (0 live speak calls!)
        await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25))
        await self.bridge.ingest_mic_pcm16k(make_silence(0.14))
        await asyncio.sleep(0.12)
        self.assertEqual(len(self.stage_calls), 1)
        self.assertIn("Everything is green", self.stage_calls[0]["text"])
        self.assertEqual(len(self.spoken_calls), 0)
        self.assertEqual(len(self.commit_staged_calls), 0)

        # Turn end -> promotes staged Segment 0 via commit_staged and queues Segment 1 via /v1/live/speak!
        await self.bridge.ingest_mic_pcm16k(make_silence(0.22))
        self.assertIsNotNone(self.bridge._turn_task)
        res = await asyncio.wait_for(self.bridge._turn_task, timeout=2.0)
        self.assertTrue(res["ok"])
        self.assertTrue(res["speculative_hit"])
        self.assertTrue(res["staged_tts_hit"])
        self.assertGreater(res["staged_pcm_ms"], 900.0)
        self.assertEqual(len(self.commit_staged_calls), 1)
        self.assertEqual(self.commit_staged_calls[0]["stage_id"], self.stage_calls[0]["stage_id"])
        # Segment 0 did NOT re-hit /v1/live/speak; only Segment 1 queued onto live speech!
        self.assertEqual(len(self.spoken_calls), 1)
        self.assertTrue(self.spoken_calls[0]["queue"])
        self.assertIn("zero underruns", self.spoken_calls[0]["text"])

    async def test_staged_tts_cancels_cleanly_on_turn_resumed_with_zero_audio_leak(self):
        self.staged_enabled = True
        self.stt_text_queue = ["Wait one second.", "Wait one second, actually check Tuesday instead."]
        self.chat_script = [
            {"text_chunks": ["Speculative answer that must be cancelled cleanly. "]},
            {"text_chunks": ["Checking Tuesday for you right now! "]},
        ]

        await self.bridge.ingest_mic_pcm16k(make_sine(220.0, 0.20, amp=0.25))
        await self.bridge.ingest_mic_pcm16k(make_silence(0.14))  # eager_end
        await asyncio.sleep(0.12)
        self.assertEqual(len(self.stage_calls), 1)
        staged_id = self.stage_calls[0]["stage_id"]
        self.assertEqual(len(self.spoken_calls), 0)

        # User resumes speaking -> the staged TTS waits with zero commits/leaks!
        await self.bridge.ingest_mic_pcm16k(make_sine(240.0, 0.16, amp=0.25))
        await asyncio.sleep(0.05)
        self.assertEqual(len(self.commit_staged_calls), 0)
        self.assertEqual(len(self.spoken_calls), 0)

        # Final silence commits the complete second utterance cleanly
        await self.bridge.ingest_mic_pcm16k(make_silence(0.32))
        self.assertIsNotNone(self.bridge._turn_task)
        res = await asyncio.wait_for(self.bridge._turn_task, timeout=2.0)
        self.assertTrue(res["ok"])
        self.assertIn("Tuesday", res["reply_text"])
        self.assertNotIn(staged_id, [call["stage_id"] for call in self.commit_staged_calls])

    async def test_anchored_voice_consistency_continuations_barge_in_and_whisper_isolation(self):
        self.bridge.config["voice_consistency_mode"] = "anchored"
        self.chat_script = [
            # Turn 1: pragmatic exclamation + question across 2 segments
            {
                "text_chunks": [
                    "Hey there, welcome back to the lab! ",
                    "What are we testing on the laptop today?",
                ]
            },
            # Turn 2: bot writes `[laughs]` inline -> preserved, anchored on warm, continues Turn 1
            {"text_chunks": ["[laughs] Okay, that latency actually feels instant! "]},
            # Turn 3 (after barge-in): resets acoustic history cleanly, stays anchored on warm
            {"text_chunks": ["Wait, what did you want to check first? "]},
            # Turn 4: whisper segment isolated, followed by normal speech re-anchored cleanly
            {"text_chunks": ["[whispering] Between us, the numbers look great. [normal] Ready when you are! "]},
        ]

        res1 = await self.bridge.run_turn(text="Hey Mira!")
        self.assertTrue(res1["ok"])
        self.assertEqual(len(self.spoken_calls), 2)
        s0, s1 = self.spoken_calls[0], self.spoken_calls[1]
        # No punctuation-based mood, Drama 3 stays anchored.
        self.assertEqual(s0["voice_register"], "warm")
        self.assertEqual(s0["mood"], "warm")
        self.assertFalse(s0["text"].startswith("[excited]"))
        self.assertAlmostEqual(s0["temperature"], 0.80)
        self.assertAlmostEqual(s0["top_p"], 0.85)
        self.assertAlmostEqual(s0["cfg_gamma"], 1.5)
        self.assertTrue(s0["reset_conversation"])
        self.assertFalse(s0["continue_conversation"])
        self.assertTrue(s0["record_history"])
        self.assertEqual(s0["max_history_frames"], 80)
        # Segment 1 continues Segment 0's acoustic history
        self.assertEqual(s1["voice_register"], "warm")
        self.assertTrue(s1["queue"])
        self.assertFalse(s1["reset_conversation"])
        self.assertTrue(s1["continue_conversation"])
        self.assertTrue(s1["record_history"])

        # Turn 2: `[laughs]` kept, still anchored on warm, continues Turn 1
        res2 = await self.bridge.run_turn(text="Pretty snappy right?")
        self.assertTrue(res2["ok"])
        s2 = self.spoken_calls[2]
        self.assertEqual(s2["voice_register"], "warm")
        self.assertIn("[laughs]", s2["text"])
        self.assertFalse(s2["reset_conversation"])
        self.assertTrue(s2["continue_conversation"])
        self.assertTrue(s2["record_history"])

        # Barge-in preserves completed acoustic history (`keep_history=True`) so Turn 3 resumes
        # in the exact same established warm voice without cold-start drift!
        await self.bridge.barge_in(reason="user_interrupt")
        res3 = await self.bridge.run_turn(text="Hold on.")
        self.assertTrue(res3["ok"])
        s3 = self.spoken_calls[3]
        self.assertEqual(s3["voice_register"], "warm")
        self.assertFalse(s3["text"].startswith("[curious]"))
        self.assertFalse(s3["reset_conversation"])
        self.assertTrue(s3["continue_conversation"])
        self.assertTrue(s3["record_history"])

        # Turn 4: whisper stays isolated (reset=True, record_history=False), normal segment re-anchors cleanly
        res4 = await self.bridge.run_turn(text="Tell me a secret then go normal.")
        self.assertTrue(res4["ok"])
        w_seg, n_seg = self.spoken_calls[4], self.spoken_calls[5]
        self.assertEqual(w_seg["voice_register"], "whisper")
        self.assertIn("[whispering]", w_seg["text"])
        self.assertAlmostEqual(w_seg["cfg_gamma"], 1.0)
        self.assertTrue(w_seg["reset_conversation"])
        self.assertFalse(w_seg["continue_conversation"])
        self.assertFalse(w_seg["record_history"])
        self.assertEqual(n_seg["voice_register"], "warm")
        self.assertTrue(n_seg["reset_conversation"])
        self.assertFalse(n_seg["continue_conversation"])
        self.assertTrue(n_seg["record_history"])

        # Explicit opt-in `multi_register` mode still honors explicit register steering
        self.bridge.config["voice_consistency_mode"] = "multi_register"
        self.bridge._reset_drama_voice_history()
        self.chat_script = [{"text_chunks": ["[excited] Oh nice, everything compiled cleanly! "]}]
        res5 = await self.bridge.run_turn(text="Did it compile?")
        self.assertTrue(res5["ok"])
        self.assertEqual(self.spoken_calls[6]["voice_register"], "excited")
        self.assertTrue(self.spoken_calls[6]["text"].startswith("[excited]"))


if __name__ == "__main__":
    unittest.main()
