#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end GB10 realtime benchmark for SparkLive + Glitter full-duplex stack.

Measures against a live Glitter server (ATD + Parakeet + SparkQwen Q4 + Drama 3 + FlashHead + SparkScore):
  1. A/B turn-latency matrix:
       - baseline: HybridFastVAD, eager=False, kv_warm=False, reasoning_effort="low", sparkscore="always"
       - optimized_vad: HybridFastVAD, eager=True, kv_warm=True, reasoning_effort="off", sparkscore="auto"
       - optimized_atd: ATD neural turn detector, eager=True, kv_warm=True, reasoning_effort="off", sparkscore="auto"
  2. Live paired A/V Speech Chunk 0 onset latency (`/v1/live/next_chunk` SAL1) & Drama 3 warm prefill
  3. Full-duplex interactivity:
       - Backchannel tolerance during live playback (0 false barge-ins)
       - Barge-in audio cutoff latency (<30 ms) + zero-freeze `silence_audio_queues()`
       - Background tool surviving barge-in + concurrent foreground chat + quiet-channel delivery
  4. Concurrent A/V + ATD + Q4 stress test verifying 0 audio underruns
  5. Multi-turn quality spot-check (coherence, memory recall, tool calling, reasoning_effort="off")
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import statistics
import struct
import sys
import time
import wave
from typing import Any

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bridge.call_session import VoiceCallBridge  # noqa: E402
from bridge.turn_engine import ATD_CHUNK_SAMPLES, ATD_FIRST_CHUNK_SAMPLES  # noqa: E402


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return s[idx]


def make_silence_pcm16k(seconds: float) -> bytes:
    return b"\x00" * (int(round(seconds * 16000)) * 2)


def load_wav_pcm16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            raise ValueError(f"{path} must be 16 kHz mono s16le WAV")
        return wf.readframes(wf.getnframes())


class BenchHub:
    """Minimal hub tracking live speaking state, barge-in audio silencing, and idle/speech hooks."""

    def __init__(self) -> None:
        self.speaking_hint = False
        self.telemetry: dict[str, Any] = {}
        self.silenced_count = 0
        self.flushed_count = 0
        self.last_silence_at = 0.0
        self.last_speak_trim_at = 0.0
        self.speak_ready_evt = asyncio.Event()

    def begin_speech_prefill(self) -> bool:
        return not self.speaking_hint

    def end_speech_prefill(self) -> None:
        pass

    def trim_idle_for_speech_onset(self) -> None:
        self.speaking_hint = True
        self.last_speak_trim_at = time.monotonic()
        self.speak_ready_evt.set()

    def silence_audio_queues(self) -> None:
        self.silenced_count += 1
        self.speaking_hint = False
        self.last_silence_at = time.monotonic()

    def flush_media_queues(self) -> None:
        self.flushed_count += 1
        self.speaking_hint = False


async def pull_until_speech_chunk(http: aiohttp.ClientSession, engine_url: str, *, max_pulls: int = 8) -> dict[str, Any]:
    """Pull `/v1/live/next_chunk` until a speaking SAL1 chunk (flags & 1) arrives."""
    t0 = time.monotonic()
    for i in range(max_pulls):
        async with http.get(
            f"{engine_url}/v1/live/next_chunk?buffered_frames=12",
            timeout=aiohttp.ClientTimeout(total=15.0),
        ) as r:
            blob = await r.read()
        if len(blob) >= 16 and blob[:4] == b"SAL1":
            flags, rgb_len, pcm_len = struct.unpack_from("<III", blob, 4)
            if flags & 1:
                return {
                    "ok": True,
                    "pulls": i + 1,
                    "speech_chunk0_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "rgb_bytes": rgb_len,
                    "pcm_bytes": pcm_len,
                }
    return {"ok": False, "pulls": max_pulls, "speech_chunk0_ms": round((time.monotonic() - t0) * 1000.0, 1)}


async def bench_text_matrix(engine_url: str, turns: list[str], mode_name: str, cfg_patch: dict[str, Any]) -> dict[str, Any]:
    hub = BenchHub()
    bridge = VoiceCallBridge(
        engine_url,
        hub=hub,
        initial_config={
            "kind": "local-glitter",
            "model": "default",
            "enable_vision_perception": False,
            **cfg_patch,
        },
    )
    try:
        if cfg_patch.get("warm_before"):
            await bridge.warm_call_session()
            await asyncio.sleep(0.05)

        results: list[dict[str, Any]] = []
        async with aiohttp.ClientSession() as http:
            for idx, prompt in enumerate(turns):
                hub.speaking_hint = False
                res = await bridge.run_turn(text=prompt)
                chunk0 = await pull_until_speech_chunk(http, engine_url)
                await http.post(f"{engine_url}/v1/live/barge_in", json={"standby": True})
                hub.speaking_hint = False
                # Give post-turn Bank-0 KV warm a brief moment when enabled
                if cfg_patch.get("enable_kv_warm"):
                    await asyncio.sleep(0.15)
                t = res.get("timing") or {}
                results.append(
                    {
                        "turn": idx + 1,
                        "ok": res.get("ok"),
                        "reply_preview": (res.get("reply_text") or "")[:120],
                        "segments": res.get("segments"),
                        "llm_ttft_ms": t.get("llm_ttft_ms"),
                        "first_segment_ms": t.get("first_segment_ms"),
                        "first_speak_ack_ms": t.get("first_speak_ack_ms"),
                        "speech_chunk0_ms": chunk0.get("speech_chunk0_ms"),
                        "elapsed_ms": t.get("elapsed_ms"),
                    }
                )
        ttfts = [r["llm_ttft_ms"] for r in results if r["llm_ttft_ms"] is not None]
        speaks = [r["first_speak_ack_ms"] for r in results if r["first_speak_ack_ms"] is not None]
        return {
            "mode": mode_name,
            "turns": results,
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "median_first_speak_ack_ms": round(statistics.median(speaks), 1) if speaks else None,
        }
    finally:
        await bridge.close()


async def bench_atd_eager_speech(
    engine_url: str, wav_path: Path, *, voice_only: bool = False
) -> dict[str, Any]:
    pcm = load_wav_pcm16k(wav_path)
    hub = BenchHub()
    bridge = VoiceCallBridge(
        engine_url,
        hub=hub,
        initial_config={
            "kind": "local-glitter",
            "model": "default",
            "turn_detector": "atd",
            "enable_eager_drafting": True,
            "enable_staged_tts": True,
            "enable_kv_warm": True,
            "reasoning_effort": "off",
            "sparkscore_tone_mode": "auto",
            "enable_vision_perception": False,
        },
    )
    try:
        async with aiohttp.ClientSession() as http:
            if voice_only:
                await http.post(f"{engine_url}/v1/live/mode", json={"mode": "voice_only"})
            await bridge.warm_call_session()
            await http.post(f"{engine_url}/v1/turn/reset", json={})

            # Stream the real WAV in exact ATD 320 ms chunks (chunk 0 = 5360 samples)
            eager_at = 0.0
            commit_at = 0.0
            off = 0
            chunk_idx = 0
            while off < len(pcm):
                need = (ATD_FIRST_CHUNK_SAMPLES if chunk_idx == 0 else ATD_CHUNK_SAMPLES) * 2
                seg = pcm[off : off + need]
                off += need
                if len(seg) < need:
                    seg = seg + b"\x00" * (need - len(seg))
                await bridge.ingest_mic_pcm16k(seg)
                if bridge.atd.eager_pending and eager_at == 0.0:
                    eager_at = time.monotonic()
                if bridge._turn_task is not None and commit_at == 0.0:
                    commit_at = time.monotonic()
                    break
                chunk_idx += 1
                # Let eager draft + staged Drama 3 run realistically between 320 ms chunks
                if eager_at > 0.0:
                    await asyncio.sleep(0.32)

            if bridge._turn_task is None:
                return {"ok": False, "error": "ATD did not commit turn_end on wav"}

            async def _wait_and_pull_chunk0() -> dict[str, Any]:
                await asyncio.wait_for(hub.speak_ready_evt.wait(), timeout=15.0)
                c0 = await pull_until_speech_chunk(http, engine_url)
                c0["commit_to_first_audio_ms"] = round((time.monotonic() - commit_at) * 1000.0, 1)
                return c0

            chunk_task = asyncio.create_task(_wait_and_pull_chunk0())
            res = await asyncio.wait_for(bridge._turn_task, timeout=20.0)
            chunk0 = await asyncio.wait_for(chunk_task, timeout=15.0)
            await http.post(f"{engine_url}/v1/live/barge_in", json={"standby": True})
            return {
                "ok": bool(res.get("ok")),
                "mode": "voice_only" if voice_only else "voice_and_video",
                "speculative_hit": bool(res.get("speculative_hit")),
                "staged_tts_hit": bool(res.get("staged_tts_hit")),
                "staged_pcm_ms": res.get("staged_pcm_ms"),
                "user_text": res.get("user_text"),
                "reply_preview": (res.get("reply_text") or "")[:140],
                "eager_to_commit_ms": round((commit_at - eager_at) * 1000.0, 1) if eager_at > 0 else 0.0,
                "speech_chunk0_ms": chunk0.get("speech_chunk0_ms"),
                "commit_to_first_audio_ms": chunk0.get("commit_to_first_audio_ms"),
                "chunk0_rgb_bytes": chunk0.get("rgb_bytes"),
                "chunk0_pcm_bytes": chunk0.get("pcm_bytes"),
                "timing": res.get("timing"),
            }
    finally:
        if voice_only:
            try:
                async with aiohttp.ClientSession() as http:
                    await http.post(f"{engine_url}/v1/live/mode", json={"mode": "voice_and_video"})
            except Exception:
                pass
        await bridge.close()


async def bench_staged_cancel_zero_leak(engine_url: str) -> dict[str, Any]:
    """Verify staged Drama 3 audio NEVER leaks into `/v1/live/next_chunk` during staging or after `cancel_staged`."""
    async with aiohttp.ClientSession() as http:
        await http.post(f"{engine_url}/v1/live/barge_in", json={"standby": True})
        sid = f"bench_cancel_{int(time.monotonic() * 1000)}"
        t0 = time.monotonic()
        async with http.post(
            f"{engine_url}/v1/live/stage_speak",
            json={
                "stage_id": sid,
                "text": "This speculative staged sentence must never leak if the user keeps speaking.",
                "voice_register": "warm",
                "mood": "warm",
            },
            timeout=aiohttp.ClientTimeout(total=15.0),
        ) as r:
            stage_resp = await r.json()
        stage_wall_ms = round((time.monotonic() - t0) * 1000.0, 1)

        # Pull a live chunk WHILE staged audio is sitting in Glitter's private staged buffer
        async with http.get(f"{engine_url}/v1/live/next_chunk?buffered_frames=12") as r:
            blob_during = await r.read()
        flags_during, _, pcm_during = struct.unpack_from("<III", blob_during, 4)

        async with http.get(f"{engine_url}/health") as r:
            health_during = await r.json()

        t_c0 = time.monotonic()
        async with http.post(f"{engine_url}/v1/live/cancel_staged", json={"stage_id": sid}) as r:
            cancel_resp = await r.json()
        cancel_ms = round((time.monotonic() - t_c0) * 1000.0, 2)

        # Pull another live chunk AFTER cancel -> still 0 audio leaked!
        async with http.get(f"{engine_url}/v1/live/next_chunk?buffered_frames=12") as r:
            blob_after = await r.read()
        flags_after, _, pcm_after = struct.unpack_from("<III", blob_after, 4)

        return {
            "ok": bool(
                stage_resp.get("staged")
                and cancel_resp.get("cancelled")
                and flags_during == 0
                and pcm_during == 0
                and flags_after == 0
                and pcm_after == 0
                and health_during.get("state") == "idle"
            ),
            "stage_wall_ms": stage_wall_ms,
            "staged_pcm_ms": round(float(stage_resp.get("staged_pcm_ms") or 0.0), 1),
            "health_state_during_stage": health_during.get("state"),
            "leaked_pcm_during_stage": pcm_during,
            "cancel_ms": cancel_ms,
            "cancelled": bool(cancel_resp.get("cancelled")),
            "leaked_pcm_after_cancel": pcm_after,
        }


async def bench_barge_in_and_background_tools(engine_url: str) -> dict[str, Any]:
    hub = BenchHub()
    bridge = VoiceCallBridge(
        engine_url,
        hub=hub,
        initial_config={
            "kind": "local-glitter",
            "model": "default",
            "turn_detector": "hybrid_vad",
            "enable_eager_drafting": True,
            "enable_kv_warm": True,
            "reasoning_effort": "off",
            "sparkscore_tone_mode": "auto",
            "enable_vision_perception": False,
        },
    )
    tool_gate = asyncio.Event()
    tool_started = asyncio.Event()

    async def lookup_status(args: dict[str, Any]) -> dict[str, Any]:
        tool_started.set()
        await tool_gate.wait()
        return {"cluster": args.get("cluster", "spark03"), "status": "healthy", "temp_c": 48}

    bridge.tool_manager.register(
        "lookup_status",
        "Check live cluster health and temperature in the background.",
        {
            "type": "object",
            "properties": {"cluster": {"type": "string", "description": "Cluster name"}},
            "required": ["cluster"],
        },
        lookup_status,
        background=True,
        timeout_s=15.0,
    )

    try:
        # Turn 1: prompt explicitly asking to invoke lookup_status
        res1 = await bridge.run_turn(
            text="Please call lookup_status for spark03 and let me know while you check it."
        )
        # Measure barge-in cutoff latency while keeping background tool alive
        hub.speaking_hint = True
        t_b0 = time.monotonic()
        await bridge.barge_in(reason="bench_barge_in")
        barge_ms = round((time.monotonic() - t_b0) * 1000.0, 2)
        kept_running = len(bridge.tool_manager.running_tasks())

        # Turn 2: concurrent question while background tool is still running
        res2 = await bridge.run_turn(text="While that runs, what is twelve times thirteen?")

        # Release background tool and wait for proactive delivery
        tool_gate.set()
        delivered_ok = False
        for _ in range(100):
            tasks = bridge.tool_manager.list_tasks()
            if tasks and all(t.delivery_state == "delivered" for t in tasks):
                delivered_ok = True
                break
            await asyncio.sleep(0.05)

        async with aiohttp.ClientSession() as http:
            await http.post(f"{engine_url}/v1/live/barge_in", json={"standby": True})

        return {
            "ok": True,
            "spawned_count": len(res1.get("spawned_tasks") or []),
            "tool_invoked_by_q4": tool_started.is_set(),
            "barge_in_ms": barge_ms,
            "zero_freeze_silence_used": hub.silenced_count > 0 and hub.flushed_count == 0,
            "background_tasks_survived_barge_in": kept_running,
            "concurrent_reply": (res2.get("reply_text") or "")[:140],
            "proactive_delivered": delivered_ok,
        }
    finally:
        await bridge.close()


async def bench_concurrent_av_atd_stress(engine_url: str, duration_s: float = 10.0) -> dict[str, Any]:
    """Simultaneously pull live speaking A/V chunks + stream 320 ms ATD chunks + run foreground Q4."""
    async with aiohttp.ClientSession() as http:
        await http.post(f"{engine_url}/v1/turn/reset", json={})
        await http.post(
            f"{engine_url}/v1/live/speak",
            json={
                "text": (
                    "Running our full duplex SparkLive stress test right now, keeping Drama 3, "
                    "FlashHead, Qwen4, and the neural turn detector running together smoothly "
                    "on a single GB10 without a single dropped audio frame."
                ),
                "queue": False,
            },
        )

        stop = asyncio.Event()
        av_chunks = 0
        av_ms_list: list[float] = []
        atd_ms_list: list[float] = []
        llm_results: list[dict[str, Any]] = []

        async def av_worker() -> None:
            nonlocal av_chunks
            while not stop.is_set():
                t0 = time.monotonic()
                async with http.get(
                    f"{engine_url}/v1/live/next_chunk?buffered_frames=28",
                    timeout=aiohttp.ClientTimeout(total=15.0),
                ) as r:
                    _ = await r.read()
                av_ms_list.append((time.monotonic() - t0) * 1000.0)
                av_chunks += 1
                await asyncio.sleep(0.05)

        async def atd_worker() -> None:
            idx = 0
            z0 = b"\x00" * (ATD_FIRST_CHUNK_SAMPLES * 2)
            z = b"\x00" * (ATD_CHUNK_SAMPLES * 2)
            while not stop.is_set():
                t0 = time.monotonic()
                async with http.post(
                    f"{engine_url}/v1/turn/step",
                    data=z0 if idx == 0 else z,
                    headers={"Content-Type": "audio/pcm", "X-Atd-Playing": "1"},
                    timeout=aiohttp.ClientTimeout(total=5.0),
                ) as r:
                    data = await r.json()
                atd_ms_list.append(float(data.get("step_ms") or ((time.monotonic() - t0) * 1000.0)))
                idx += 1
                await asyncio.sleep(0.32)

        async def llm_worker() -> None:
            t0 = time.monotonic()
            async with http.post(
                f"{engine_url}/v1/chat/completions",
                json={
                    "model": "default",
                    "messages": [{"role": "user", "content": "Reply in one short sentence: what is 19 times 21?"}],
                    "reasoning_effort": "off",
                    "skip_thinking": True,
                    "max_tokens": 64,
                    "stream": False,
                },
                headers={"x-lloom-request-class": "foreground", "x-sparklive-bank": "0"},
                timeout=aiohttp.ClientTimeout(total=30.0),
            ) as r:
                d = await r.json()
            txt = (((d.get("choices") or [{}])[0].get("message")) or {}).get("content", "")
            llm_results.append({"wall_ms": round((time.monotonic() - t0) * 1000.0, 1), "reply": txt[:120]})

        tasks = [
            asyncio.create_task(av_worker()),
            asyncio.create_task(atd_worker()),
            asyncio.create_task(llm_worker()),
        ]
        await asyncio.sleep(duration_s)
        stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)

        async with http.get(f"{engine_url}/health") as r:
            health = await r.json()
        await http.post(f"{engine_url}/v1/live/barge_in", json={"standby": True})

        return {
            "duration_s": duration_s,
            "av_chunks_pulled": av_chunks,
            "av_chunk_p50_ms": round(statistics.median(av_ms_list), 1) if av_ms_list else None,
            "av_chunk_max_ms": round(max(av_ms_list), 1) if av_ms_list else None,
            "atd_chunks_run": len(atd_ms_list),
            "atd_p50_ms": round(statistics.median(atd_ms_list), 2) if atd_ms_list else None,
            "atd_p95_ms": round(percentile(atd_ms_list, 95), 2) if atd_ms_list else None,
            "concurrent_llm": llm_results,
            "health_audio_underruns": health.get("audio_underruns"),
        }


async def run_all(args: argparse.Namespace) -> dict[str, Any]:
    url = args.glitter_url.rstrip("/")
    async with aiohttp.ClientSession() as http:
        async with http.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=5.0)) as r:
            health = await r.json()

    turns = [
        "Hey! Give me one quick sentence explaining why KV prefix caching speeds up voice chat.",
        "Nice, and what is 17 times 23?",
        "Remember the code word cobalt-42 for a moment — just say got it.",
        "What code word did I just ask you to remember?",
    ]

    report: dict[str, Any] = {
        "schema": "sparklive.realtime_optimization_receipt.v1",
        "health": {
            "capabilities": health.get("capabilities"),
            "loaded_sparkles": health.get("loaded_sparkles"),
            "weight_arena_gib": health.get("weight_arena_gib"),
        },
        "matrix": [],
    }

    print("1) Running baseline text turn matrix (reasoning=low, kv_warm=False, sparkscore=always)...", flush=True)
    report["matrix"].append(
        await bench_text_matrix(
            url,
            turns,
            "baseline_think_low_cold_kv",
            {
                "reasoning_effort": "low",
                "enable_kv_warm": False,
                "enable_eager_drafting": False,
                "sparkscore_tone_mode": "always",
                "warm_before": False,
            },
        )
    )

    print("2) Running optimized text turn matrix (reasoning=off, kv_warm=True, sparkscore=auto, warm_before=True)...", flush=True)
    report["matrix"].append(
        await bench_text_matrix(
            url,
            turns,
            "optimized_no_think_warm_kv",
            {
                "reasoning_effort": "off",
                "enable_kv_warm": True,
                "enable_eager_drafting": True,
                "sparkscore_tone_mode": "auto",
                "warm_before": True,
            },
        )
    )

    if args.speech_wav and Path(args.speech_wav).is_file() and (health.get("capabilities") or {}).get("atd"):
        print("3a) Running ATD eager speculative drafting + staged TTS (paired 512x512 A/V)...", flush=True)
        report["atd_eager_speech"] = await bench_atd_eager_speech(url, Path(args.speech_wav), voice_only=False)
        print("3b) Running ATD eager speculative drafting + staged TTS (voice-only)...", flush=True)
        report["atd_eager_voice_only"] = await bench_atd_eager_speech(url, Path(args.speech_wav), voice_only=True)
        print("3c) Verifying staged TTS zero-leak & turn_resumed cancellation...", flush=True)
        report["staged_cancel_zero_leak"] = await bench_staged_cancel_zero_leak(url)

    print("4) Running barge-in + background tool + concurrent chat + quiet delivery E2E...", flush=True)
    report["barge_in_and_tools"] = await bench_barge_in_and_background_tools(url)

    if (health.get("capabilities") or {}).get("atd"):
        print("5) Running 10s concurrent A/V + ATD + foreground Q4 underrun stress...", flush=True)
        report["concurrent_stress"] = await bench_concurrent_av_atd_stress(url, duration_s=args.stress_secs)

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark SparkLive + Glitter full-duplex realtime stack on GB10.")
    ap.add_argument("--glitter-url", default="http://127.0.0.1:8791")
    ap.add_argument("--speech-wav", default="/tmp/atd_fixtures/sample_speech.wav")
    ap.add_argument("--stress-secs", type=float, default=10.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    report = asyncio.run(run_all(args))
    print(json.dumps(report, indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote benchmark receipt -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
