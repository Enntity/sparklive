# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
import struct
import time
import aiohttp
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from fractions import Fraction

os.environ.setdefault("SPARKLIVE_ENABLE_WEBRTC", "0")

from gateway.webrtc_gateway import (  # noqa: E402
    DREAM_FADE_MS,
    GlitterMediaHub,
    OPUS_SAMPLES_PER_PKT,
    PreparedFrame,
    VIDEO_H,
    VIDEO_W,
    drift,
    encode_jpeg_rgb,
    prepare_frame_slice,
)


def _solid_rgb(r: int, g: int, b: int) -> np.ndarray:
    arr = np.empty((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
    arr[:, :, 0] = r
    arr[:, :, 1] = g
    arr[:, :, 2] = b
    return arr


def test_prepare_frame_slice_keeps_rgb_for_crossfade_head_without_webrtc():
    frames = np.stack([_solid_rgb(i * 20, 10, 10) for i in range(6)], axis=0)
    p44 = np.zeros(0, dtype=np.int16)
    p48 = np.zeros(0, dtype=np.int16)

    out = prepare_frame_slice(
        frames,
        p44,
        p48,
        0,
        6,
        is_speaking=False,
        need_jpeg=True,
        need_webrtc=False,
        keep_rgb_until=3,
    )
    assert len(out) == 6
    assert all(f.rgb is not None for f in out[:3])
    assert all(f.rgb is None for f in out[3:])
    assert all(len(f.jpeg) > 0 for f in out)


def test_frame_accurate_transition_arms_from_overlay_without_flashing_base():
    hub = GlitterMediaHub("http://127.0.0.1:8791")
    base_rgb = _solid_rgb(10, 20, 220)  # blue FlashHead face
    hub.last_rgb = base_rgb
    hub.last_jpeg = encode_jpeg_rgb(base_rgb)
    hub.has_live_rgb = True
    hub.has_live_frame = True

    overlay_rgb = _solid_rgb(240, 20, 20)  # red still photo overlay
    hub.set_overlay(overlay_rgb, encode_jpeg_rgb(overlay_rgb), caption="photo", fade_ms=0)
    now = time.monotonic()
    assert hub.is_overlay_pausing_idle_pulls(now) is True

    # 202 async Dream wakes pull loop even while opaque overlay is shown
    hub.note_async_scene_staging()
    assert hub.is_overlay_pausing_idle_pulls(now) is False

    # Popping the tagged live Frame 0 snapshots the red overlay (NOT blue base) and resets overlay
    z48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
    dream_rgb = _solid_rgb(20, 230, 30)  # green LTX-2.5 world
    frame0 = PreparedFrame(
        rgb=dream_rgb,
        jpeg=encode_jpeg_rgb(dream_rgb),
        pcm44=b"",
        pcm48_pkts=(z48, z48),
        is_speaking=False,
        transition_ms=320,
        clear_overlay_on_show=True,
    )
    hub._arm_frame_transition(frame0, now)
    assert hub._has_overlay_media() is False
    assert hub._trans_from_rgb is not None
    assert int(hub._trans_from_rgb[0, 0, 0]) == 240
    assert int(hub._trans_from_rgb[0, 0, 2]) == 20
    assert abs(hub._trans_dur - 0.32) < 1e-6


def test_a_scene_drifts_in_like_a_dream():
    rng = np.random.default_rng(1)
    old, new = (np.repeat(np.repeat(rng.integers(0, 256, (32, 32, 3), np.uint8), 16, 0), 16, 1) for _ in range(2))
    # It leaves from exactly what was on screen, lands on exactly what comes next, and never jumps on the way.
    assert np.array_equal(drift(old, new, 0.0), old) and np.array_equal(drift(old, new, 1.0), new)
    way = [drift(old, new, t) for t in np.linspace(0, 1, 28)]
    steps = [np.abs(a.astype(int) - b).mean() for a, b in zip(way, way[1:])]
    assert max(steps) < 0.12 * np.abs(old.astype(int) - new).mean()
    # She may be somewhere else in the new picture. Two sharp faces are never seen at once: the old one has lost all
    # its detail before the new one has any.
    detail, grey = lambda p: np.abs(np.diff(p.astype(int), axis=1)).mean(), np.full_like(old, 128)
    before, after = ([detail(drift(*pair, t)) / detail(old) for t in (.15, .5, .85)] for pair in ((old, grey), (grey, new)))
    assert before[0] > .5 and before[1] < .1 and before[2] < .1 and after[0] < .1 and after[1] < .1 and after[2] > .5

    # Only a change of scene does that.
    hub = GlitterMediaHub("http://127.0.0.1:8791")
    hub.last_rgb, hub.last_jpeg, hub.has_live_rgb, hub.has_live_frame = old, encode_jpeg_rgb(old), True, True
    z48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
    for scene in (True, False):
        hub._arm_frame_transition(PreparedFrame(new, b"", b"", (z48, z48), False, transition_ms=320, new_scene=scene), 5.0)
        assert hub._trans_drifts is scene


def test_a_change_of_scene_starts_from_the_picture_that_is_shown():
    """Without a direct connection pictures are kept as JPEG alone. The RGB one of a while ago is not on screen."""
    hub = GlitterMediaHub("http://127.0.0.1:8791")
    z48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
    pair = lambda rgb, jpeg, **more: PreparedFrame(rgb, jpeg, b"", (z48, z48), False, **more)
    long_ago, now = _solid_rgb(200, 40, 40), _solid_rgb(40, 40, 200)
    hub._showing(pair(long_ago, encode_jpeg_rgb(long_ago)))
    assert hub.has_live_rgb and hub._snapshot_current_rgb() is not None and hub.last_rgb is long_ago
    hub._showing(pair(None, encode_jpeg_rgb(now)))
    hub._showing(pair(None, b""))  # her voice alone, over the same picture
    assert hub.has_live_frame and not hub.has_live_rgb
    hub._arm_frame_transition(pair(long_ago, b"", transition_ms=1100, new_scene=True), 5.0)
    assert np.abs(hub._trans_from_rgb.astype(int) - now).mean() < 4
    hub._encode_pool.shutdown()


def test_begin_scene_transition_dedups_already_pulled_scene_gen():
    hub = GlitterMediaHub("http://127.0.0.1:8791")
    hub._engine_scene_gen = 5
    hub._pending_async_scene = True

    # Pull loop already pulled scene_gen=5 before proxy_post's 200 returned: must NOT re-arm!
    hub.begin_scene_transition(fade_ms=320, live_world=True, engine_scene_gen=5)
    assert hub._pending_async_scene is False
    assert hub._trans_pending_cut is False
    assert hub._force_scene_pull is False
    assert hub._live_world_mode is True

    # Newer scene_gen=6 arms cleanly
    hub.begin_scene_transition(fade_ms=320, live_world=False, engine_scene_gen=6)
    assert hub._trans_pending_cut is True
    assert hub._force_scene_pull is True
    assert hub._live_world_mode is False


def test_barge_in_flushes_av_queues_in_lockstep_and_arms_listening_crossfade():
    from collections import deque

    hub = GlitterMediaHub("http://127.0.0.1:8791")
    talk_rgb = _solid_rgb(200, 120, 60)
    hub.last_rgb = talk_rgb
    hub.last_jpeg = encode_jpeg_rgb(talk_rgb)
    hub.has_live_rgb = True
    hub.has_live_frame = True
    hub.speaking_hint = True
    hub._active_chunk_frames = 56  # a face in a dream. The studio continues from the frame on screen

    z48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
    for _ in range(12):
        hub.frame_q.append(
            PreparedFrame(
                rgb=talk_rgb,
                jpeg=hub.last_jpeg,
                pcm44=b"\x01\x00" * 1764,
                pcm48_pkts=(z48, z48),
                is_speaking=True,
            )
        )
    vq: deque[np.ndarray] = deque([talk_rgb, talk_rgb], maxlen=6)
    aq: deque[np.ndarray] = deque([z48, z48, z48, z48], maxlen=12)
    hub.video_subscribers[1] = vq
    hub.audio_subscribers[1] = aq

    hub.silence_audio_queues()

    # All queued pre-barge-in talking video & audio dropped together (0 A/V skew, 0 silent mouth flaps!)
    assert len(hub.frame_q) == 0
    assert len(vq) == 0
    assert len(aq) == 0
    # Last displayed frame preserved (zero black screen) and 160 ms attentive listening crossfade armed!
    assert hub.has_live_frame is True
    assert len(hub.last_jpeg) > 0
    assert hub.speaking_hint is False
    assert hub._trans_pending_barge is True
    assert hub._barge_trans_ms == 160


def test_history_batch_trimming_preserves_kv_prefix_past_turn_six():
    from bridge.adapters import OpenAISSEAdapter
    from bridge.call_session import VoiceCallBridge

    bridge = VoiceCallBridge("http://127.0.0.1:8791")
    adapter = OpenAISSEAdapter("http://127.0.0.1:8791", is_local_glitter=True)

    # 14 turns (28 messages): must NOT drop Turn 1 or shift prefix on Turns 7..14!
    for i in range(14):
        bridge.history.append({"role": "user", "content": f"u{i}"})
        bridge.history.append({"role": "assistant", "content": f"a{i}"})
        bridge._trim_history()
    assert len(bridge.history) == 28
    assert bridge.history[0]["content"] == "u0"
    msgs = adapter._build_messages("u14", history=bridge.history)
    # System + all 28 history messages + current user = 30
    assert len(msgs) == 30
    assert msgs[1]["content"] == "u0"

    # Turn 15 (30 > 28): batch-trims down to 18 (9 turns) in one step so next 5 turns hit KV cache!
    bridge.history.append({"role": "user", "content": "u14"})
    bridge.history.append({"role": "assistant", "content": "a14"})
    bridge._trim_history()
    assert len(bridge.history) == 18
    assert bridge.history[0]["content"] == "u6"


def test_voice_turns_attach_live_camera_and_clear_on_stop():
    from bridge.adapters import BotAdapter, BotEvent
    from bridge.call_session import VoiceCallBridge
    from bridge.turn_engine import TurnEvent

    seen_snapshots: list[str | None] = []

    class CaptureAdapter(BotAdapter):
        name = "capture"

        async def stream_turn(
            self,
            user_text: str,
            *,
            system_hint: str = "",
            history=None,
            snapshot_b64: str | None = None,
            cancel_event=None,
            **kwargs,
        ):
            seen_snapshots.append(snapshot_b64)
            yield BotEvent(kind="text_delta", text="I can see you clearly.")
            yield BotEvent(kind="turn_end")

    async def _run():
        bridge = VoiceCallBridge("http://127.0.0.1:8791")
        bridge.config["enable_vision_perception"] = False
        bridge.config["enable_sparkscore_tone"] = False
        bridge.config["enable_kv_warm"] = False
        bridge.adapter = CaptureAdapter()

        # Simulate live webcam frame arriving over /ws/call
        await bridge.ingest_camera_frame("data:image/jpeg;base64,ZmFrZWpwZWc=", motion_score=0.2)
        assert bridge._camera_active is True
        assert bridge._fresh_camera_b64() == "ZmFrZWpwZWc="

        # Direct run_turn with attach_camera=True (how voice turn_end launches) receives snapshot
        async def _fake_resolve():
            return "mira"

        async def _fake_sync(_ent):
            return None

        bridge._resolve_entity = _fake_resolve  # type: ignore[method-assign]
        bridge._sync_mind = _fake_sync  # type: ignore[method-assign]

        # Verify _handle_turn_events attaches camera on voice turn_end
        launched: list[dict] = []
        orig_launch = bridge._launch_turn

        def _spy_launch(**kw):
            launched.append(kw)
            return asyncio.create_task(asyncio.sleep(0))

        bridge._launch_turn = _spy_launch  # type: ignore[method-assign]
        await bridge._handle_turn_events([TurnEvent(kind="turn_end", pcm_bytes=b"\x00\x00" * 1600, source="test")])
        assert len(launched) == 1
        assert launched[0]["attach_camera"] is True
        bridge._launch_turn = orig_launch  # type: ignore[method-assign]

        # Turning off camera clears cached frame immediately so next turn gets no image
        bridge.clear_camera()
        assert bridge._camera_active is False
        assert bridge._fresh_camera_b64() is None

        launched.clear()
        bridge._launch_turn = _spy_launch  # type: ignore[method-assign]
        await bridge._handle_turn_events([TurnEvent(kind="turn_end", pcm_bytes=b"\x00\x00" * 1600, source="test")])
        assert len(launched) == 1
        assert launched[0]["attach_camera"] is False

    asyncio.run(_run())


def test_media_pacing_uses_unslewed_time_and_has_a_portable_fallback(monkeypatch):
    from types import SimpleNamespace
    from gateway import webrtc_gateway as gateway

    clock = SimpleNamespace(monotonic=lambda: 17.0)
    monkeypatch.setattr(gateway, "time", clock)
    assert gateway._select_media_clock()() == 17.0
    clock.CLOCK_MONOTONIC_RAW = 4
    clock.clock_gettime = lambda c: 17.29 if c == 4 else 17.0
    assert gateway._select_media_clock()() == 17.29

    def denied(_clock):
        raise OSError("not supported")

    clock.clock_gettime = denied
    assert gateway._select_media_clock()() == 17.0


def test_explicit_legacy_immediate_onset_trims_only_idle_pairs(monkeypatch):
    monkeypatch.setenv("SPARKLIVE_HANDOFF_FRAMES", "0")
    from types import SimpleNamespace

    for option, expected in (("0", [0, 2, 3]), ("1", [2, 3])):
        monkeypatch.setenv("SPARKLIVE_IMMEDIATE_SPEECH", option)
        hub = GlitterMediaHub("http://127.0.0.1:1")
        hub._active_chunk_frames = 24
        hub._reserve_draft_frames = True
        assert hub._idle_low_water() == (24 if option == "1" else 18)
        frames = [SimpleNamespace(is_speaking=i in (2, 3), seq=i) for i in range(5)]
        hub.frame_q.extend(frames)
        hub.trim_idle_for_speech_onset()
        assert len(hub.frame_q) == 5  # keep moving until speech arrives
        assert hub._trim_speech_queue() == 5 - len(expected)
        assert [f.seq for f in hub.frame_q] == expected
        assert hub.frame_q.maxlen == 240


def test_unconnected_peer_cancels_blocked_microphone_and_ignores_late_tracks():

    async def scenario():
        hub = GlitterMediaHub("http://127.0.0.1:1")
        first, other = object(), object()
        hub._peer_tasks = {first: set(), other: set()}
        stopped = []

        async def blocked():
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append(asyncio.current_task().get_name())

        async def timeout():
            await hub._stop_peer_tasks(first)

        hub._start_peer_task(first, blocked, "blocked-mic")
        hub._start_peer_task(other, blocked, "other-mic")
        hub._start_peer_task(first, timeout, "timeout")
        timer = next(t for t in hub._peer_tasks[first] if t.get_name() == "timeout")
        await asyncio.wait_for(timer, 1)
        assert stopped == ["blocked-mic"]
        await hub._stop_peer_tasks(first)
        hub._start_peer_task(first, blocked, "too-late")
        assert first not in hub._peer_tasks
        await hub.stop()
        assert stopped == ["blocked-mic", "other-mic"]
        assert not hub._peer_tasks

    asyncio.run(scenario())


def test_gaps_count_only_between_speaking_frames():
    from types import SimpleNamespace

    hub = GlitterMediaHub("http://127.0.0.1:1")

    def deliver(spoken):
        frame = None if spoken is None else SimpleNamespace(is_speaking=spoken)
        hub._observe_speech_gap(frame)
        hub._last_broadcast_was_speaking = spoken is True

    for flag in [None, True, True, None, False, True, None, None, True]:
        deliver(flag)
    assert hub.speech_gap_frames_total == 2
    deliver(None)
    hub.flush_media_queues()
    deliver(True)
    assert hub.speech_gap_frames_total == 2
    # Over a place the voice waits for no picture. One that shows without it is a gap if more of it is queued.
    hub.note_engine_chunk_frames(32, live_world=True)
    for queued, flag in [(True, True), (True, False), (True, False), (True, True), (False, False), (True, True)]:
        hub.frame_q.clear()
        hub.frame_q.append(SimpleNamespace(is_speaking=queued))
        deliver(flag)
    assert hub.speech_gap_frames_total == 4


def test_early_pairs_wait_for_all_viewers_and_stop_at_scene_boundaries():
    from types import SimpleNamespace

    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub._active_chunk_frames = 24
    hub.ws_clients[1] = SimpleNamespace(paired=True, ahead=True)
    line = SimpleNamespace(is_speaking=True, pcm44=b"pcm", jpeg=b"jpeg")
    hub.frame_q.extend([SimpleNamespace(is_speaking=False), line])
    assert hub._ahead_seconds() == 0
    assert hub._trim_speech_queue() == 0
    assert hub._ahead_seconds() == 0
    assert not hub.frame_q.popleft().is_speaking
    assert hub._ahead_seconds() == .2
    line.jpeg = b""
    assert hub._ahead_seconds() == 0  # a face has no words without its picture
    hub._live_world_mode = True  # over a place the voice often runs ahead of the pictures
    assert hub._ahead_seconds() == .2
    hub._live_world_mode, line.jpeg = False, b"jpeg"
    hub.ws_clients[2] = SimpleNamespace(paired=True, ahead=False)
    assert hub._ahead_seconds() == 0
    del hub.ws_clients[2]
    hub.video_subscribers[2] = []
    assert hub._ahead_seconds() == 0
    del hub.video_subscribers[2]
    hub.audio_subscribers[2] = []
    assert hub._ahead_seconds() == 0
    del hub.audio_subscribers[2]
    hub._trans_pending_cut = True
    assert hub._ahead_seconds() == 0
    hub._trans_pending_cut = False
    hub._overlay_rgb = _solid_rgb(4, 5, 6)
    assert hub._ahead_seconds() == 0
    hub._overlay_rgb = None
    line.pcm44 = b""
    assert hub._ahead_seconds() == 0
    hub.speaking_hint = hub._last_broadcast_was_speaking = True
    assert hub._speech_grace() == 0
    hub.frame_q.clear()
    assert hub._speech_grace() == .04
    hub.ws_clients[1].ahead = False
    assert hub._speech_grace() == 0


def test_broadcast_lead_is_bounded_and_a_barge_or_switch_drops_what_was_not_sent(monkeypatch):
    import contextlib
    import struct
    from gateway import webrtc_gateway as gateway

    async def scenario():
        monkeypatch.setattr(gateway, "_media_time", lambda: 0.0)
        hub = GlitterMediaHub("http://127.0.0.1:1")
        class Socket:
            closed = False

        ws = Socket()
        c = gateway.WsClient(ws, 44100, True, asyncio.Queue(), ahead=True)
        hub.ws_clients[ws] = c
        z = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
        for i in range(10):
            hub.frame_q.append(PreparedFrame(None, b"j" + bytes([i]), bytes([i]) * 3528, (z, z), True))
        task = asyncio.create_task(hub._broadcast_loop())
        try:
            await asyncio.sleep(0)
            assert c.send_q.qsize() == 6
            assert len(hub.frame_q) == 4
            for i in range(6):
                is_bytes, pair = c.send_q.get_nowait()
                assert is_bytes and struct.unpack("<BIBI", pair[:10]) == (3, i + 1, 1, 3528)
                assert pair[10:] == bytes([i]) * 3528 + b"j" + bytes([i])
            for cut in (hub.silence_audio_queues, hub.flush_media_queues):
                c.enqueue(False, "info")
                c.enqueue(True, b"stale media")
                cut()
                assert not any(f.is_speaking or f.pcm44 for f in hub.frame_q)
                assert c.send_q.get_nowait() == (False, "info")
                assert c.send_q.get_nowait() == (False, '{"type":"stream.flush"}')
                assert c.send_q.empty()
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_the_voice_of_a_block_leaves_before_its_pictures(monkeypatch):
    import contextlib
    import struct
    from gateway import webrtc_gateway as gateway

    async def scenario():
        clock = [0.0]
        monkeypatch.setattr(gateway, "_media_time", lambda: clock[0])
        hub = GlitterMediaHub("http://127.0.0.1:1")
        ws, old = (type("Socket", (), {"closed": False})() for _ in range(2))
        new = hub.ws_clients[ws] = gateway.WsClient(ws, 44100, True, asyncio.Queue(), ahead=True, voice_ahead=True)
        plain = hub.ws_clients[old] = gateway.WsClient(old, 44100, True, asyncio.Queue(), ahead=True)
        z = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)

        def block(number, count):
            pairs = [PreparedFrame(None, b"s", b"\1" * 3528, (z, z), True) for _ in range(count)]
            pairs[0].block_voice = b"\1" * 3528 * count
            hub._enqueue(pairs, number)
            hub._broadcast_wake.set()

        def sent(client):
            got = [client.send_q.get_nowait()[1] for _ in range(client.send_q.qsize())]
            return [struct.unpack("<BIBI", m[:10])[::2] if isinstance(m, bytes) else m for m in got]

        hub._enqueue([], 69)
        hub.voice_came(71, np.ones(2 * 1764, np.int16))
        assert not sent(new), "nothing is heard before its line has begun"
        task = asyncio.create_task(hub._broadcast_loop())
        try:
            block(70, 2)
            await asyncio.sleep(.01)
            assert sent(new) == [(4, 1), (4, 1), (3, 3 | 6 << 2), (3, 3 | 6 << 2)]
            hub.voice_came(72, np.ones(1764, np.int16))
            assert sent(new) == [(4, 1)], "at once while she speaks"
            block(71, 2)
            await asyncio.sleep(.01)
            assert sent(new) == [(3, 3 | 7 << 2)] * 2, "and only once"
            hub.voice_came(74, np.ones(1764, np.int16))  # her next line, whose opening has not had its turn
            hub.voice_came(75, np.ones(1764, np.int16))
            hub.voice_came(76, np.ones(1764, np.int16))  # beyond +2 lead cap; stays queued until 74 shows
            block(72, 1)
            await asyncio.sleep(.01)
            assert sent(new) == [(3, 3 | 8 << 2)], "never ahead of a block that is still to be sent"
            block(73, 1)
            await asyncio.sleep(.01)
            assert sent(new) == [(4, 1), (4, 1), (4, 1), (3, 3 | 9 << 2)]  # sends 73, 74, 75; holds 76
            assert hub._sent_early == 75 and len(hub._early) == 1 and hub._early[0][0] == 76
            hub.lower_voice(True)
            assert sent(new) == ['{"type": "stream.level", "level": 0.3}']
            hub.silence_audio_queues()
            assert sent(new) == ['{"type":"stream.flush"}', '{"type": "stream.level", "level": 1.0}']
            assert [m for m in sent(plain) if m != '{"type":"stream.flush"}'] == [], "the cut took the rest"
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_after_a_cut_the_next_picture_waits_for_those_sent_ahead(monkeypatch):
    import contextlib
    from gateway import webrtc_gateway as gateway

    async def scenario():
        clock = [0.0]
        monkeypatch.setattr(gateway, "_media_time", lambda: clock[0])
        hub = GlitterMediaHub("http://127.0.0.1:1")
        ws = type("Socket", (), {"closed": False})()
        c = hub.ws_clients[ws] = gateway.WsClient(ws, 44100, True, asyncio.Queue(), ahead=True)
        z = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
        hub.frame_q.extend(PreparedFrame(None, b"s", b"\1" * 3528, (z, z), True) for _ in range(6))
        task = asyncio.create_task(hub._broadcast_loop())
        try:
            await asyncio.sleep(0)
            assert c.send_q.qsize() == 6  # five of them early
            hub.silence_audio_queues()
            while not c.send_q.empty():
                c.send_q.get_nowait()
            hub.frame_q.append(PreparedFrame(None, b"i", b"", (z, z), False))
            await asyncio.sleep(.01)
            assert c.send_q.empty()
            clock[0] = .24
            hub._broadcast_wake.set()
            await asyncio.sleep(.01)
            assert c.send_q.qsize() == 1
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_the_voice_goes_on_softly_while_somebody_talks_over_it(monkeypatch):
    import contextlib
    from collections import deque
    from types import SimpleNamespace
    from gateway import webrtc_gateway as gateway

    async def scenario():
        clock = [0.0]
        monkeypatch.setattr(gateway, "_media_time", lambda: clock[0])
        hub = GlitterMediaHub("http://127.0.0.1:1")
        sent, heard = hub.audio_subscribers.setdefault(1, deque()), []
        hub.echo_guard = SimpleNamespace(playback=heard.append, reset=lambda: None)
        loud, loud44 = np.full(OPUS_SAMPLES_PER_PKT, 10000, np.int16), np.full(1764, 10000, "<i2").tobytes()

        async def play(frames):
            for _ in range(frames):
                hub.frame_q.append(PreparedFrame(None, b"j", loud44, (loud, loud), True))
                clock[0] += .04
                hub._broadcast_wake.set()
                await asyncio.sleep(.045)
            out = np.concatenate(list(sent))
            sent.clear()
            return out

        task = asyncio.create_task(hub._broadcast_loop())
        try:
            assert (await play(2) == 10000).all()
            hub.lower_voice(True)
            out = await play(3)
            assert out[0] > 9900 and (np.diff(out.astype(int)) <= 0).all() and 1500 < out[-1] < 5000  # no click
            assert abs(int(np.frombuffer(heard[-1], "<i2")[-1]) - int(out[-1])) < 20  # an echo is as soft as the voice was
            hub.lower_voice(False)
            out = await play(3)
            assert (np.diff(out.astype(int)) >= 0).all() and out[-1] == 10000
            # Cut off while it was soft: the next line has its full voice.
            hub.lower_voice(True)
            await play(2)
            hub.silence_audio_queues()
            assert (await play(2) == 10000).all()
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_a_scene_change_is_painted_beside_the_loop_that_sends_the_voice(monkeypatch):
    import contextlib
    import threading
    from collections import deque
    from gateway import webrtc_gateway as gateway

    painters, drift = [], gateway.drift
    monkeypatch.setattr(gateway, "drift", lambda *a: painters.append(threading.get_ident()) or drift(*a))

    async def scenario():
        hub = GlitterMediaHub("http://127.0.0.1:1")
        sent = hub.video_subscribers[1] = deque()
        hub.last_rgb, hub.last_jpeg = _solid_rgb(0, 0, 0), encode_jpeg_rgb(_solid_rgb(0, 0, 0))
        hub.has_live_rgb = hub.has_live_frame = True
        z, new = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16), _solid_rgb(200, 200, 200)
        for i in range(8):
            hub.frame_q.append(PreparedFrame(new, encode_jpeg_rgb(new), b"", (z, z), False))
        hub.frame_q[0].transition_ms, hub.frame_q[0].new_scene = 200, True
        task = asyncio.create_task(hub._broadcast_loop())
        try:
            await asyncio.sleep(.45)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        way = [int(frame[0, 0, 0]) for frame in sent]
        assert all(b >= a - 2 for a, b in zip(way, way[1:]))  # JPEG rounds
        assert way[0] < 20 and way[-1] >= 198 and any(20 < v < 180 for v in way)

    asyncio.run(scenario())
    assert painters and threading.get_ident() not in painters


def test_render_handoff_preserves_published_motion_window(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("SPARKLIVE_IMMEDIATE_SPEECH", "1")
    monkeypatch.setenv("SPARKLIVE_HANDOFF_FRAMES", "16")
    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub._active_chunk_frames = 24
    assert hub._idle_low_water() == 16
    frames = [SimpleNamespace(is_speaking=False, seq=i) for i in range(12)]
    hub.frame_q.extend(frames)
    assert hub._trim_speech_queue() == 0
    assert list(hub.frame_q) == frames
    spoken = SimpleNamespace(is_speaking=True, seq=12)
    hub.frame_q.extend([spoken, frames[0]])
    assert hub._trim_speech_queue() == 0
    assert list(hub.frame_q) == frames + [spoken, frames[0]]
    hub._active_chunk_frames = 48
    assert hub._idle_low_water() >= 52


def test_draft_and_speech_prefill_keep_streaming_world_buffered():
    hub = GlitterMediaHub("http://127.0.0.1:8791")
    hub.reserve_draft_window(True)
    assert hub._pause_idle_for_voice(30)
    hub.note_engine_chunk_frames(64, live_world=True)
    target = hub._speak_target_frames()
    hub.note_engine_chunk_frames(32, live_world=True)
    assert hub._speak_target_frames() == target == 88
    assert not hub._pause_idle_for_voice(30)
    assert hub._pause_idle_for_voice(50)
    hub.reserve_draft_window(False)
    assert hub.begin_speech_prefill()
    assert not hub._pause_idle_for_voice(30)
    hub.note_engine_chunk_frames(64, live_world=False)
    assert hub._pause_idle_for_voice(30)
    assert not hub._pause_idle_for_voice(5)
    hub.end_speech_prefill()
    assert not hub._pause_idle_for_voice(30)


def test_a_draft_never_spends_the_pictures_a_first_block_needs(monkeypatch):
    # Behind a film being made, the first spoken block has taken 970 ms to arrive.
    monkeypatch.setenv("SPARKLIVE_HANDOFF_FRAMES", "36")
    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub._active_chunk_frames = 24
    assert hub._idle_low_water() == 36
    hub.reserve_draft_window(True)
    assert hub._pause_idle_for_voice(30)
    assert not hub._pause_idle_for_voice(23)


def test_an_idle_pull_asks_for_all_the_frames_it_is_short_of(monkeypatch):
    # Pulled three at a time behind a film being made, frames arrive no faster than they play.
    from types import SimpleNamespace

    async def asked(hint, queued=12, gesture=False, unpacking=0, caller=False):
        monkeypatch.setenv("SPARKLIVE_HANDOFF_FRAMES", "36")
        hub = GlitterMediaHub("http://127.0.0.1:1")
        hub._active_chunk_frames = 24
        hub.video_subscribers[1] = []
        hub.last_jpeg = b"ready"
        hub.speaking_hint = hint
        hub.caller_talks = lambda: caller
        hub._pending_tail_frames = unpacking
        hub.frame_q.extend(SimpleNamespace(is_speaking=False, pcm44=b"", transition_ms=0, clear_overlay_on_show=False)
                           for _ in range(queued))
        if gesture:
            hub.trim_idle_for_gesture()
        url = asyncio.get_running_loop().create_future()

        async def get(where):
            url.set_result(where)
            await asyncio.Future()

        hub._http = SimpleNamespace(get=get)
        task = asyncio.create_task(hub._pull_loop())
        try:
            return await asyncio.wait_for(url, 5)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            hub._encode_pool.shutdown()

    assert "&want=26" in asyncio.run(asked(False))
    # Nor does a gesture that is ready wait for a queue that is full: it takes the place of what is in it.
    assert "&idle=40" in asyncio.run(asked(False, queued=40, gesture=True))
    assert "want=" not in asyncio.run(asked(True))  # the voice must not wait behind them
    # A reply can also take the place of those that arrived and are not in the queue yet.
    assert "&idle=24" in asyncio.run(asked(True, unpacking=12))
    # The engine puts films aside while the caller talks, long before there are words to write down.
    assert "&caller=1" in asyncio.run(asked(False, caller=True)) and "caller=" not in asyncio.run(asked(False))


def test_progressive_av_preserves_every_packet_and_discards_interrupted_tail(monkeypatch):
    import struct
    from types import SimpleNamespace
    from gateway.webrtc_gateway import CUT_OFF_FRAMES, PCM44_SAMPLES_PER_FRAME, _SILENCE, resample_i16_44k_to_48k

    monkeypatch.delenv("SPARKLIVE_GLITTER_SCALE", raising=False)

    async def run(interrupt=False, home=False, seen=False, place=0):
        hub = GlitterMediaHub("http://127.0.0.1:1")
        hub.video_subscribers[1] = []
        hub.last_jpeg = b"ready"
        hub._engine_scene_gen = 4
        if place:  # its silent pictures are queued, and the voice goes over them
            hub.note_engine_chunk_frames(32, live_world=True)
            hub.frame_q.extend(PreparedFrame(np.full((1, 1, 3), 90 + i, np.uint8), b"", b"", (_SILENCE, _SILENCE), False)
                               for i in range(place))
        count = 12
        size = 1024 * 1024 * 3
        audio = np.arange(PCM44_SAMPLES_PER_FRAME * count, dtype=np.int16)
        drained = asyncio.Event()
        urls = []

        class Response:
            status = 200
            headers = {"x-sparklive-side": "1024", **({
                "x-sparklive-scene-gen": "5", "x-sparklive-transition-ms": "320"} if home else {})}

            def __init__(self):
                self.content = self
                self.i = 0
                if home:  # the engine's answer to coming home overtakes the block that shows it
                    hub.begin_scene_transition(live_world=False, engine_scene_gen=5)

            async def readexactly(self, n):
                if n == 16:
                    return struct.pack("<4sIII", b"SAL2", 1, size * count, audio.nbytes)
                if self.i == 1:
                    assert len(hub.frame_q) == place + 1  # the first picture does not wait for others
                    await asyncio.sleep(0)
                    # Nor does the next block, which takes nearly as long to make as this one plays.
                    assert len(urls) == 2 and f"buffered_frames={count}&" in urls[1]
                    if interrupt:
                        hub._last_broadcast_was_speaking = seen
                        hub.silence_audio_queues()
                result = audio.tobytes() if self.i == 0 else b""
                while len(result) < n:
                    result += bytes([self.i]) * size
                    self.i += 1
                return result

            def release(self):
                drained.set()

        class Session:
            async def get(self, url):
                assert "upscale=2&progressive=1" in url
                urls.append(url)
                if len(urls) == 2 and interrupt:  # the engine stops making it
                    await drained.wait()
                    return SimpleNamespace(status=200, headers={"x-sparklive-barge-aborted": "1"}, release=lambda: None)
                if len(urls) > 1:
                    await asyncio.Future()
                return Response()

        hub._http = Session()
        task = asyncio.create_task(hub._pull_loop())
        try:
            await asyncio.wait_for(drained.wait(), timeout=5)
            # Of a line somebody saw begin, as much still plays as covers the render of her return, without the voice.
            n = CUT_OFF_FRAMES if seen else 0 if interrupt else count
            for _ in range(9):
                await asyncio.sleep(0)
            assert (f"&dropped={count - n}" in urls[-1]) == interrupt
            assert [f.rgb[0, 0, 0] for f in hub.frame_q] == [90 + i for i in range(place)] + list(range(n))
            assert [f.is_speaking for f in hub.frame_q] == [i < n and not interrupt for i in range(place + n)]
            if interrupt:
                assert not any(f.is_speaking or f.pcm44 or np.any(f.pcm48_pkts) for f in hub.frame_q)
                return
            assert (hub.frame_q[0].transition_ms, hub.frame_q[0].new_scene) == ((DREAM_FADE_MS, True) if home else (0, False))
            assert b"".join(f.pcm44 for f in hub.frame_q) == audio[:n*PCM44_SAMPLES_PER_FRAME].tobytes()
            opus = np.concatenate([pkt for f in hub.frame_q if f.is_speaking for pkt in f.pcm48_pkts])
            assert np.array_equal(opus, resample_i16_44k_to_48k(audio)[:n*2*OPUS_SAMPLES_PER_PKT])
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(run())
    asyncio.run(run(interrupt=True))
    asyncio.run(run(interrupt=True, seen=True))
    asyncio.run(run(home=True))
    asyncio.run(run(place=5))


def test_viewers_hear_of_a_scene_with_its_first_picture():
    hub = GlitterMediaHub("http://127.0.0.1:1")
    try:
        assert hub._scene_on_stage("studio") == "studio"  # nobody is watching: nothing to wait for
        hub.video_subscribers[1] = []
        assert hub._scene_on_stage("dream-1") == "studio"  # the engine is there; its pictures are still queued
        hub._arm_frame_transition(PreparedFrame(None, b"", b"", (), False, transition_ms=DREAM_FADE_MS, new_scene=True), 1.0)
        assert hub._tel_wake.is_set()
        assert hub._scene_on_stage("dream-1") == "dream-1"
        assert [hub._scene_on_stage("studio") for _ in range(4)] == ["dream-1"] * 3 + ["studio"]  # a cut without a mark
    finally:
        hub._encode_pool.shutdown()


def test_a_new_scene_is_told_at_once_not_at_the_next_look():
    import json
    from types import SimpleNamespace

    async def run():
        hub, scene, staging, told = GlitterMediaHub("http://127.0.0.1:1"), "studio", False, []

        class Health:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def json(self):
                return {"active_scene": scene, "dream_staging": staging}

        hub._http = SimpleNamespace(get=lambda *_, **__: Health())
        hub.video_subscribers[1] = []
        hub.datachannels = [SimpleNamespace(readyState="open", send=lambda m: told.append(json.loads(m)["shown_scene"]))]
        task = asyncio.create_task(hub._telemetry_loop())
        try:
            await asyncio.sleep(0.05)
            scene = "dream-1"
            hub._arm_frame_transition(PreparedFrame(None, b"", b"", (), False, transition_ms=DREAM_FADE_MS, new_scene=True), 1.0)
            await asyncio.sleep(0.05)
            assert not task.done() and told[-1] == "dream-1"
            # One being painted is looked for more often than once a second, and fetched when it is ready.
            staging = True
            hub._tel_wake.set()
            await asyncio.sleep(0.05)
            scene, looks = "dream-2", len(told)
            await asyncio.sleep(0.3)
            assert len(told) == looks + 1 and hub.telemetry["active_scene"] == "dream-2"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(run())


def test_an_interruption_does_not_lose_the_way_into_a_scene(monkeypatch):
    import struct

    monkeypatch.delenv("SPARKLIVE_LEGACY_HANDOFF", raising=False)

    async def run():
        hub = _studio_hub(0)
        hub.video_subscribers[1] = []
        hub.last_jpeg = b"ready"
        hub._engine_scene_gen = 4
        hub.force_speech_pulls = 1
        asked, done = [], asyncio.Event()
        rgb = np.zeros((24, VIDEO_H, VIDEO_W, 3), np.uint8).tobytes()

        class Response:
            status = 200

            def __init__(self, spoken):
                self.content, self.spoken = self, spoken
                self.headers = {"x-sparklive-chunk-frames": "24", "x-sparklive-scene-gen": "5",
                                "x-sparklive-transition-ms": "320" if spoken else "0"}

            async def readexactly(self, n):
                return struct.pack("<4sIII", b"SAL1", int(self.spoken), len(rgb), 0)

            async def read(self):
                return rgb

            def release(self):
                if not self.spoken:
                    done.set()

        class Session:
            async def get(self, url):
                asked.append(url)
                if len(asked) == 1:
                    hub.silence_audio_queues()  # talked over just as the new place arrives
                    return Response(True)
                return Response(False)

        hub._http = Session()
        task = asyncio.create_task(hub._pull_loop())
        try:
            await asyncio.wait_for(done.wait(), 4)
            fades = [(f.transition_ms, f.new_scene) for f in hub.frame_q if f.transition_ms]
            assert fades == [(DREAM_FADE_MS, True)]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(run())


def test_a_new_shot_of_a_place_drifts_in_behind_the_pictures_before_it(monkeypatch):
    import struct

    monkeypatch.delenv("SPARKLIVE_LEGACY_HANDOFF", raising=False)

    async def run():
        hub = _studio_hub(0)
        hub.video_subscribers[1] = []
        hub.last_jpeg = b"ready"
        hub._engine_scene_gen = 5
        hub._live_world_mode = True
        hub._active_chunk_frames = 32
        hub.force_speech_pulls = 1
        asked, done = [], asyncio.Event()
        rgb = np.zeros((32, VIDEO_H, VIDEO_W, 3), np.uint8).tobytes()

        class Response:
            status = 200

            def __init__(self, shot):
                self.content = self
                self.headers = {"x-sparklive-chunk-frames": "32", "x-sparklive-scene-gen": "5",
                                "x-sparklive-live-world": "1", "x-sparklive-transition-ms": "1100" if shot else "0"}

            async def readexactly(self, n):
                return struct.pack("<4sIII", b"SAL1", 0, len(rgb), 0)

            async def read(self):
                return rgb

            def release(self):
                pass

        class Session:
            async def get(self, url):
                asked.append(url)
                if len(asked) == 3:
                    done.set()
                    await asyncio.sleep(9)
                return Response(len(asked) == 2)

        hub._http = Session()
        task = asyncio.create_task(hub._pull_loop())
        try:
            await asyncio.wait_for(done.wait(), 4)
            await asyncio.sleep(0.2)
            fades = [(i, f.new_scene, f.clear_overlay_on_show) for i, f in enumerate(hub.frame_q) if f.transition_ms]
            assert len(hub.frame_q) == 64
            assert fades == [(32, True, False)]
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(run())


def test_mid_idle_speech_return_and_resume_deliver_exact_engine_frames(monkeypatch):
    import struct
    from gateway import trajectory, settle
    from gateway.webrtc_gateway import PCM44_SAMPLES_PER_FRAME

    monkeypatch.delenv("SPARKLIVE_LEGACY_HANDOFF", raising=False)
    calls = []
    def forbidden(*args):
        calls.append(True)
        raise AssertionError("Unrequested post-render correction")
    for module, names in ((trajectory, ["join", "join_speech"]),
                          (settle, ["release_slice", "align_continuation", "align_head"])):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)

    async def run():
        hub = GlitterMediaHub("http://127.0.0.1:1")
        hub.video_subscribers[1] = []
        hub.last_jpeg = b"ready"
        hub.note_engine_chunk_frames(24)
        finished = asyncio.Event()
        clips = iter(["listen", "speech_live", "live_settle_neutral",
                      "speech_live", "live_settle_neutral", "nod"])
        sent, sound = [], []

        class Response:
            status = 200
            def __init__(self, clip):
                self.content = self
                self.headers = {"x-sparklive-clip": clip, "x-sparklive-chunk-frames": "24"}
                self.voice = clip == "speech_live"
                frames = [_solid_rgb(9 * (len(sent) + i), 41, 93) for i in range(3)]
                sent.extend(frames)
                self.rgb = np.stack(frames).tobytes()
                self.pcm = bytes([len(sent)]) * (6 * PCM44_SAMPLES_PER_FRAME) if self.voice else b""
                sound.append(self.pcm)

            async def readexactly(self, n):
                return struct.pack("<4sIII", b"SAL1", int(self.voice), len(self.rgb), len(self.pcm))

            async def read(self):
                return self.rgb + self.pcm

            def release(self):
                if len(sent) == 18:
                    finished.set()

        class Session:
            async def get(self, url):
                if finished.is_set():
                    await asyncio.Future()
                return Response(next(clips))

        hub._http = Session()
        hub._idle_low_water = lambda: 24
        task = asyncio.create_task(hub._pull_loop())
        try:
            await asyncio.wait_for(finished.wait(), 4)
            assert not calls
            np.testing.assert_array_equal([f.rgb for f in hub.frame_q], sent)
            assert b"".join(f.pcm44 for f in hub.frame_q if f.pcm44) == b"".join(sound)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(run())


def test_paired_sender_limits_encoder_backlog_without_delaying_the_other_track():
    from collections import deque
    from gateway.webrtc_gateway import _bound_av_skew

    # Four frames of encoder backlog left from startup. Audio is on time.
    video, audio = deque(range(5)), deque([8, 9])
    _bound_av_skew(video, audio)
    assert list(video) == [3, 4]
    assert list(audio) == [8, 9]

    for images in range(1, 7):
        for packets in range(2, 13):
            video = deque(range(images))
            audio = deque(range(packets))
            _bound_av_skew(video, audio)
            assert abs(2 * len(video) - len(audio)) <= 2
            assert video[-1] == images - 1 and audio[-1] == packets - 1
            if abs(2 * images - packets) <= 2:
                assert len(video) == images and len(audio) == packets


def test_paired_sender_reports_use_one_media_clock_and_echo_the_right_id(monkeypatch):
    import sys
    from types import SimpleNamespace
    from gateway import webrtc_gateway as gateway

    now = iter([0.0, 0.25, 1.25, 2.25, 3.25, 4.25])
    monkeypatch.setattr(gateway, "_media_time", lambda: next(now))
    epoch = 123456789 << 32
    wall = iter([epoch])   # A second wall clock read would fail.
    monkeypatch.setitem(sys.modules, "aiortc.clock", SimpleNamespace(current_ntp_time=lambda: next(wall)))

    class Sender:
        track = SimpleNamespace(_t0=0)
        _RTCRtpSender__lsr = 0

        async def _send_rtcp(self, packets):
            self.packets = packets

    video, audio = Sender(), Sender()
    gateway._pair_report_clocks(video, audio)
    for track, elapsed in [(video, 0.25), (audio, 1.25)]:
        report = SimpleNamespace(sender_info=SimpleNamespace(ntp_timestamp=0, rtp_timestamp=456))
        goodbye = SimpleNamespace()
        asyncio.run(track._send_rtcp([report, goodbye]))
        expected = epoch + int(elapsed * (1 << 32))
        assert track.packets == [report, goodbye]
        assert report.sender_info.ntp_timestamp == expected
        assert report.sender_info.rtp_timestamp == 456
        assert track._RTCRtpSender__lsr == (expected >> 16) & 0xffffffff

    for track, rate in ((video, 90000), (audio, 48000)):
        report = SimpleNamespace(sender_info=SimpleNamespace(ntp_timestamp=0, rtp_timestamp=999))
        asyncio.run(track._send_rtcp([report]))
        assert report.sender_info.rtp_timestamp == 456 + 2 * rate


def test_no_picture_is_much_larger_than_the_others():
    # A whole one every ten seconds, or a new scene, was five times the size of the rest. Then the
    # caller's browser holds back every picture by a fifth of a second, and the voice with them.
    import inspect
    from gateway import webrtc_gateway as gateway
    import av
    from aiortc.codecs.h264 import H264Encoder

    rng, rate = np.random.default_rng(3), 2_000_000
    old, new = (np.kron(rng.integers(0, 255, (64, 64, 3), np.uint8), np.ones((8, 8, 1), np.uint8)) for _ in range(2))
    asks = "target_bitrate" in inspect.signature(H264Encoder._encode_frame).parameters  # aiortc 1.18

    def sizes(even):
        class Encoder(H264Encoder):
            pass
        if even:
            gateway._even_pictures(Encoder)
        encoder, out = Encoder(), []
        if not asks:
            encoder.target_bitrate = rate
        for i in range(300):
            picture = np.roll(old if i < 260 else new, i % 16, axis=1)
            frame = av.VideoFrame.from_ndarray(picture, format="rgb24").reformat(format="yuv420p")
            frame.pts = i
            nals = list(encoder._encode_frame(frame, force_keyframe=i == 280, target_bitrate=rate) if asks
                        else encoder._encode_frame(frame, i == 280))
            out.append((sum(map(len, nals)), any(nal[0] & 31 == 5 for nal in nals)))
        # One thread out of twenty waited 700 ms for a processor in a virtual machine that was idle.
        assert not even or encoder.codec.thread_count == 2
        encoder.reset()
        assert encoder.codec is None
        return [n for n, _ in out], [i for i, (_, whole) in enumerate(out) if whole]

    before, whole = sizes(False)
    assert 250 in whole and max(before[1:]) > rate / 8 * .08
    after, whole = sizes(True)
    assert 0 in whole and 280 in whole and 250 not in whole
    assert min(after) > 0 and max(after) <= rate / 8 * .08 * 1.1

    # The browser asks for another bitrate five times a second. It counts at once, for the largest picture too,
    # and the same encoder goes on: one that starts over sends a whole picture, and can wait seconds for its turn.
    class Encoder(H264Encoder):
        pass
    gateway._even_pictures(Encoder)
    encoder, out, whole = Encoder(), [], []
    for i in range(240):
        now = rate if i < 60 else rate // 2 if i < 180 else rate * 3 // 4
        picture = np.roll(old if i < 120 else new, 8 * i, axis=0) ^ rng.integers(0, 32, old.shape, np.uint8)
        frame = av.VideoFrame.from_ndarray(np.tile(picture, (2, 2, 1)), format="rgb24").reformat(format="yuv420p")
        frame.pts = i
        if not asks:
            encoder.target_bitrate = now
        nals = list(encoder._encode_frame(frame, False, target_bitrate=now) if asks else encoder._encode_frame(frame, False))
        out.append(sum(map(len, nals)) / (now / 8))
        whole += [i] * any(nal[0] & 31 == 5 for nal in nals)
        first = encoder.codec if not i else first
    assert encoder.codec is first and whole == [0]
    assert max(out) <= .08 * 1.1
    full, half, more = (sum(out[at:at + 50]) * share for at, share in ((10, 1), (70, .5), (190, .75)))
    assert half < .75 * full and more > 1.25 * half


def test_a_browser_shows_her_in_the_colours_of_her_portrait():
    import inspect
    from gateway import webrtc_gateway as gateway
    import av
    from aiortc.codecs.h264 import H264Encoder
    from av.video.reformatter import Colorspace

    asks = "target_bitrate" in inspect.signature(H264Encoder._encode_frame).parameters  # aiortc 1.18
    bitrate = {"target_bitrate": 4_000_000} if asks else {}

    class Encoder(H264Encoder):
        pass
    gateway._even_pictures(Encoder)
    encoder, reader = Encoder(), av.CodecContext.create("h264", "r")
    for colour in ((81, 192, 214), (207, 152, 117)):  # her hair, her skin
        frame = av.VideoFrame.from_ndarray(np.full((1024, 1024, 3), colour, np.uint8), format="rgb24")
        frame.pts, frame.time_base = 0, Fraction(1, 25)
        nals = encoder._encode_frame(frame, force_keyframe=True, **bitrate)
        shown = reader.decode(av.Packet(b"".join(b"\0\0\0\1" + nal for nal in nals)))
        for picture in shown:
            assert picture.colorspace == Colorspace.ITU709  # it says so, and it is so
            seen = picture.reformat(format="rgb24", src_colorspace=Colorspace.ITU709).to_ndarray()[512, 512]
            assert np.abs(seen.astype(int) - colour).max() <= 3
        assert shown


def test_a_late_picture_or_sound_carries_the_time_it_was_sent(monkeypatch):
    # Stamped as if they were on time, all that follow look late. The caller's browser holds every
    # one of them back by as much, and the voice with them, for the rest of the call.
    from types import SimpleNamespace
    from gateway import webrtc_gateway as gateway

    now = [100.0]
    monkeypatch.setattr(gateway, "_media_time", lambda: now[0])

    async def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(gateway.asyncio, "sleep", sleep)
    for rate, step in ((gateway.VIDEO_FPS, 1), (gateway.OPUS_SR, gateway.OPUS_SAMPLES_PER_PKT)):
        track, begun = SimpleNamespace(_t0=now[0], _pts=0), now[0]
        for stall in (0, 0, .05, 0, 0, .21, 0, 0, 1.3, 0):
            now[0] += stall
            asyncio.run(gateway._keep_time(track, rate, step))
            assert track._pts % step == 0
            assert -.001 <= now[0] - begun - track._pts / rate <= .08
            track._pts += step
        assert track._t0 == begun

def test_the_callers_sound_is_passed_on_as_it_arrives():
    from types import SimpleNamespace
    from gateway.webrtc_gateway import PromptSound, _hear_at_once

    def heard(*numbers):
        sound = PromptSound()
        return [[f.timestamp // 960 for f in sound.add(SimpleNamespace(sequence_number=n % 65536, timestamp=960 * n, _data=b""))[1]]
                for n in numbers]

    assert heard(65534, 65535, 65536, 65537) == [[65534], [65535], [65536], [65537]]
    assert heard(5, 7, 6, 8) == [[5], [], [6, 7], [8]]
    assert heard(5, 7, 8, 9, 10, 11) == [[5], [], [], [], [7, 8, 9, 10], [11]]  # one was lost
    assert heard(5, 6, 5, 7) == [[5], [6], [], [7]]  # one came twice
    assert heard(5000, 5001, 7, 8) == [[5000], [5001], [7], [8]]  # the browser started over
    module = SimpleNamespace(JitterBuffer=lambda **kw: kw)
    _hear_at_once(module)
    assert isinstance(module.JitterBuffer(capacity=16, prefetch=4), PromptSound)
    assert module.JitterBuffer(capacity=512, is_video=True) == {"capacity": 512, "is_video": True}


def test_a_track_waits_a_moment_for_a_late_pair(monkeypatch):
    from gateway import webrtc_gateway as gateway

    slept, queue = [], []

    async def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 2:
            queue.append("pair")

    monkeypatch.setattr(gateway.asyncio, "sleep", sleep)
    asyncio.run(gateway._wait_for_pair(queue))
    asyncio.run(gateway._wait_for_pair(queue))
    assert slept == [.005, .005]
    asyncio.run(gateway._wait_for_pair([]))
    assert sum(slept) <= .031  # then a silent one goes out in time


def test_gateway_native_resolution_opt_out(monkeypatch):
    monkeypatch.setenv("SPARKLIVE_GLITTER_SCALE", "1")
    hub = GlitterMediaHub("http://127.0.0.1:1")
    assert not hub._detail
    assert hub.output_side == 512
    hub._encode_pool.shutdown()


def test_reply_replaces_only_trailing_silent_pairs():
    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub._keep_motion_window = True
    zero = np.zeros(OPUS_SAMPLES_PER_PKT, np.int16)
    pairs = [PreparedFrame(_solid_rgb(i, 0, 0), b"", b"", (zero, zero), False) for i in range(8)]
    pairs[2].is_speaking = True
    hub.frame_q.extend(pairs)
    assert hub._spare_idle() == 5
    assert hub._drop_idle(3) == 3 and list(hub.frame_q) == pairs[:5]
    # A late answer cannot take back frames that were already shown or voiced.
    assert hub._drop_idle(9) == 2 and list(hub.frame_q) == pairs[:3]
    hub.frame_q.append(pairs[4])
    pairs[4].transition_ms = 120
    assert hub._spare_idle() == 0
    pairs[4].transition_ms = 0
    hub._live_world_mode = True
    assert hub._drop_idle(1) == 0
    hub._encode_pool.shutdown()


def test_what_a_block_replaces_is_left_out_before_it_is_made():
    """The engine says where a block joins the queued pictures as soon as it knows. If it then takes longer than it
    thought, nothing after that place is shown: she would jump back to it."""
    async def run():
        async def voice(request):
            answer = web.StreamResponse()
            await answer.prepare(request)
            for ask, count in ((6, 5), (7, 3)):  # the first is of a block that came already
                await answer.write(struct.pack("<IIII", 0, 8, ask, count))
            await asyncio.sleep(5)
            return answer

        app = web.Application()
        app.router.add_get("/v1/live/voice", voice)
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            hub = GlitterMediaHub(str(server.make_url("")).rstrip("/"))
            hub._keep_motion_window, hub._http, hub._asks = True, http, 7
            zero = np.zeros(OPUS_SAMPLES_PER_PKT, np.int16)
            pairs = [PreparedFrame(_solid_rgb(i, 0, 0), b"", b"", (zero, zero), False) for i in range(8)]
            hub.frame_q.extend(pairs)
            listening = asyncio.create_task(hub._voice_loop())
            while len(hub.frame_q) == 8:
                await asyncio.sleep(0.01)
            assert list(hub.frame_q) == pairs[:5]
            await hub._join(3)  # the block itself says so too
            assert list(hub.frame_q) == pairs[:5]
            await hub._join(4)  # and may join one before that
            assert list(hub.frame_q) == pairs[:4]
            listening.cancel()
            hub._encode_pool.shutdown()

    asyncio.run(asyncio.wait_for(run(), 5))


def test_pictures_keep_their_pace_up_to_a_known_join():
    """She slows down over her last pictures only while nobody knows what follows them."""
    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub._keep_motion_window = True
    zero = np.zeros(OPUS_SAMPLES_PER_PKT, np.int16)
    pairs = [PreparedFrame(_solid_rgb(i, 0, 0), b"", b"", (zero, zero), False) for i in range(8)]
    hub.frame_q.extend(pairs)
    asyncio.run(hub._join(5))
    assert [hub._next_pair() for _ in range(4)] == [*pairs[:3], None]
    hub._encode_pool.shutdown()


def test_it_is_known_when_her_last_sound_comes():
    """The engine fills her last block up with silence. Whoever answers need not sit through that."""
    hub = _studio_hub(0)
    zero = np.zeros(OPUS_SAMPLES_PER_PKT, np.int16)
    hub.speaking_hint = False
    said, still = (PreparedFrame(None, b"", np.full(1764, v, np.int16).tobytes(), (zero, zero), True) for v in (4000, 12))
    hub.frame_q.extend([still, said, still, still])
    assert hub.voice_left() == 2
    hub.frame_q.popleft()
    hub.frame_q.popleft()
    assert hub.voice_left() == 0
    hub.speaking_hint = True  # she only draws breath: more is being made
    assert hub.voice_left() is None
    hub.speaking_hint, behind = False, hub._speak_gen
    hub.expect_speech()  # another line is on its way
    assert hub.voice_left() is None and hub._speak_gen != behind
    hub._encode_pool.shutdown()


def test_a_line_made_before_its_turn_waits_for_it():
    from collections import deque

    async def scenario():
        hub = _studio_hub(0)
        hub.hold_voice()
        zero = np.zeros(OPUS_SAMPLES_PER_PKT, np.int16)
        hub.frame_q.extend(PreparedFrame(_solid_rgb(i, 0, 0), b"", b"\x01\x00" * i, (zero, zero), bool(i)) for i in range(2))
        assert hub.voice_frames_due() == 0
        hub.video_subscribers[1] = deque()
        task = asyncio.create_task(hub._broadcast_loop())
        await asyncio.sleep(.15)
        assert [f.is_speaking for f in hub.frame_q] == [True] and not hub._last_broadcast_was_speaking
        hub.release_voice()
        await asyncio.sleep(.1)
        assert not hub.frame_q and hub.voice_frames == 1
        hub.hold_voice()
        hub.silence_audio_queues()
        assert not hub._voice_held
        task.cancel()
        hub._encode_pool.shutdown()

    asyncio.run(scenario())


def test_her_next_line_does_not_wait_behind_quiet_pictures():
    from collections import deque
    from gateway.webrtc_gateway import VIDEO_FPS

    async def scenario(spoken):
        hub = _studio_hub(24 if spoken else 0, silent_first=0 if spoken else 24)
        pictures, sound = deque(range(3), maxlen=6), deque(range(6), maxlen=12)
        hub.video_subscribers[1], hub.audio_subscribers[1] = pictures, sound
        hub._webrtc_av_pairs[1] = (pictures, sound)
        task, shown = asyncio.create_task(hub._broadcast_loop()), []
        for _ in range(16):  # a browser that takes a pair whenever one is due
            await asyncio.sleep(1 / VIDEO_FPS)
            shown.append(pictures.popleft())
            sound.popleft(), sound.popleft()
        task.cancel()
        hub._encode_pool.shutdown()
        reds = [int(np.asarray(p).flat[0]) for p in shown[3:]]
        assert reds == list(range(reds[0], reds[0] + len(reds)))  # none is skipped, and none shown twice
        return len(pictures)

    assert asyncio.run(scenario(False)) <= 1
    assert asyncio.run(scenario(True)) >= 2


def _studio_hub(spoken, silent_first=0, silent_last=0):
    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub._keep_motion_window = True
    hub.has_live_frame = True
    hub.speaking_hint = True
    voice = np.ones(OPUS_SAMPLES_PER_PKT, np.int16)
    kinds = [False] * silent_first + [True] * spoken + [False] * silent_last
    hub.frame_q.extend(
        PreparedFrame(_solid_rgb(i, 0, 0), b"", b"\x01\x00" if k else b"", (voice, voice), k)
        for i, k in enumerate(kinds)
    )
    return hub


def test_interrupting_an_unheard_line_leaves_the_picture_alone():
    from collections import deque

    for spoken in (0, 21):
        hub = _studio_hub(spoken, silent_first=12)
        shown = list(hub.frame_q)[:12]
        hub.video_subscribers[1] = deque([1, 2])
        hub.audio_subscribers[1] = deque([1, 2])
        hub.silence_audio_queues()
        assert list(hub.frame_q) == shown and list(hub.video_subscribers[1]) == [1, 2]
        assert not hub.audio_subscribers[1]
        assert hub._unshown == spoken
        assert not hub.speaking_hint and not hub._trans_pending_barge
        hub._encode_pool.shutdown()


def test_interrupting_a_queued_line_mutes_it_and_counts_what_was_never_shown():
    from gateway.webrtc_gateway import CUT_OFF_FRAMES

    # a line nobody saw goes whole, and the engine resumes the idle motion it held without a render
    for shown, before, spoken, after in ((1, 0, 40, 0), (1, 0, 30, 8), (1, 0, 4, 0), (1, 0, 4, 20), (1, 0, 0, 0),
                                         (0, 3, 21, 0), (0, 0, 21, 0)):
        hub = _studio_hub(spoken, silent_first=before, silent_last=after)
        hub._last_broadcast_was_speaking = bool(shown)
        hub._pending_tail_frames = 5
        hub._tail_speaking = True
        rgb = [f.rgb for f in hub.frame_q]
        hub.silence_audio_queues()
        total = before + spoken + after
        n = min(CUT_OFF_FRAMES, total) if shown else before
        assert [f.rgb is r for f, r in zip(hub.frame_q, rgb)] == [True] * n and len(hub.frame_q) == n
        assert not any(f.is_speaking or f.pcm44 or np.any(f.pcm48_pkts) for f in hub.frame_q)
        assert hub._unshown == total - n + 5
        assert not hub._trans_pending_barge and hub._pending_tail_frames == 0
        hub._encode_pool.shutdown()


def test_frames_in_flight_across_an_interruption_are_reported_once(monkeypatch):
    import struct
    from gateway.webrtc_gateway import CUT_OFF_FRAMES, PCM44_SAMPLES_PER_FRAME

    monkeypatch.delenv("SPARKLIVE_LEGACY_HANDOFF", raising=False)

    # voiced in flight, and a silent return in flight behind a dropped line
    async def run(voiced, queued, lost, seen=False):
        hub = _studio_hub(queued)
        hub._last_broadcast_was_speaking = seen
        hub._idle_low_water = lambda: 24
        hub.video_subscribers[1] = []
        hub.last_jpeg = b"ready"
        hub.force_speech_pulls = 1
        urls, done = [], asyncio.Event()
        rgb = np.zeros((24, VIDEO_H, VIDEO_W, 3), np.uint8).tobytes()
        pcm = b"\0" * (48 * PCM44_SAMPLES_PER_FRAME) if voiced else b""

        class Response:
            status = 200
            headers = {"x-sparklive-chunk-frames": "24"}

            def __init__(self):
                self.content = self

            async def readexactly(self, n):
                return struct.pack("<4sIII", b"SAL1", int(voiced), len(rgb), len(pcm))

            async def read(self):
                return rgb + pcm

            def release(self):
                pass

        class Session:
            async def get(self, url):
                urls.append(url)
                if len(urls) == 1:
                    hub.silence_audio_queues()
                    return Response()
                if len(urls) == 3:
                    done.set()
                    await asyncio.Future()
                return type("Busy", (), {"status": 503, "release": lambda s: None})()

        hub._http = Session()
        task = asyncio.create_task(hub._pull_loop())
        try:
            await asyncio.wait_for(done.wait(), 4)
            assert "dropped=" not in urls[0]
            assert f"&dropped={lost}" in urls[1]
            assert "dropped=" not in urls[2]
            assert len(hub.frame_q) == (CUT_OFF_FRAMES if seen else 0)
            assert not any(f.is_speaking or f.pcm44 for f in hub.frame_q)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(run(True, 0, 24))
    asyncio.run(run(True, 30, 54))
    asyncio.run(run(False, 30, 54))
    # Of a line she was seen to say, a few pictures play on without the voice, wherever they were.
    for queued in (0, 4, 30):
        asyncio.run(run(True, queued, queued + 24 - CUT_OFF_FRAMES, seen=True))


def test_still_tail_retains_reference_and_never_skips_motion_audio_or_a_cut():
    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub.has_live_rgb = True
    hub._keep_motion_window = True
    hub.last_rgb = _solid_rgb(100, 100, 100)
    zero = np.zeros(OPUS_SAMPLES_PER_PKT, np.int16)

    def frame():
        return PreparedFrame(hub.last_rgb.copy(), b"", b"", (zero, zero), False)

    for flag in ("speech", "audio", "blink", "cut", "missing", "overlay"):
        hub.frame_q.clear()
        a = frame()
        hub.frame_q.extend([frame(), a, frame()])
        if flag == "speech":
            a.is_speaking = True
        elif flag == "audio":
            a.pcm44 = b"\x01\x00"
        elif flag == "blink":
            a.rgb[192:204, 192:224] = 0
        elif flag == "cut":
            a.transition_ms = 160
        elif flag == "overlay":
            a.clear_overlay_on_show = True
        else:
            a.rgb = None
        assert hub._retire_still_tail() == 0
        assert len(hub.frame_q) == 3

    hub.frame_q.clear()
    tail = frame()
    hub.frame_q.extend([frame(), frame(), tail])
    assert hub._retire_still_tail() == 2
    assert len(hub.frame_q) == 1 and hub.frame_q[0] is tail
    assert hub._retire_still_tail() == 0


def test_pacing_spaces_video_fragments_with_a_per_picture_deadline(monkeypatch):
    import struct
    from types import SimpleNamespace
    from gateway import webrtc_gateway as gateway

    data, waits = [], []

    async def emit(packet):
        data.append(packet)

    async def wait(duration):
        waits.append((len(data), duration))
        clock[0] += .006  # busy loop, never build a pacing backlog

    transport = SimpleNamespace(_send_rtp=emit)
    monkeypatch.setattr(gateway.asyncio, 'sleep', wait)
    clock = [0.]
    monkeypatch.setattr(gateway, '_media_time', lambda: clock[0])
    gateway._pace_video_bursts(SimpleNamespace(transport=transport, _ssrc=36))
    packets = [struct.pack('!BBHII', 128, pt, i, ts, src)
               for pt, ts, src, n in [(97, 1, 36, 10), (111, 48, 11, 15),
                                      (200, 1, 36, 5), (97, 1, 36, 1), (97, 2, 36, 10)]
               for i in range(n)]

    async def run():
        for packet in packets:
            await transport._send_rtp(packet)
    asyncio.run(run())
    assert data == packets
    assert waits == [(n, .001) for n in (1, 2, 3, 4, 32, 33, 34, 35)]



def test_packets_are_stamped_with_the_clock_her_pictures_are_paced_by(monkeypatch):
    """The system's clock ran fast in a VM, and the browser asked for ever less picture quality."""
    from types import SimpleNamespace
    from gateway import webrtc_gateway as gateway

    now = [100.0]
    monkeypatch.setattr(gateway, "_media_time", lambda: now[0])
    clock = SimpleNamespace(current_datetime=object(), current_ntp_time=lambda: (7 << 32) + round(now[0] * 1.01 * (1 << 32)))
    library = SimpleNamespace(clock=clock)
    gateway._stamp_packets_evenly(library)
    first = library.clock.current_ntp_time()
    now[0] += 40.0
    assert first == clock.current_ntp_time() - round(40.4 * (1 << 32))
    assert library.clock.current_ntp_time() - first == 40 << 32
    assert library.clock.current_datetime is clock.current_datetime


def test_a_browser_is_told_the_true_time_its_report_was_held(monkeypatch):
    from types import SimpleNamespace
    from gateway import webrtc_gateway as gateway

    monkeypatch.setattr(gateway, "_media_time", lambda: 7.0)
    other, library = object(), SimpleNamespace(time=time)
    gateway._answer_in_real_time(library)
    assert library.time.monotonic() == 7.0 and library.time.sleep is time.sleep
    assert time.monotonic() != 7.0  # the rest of the program keeps its clock
    changed = SimpleNamespace(time=other)
    gateway._answer_in_real_time(changed)
    assert changed.time is other  # a version that keeps time some other way is left alone


def test_a_voice_over_starts_on_the_pictures_already_queued():
    zero, voice = np.zeros(960, np.int16), np.ones(960, np.int16)

    def pairs(names, sound=False):
        return [PreparedFrame(None, n.encode(), b"\x01\x00" if sound else b"", ((voice, voice) if sound else (zero, zero)), sound)
                for n in names]

    def queued(hub):
        return "".join(f.jpeg.decode() + ("!" if f.is_speaking else "") for f in hub.frame_q)

    hub = GlitterMediaHub("http://127.0.0.1:1")
    hub.note_engine_chunk_frames(32, live_world=True)
    hub._enqueue(pairs("abcde"))
    assert hub._spare_idle() == 5 and hub._trim_speech_queue() == 0
    hub._enqueue(pairs(["", ""], True))  # sound alone
    hub._enqueue(pairs("fg", True))  # sound with its own pictures
    assert queued(hub) == "a!b!c!d!efg"
    assert hub._voice_ahead() == 4 and hub._spare_idle() == 3
    assert all(bool(f.pcm44) == f.is_speaking == bool(f.pcm48_pkts[0].any()) for f in hub.frame_q)
    # The voice can outrun the pictures. New ones go under it, not after it.
    hub._enqueue(pairs([""] * 5, True))
    assert queued(hub) == "a!b!c!d!e!f!g!!!"
    hub._enqueue(pairs("hi")[:1])
    assert queued(hub) == "a!b!c!d!e!f!g!h!!"
    # An interruption takes back the voice and leaves the pictures.
    hub.silence_audio_queues()
    assert queued(hub) == "abcdefgh" and not hub._trans_pending_barge
    # A face speaks its own frames.
    hub.note_engine_chunk_frames(24, live_world=False)
    hub._enqueue(pairs("i", True))
    assert queued(hub) == "abcdefghi!"


def test_she_comes_to_rest_when_her_pictures_run_out_and_no_line_waits_for_that():
    from gateway.webrtc_gateway import PreparedFrame, _SILENCE

    def pictures(values, speaking=False):
        return [PreparedFrame(np.full((4, 4, 3), v, np.uint8), b"", b"v" * speaking, (_SILENCE, _SILENCE), speaking)
                for v in values]

    def shown(hub, ticks):
        return [int(pair.rgb[0, 0, 0]) for pair in (hub._next_pair() for _ in range(ticks)) if pair]

    # The next block is late. She slows down over her last pictures, and does not stop dead behind them.
    hub = _studio_hub(0, silent_first=0)
    hub.frame_q.extend(pictures(range(0, 100, 10)))
    late = shown(hub, 14)
    assert late[:5] == [0, 10, 20, 30, 40] and 80 < late[-1] <= 90 and len(set(late)) == 14
    steps = np.diff(late)
    assert steps.max() == 10 and all(a >= b - 1 for a, b in zip(steps, steps[1:]))
    # It arrives, and she goes on as softly, past each picture of it.
    hub.frame_q.extend(pictures(range(100, 220, 5)))
    steps = np.diff([late[-1], *shown(hub, 12)])
    assert steps.min() > 0 and steps.max() <= 10 and steps[0] < 5

    # A line that is ready is never waited for, whether it was held back until its turn or not.
    for held in (False, True):
        hub = _studio_hub(0, silent_first=0)
        hub.frame_q.extend(pictures(range(0, 100, 10)) + pictures([200], speaking=True))
        if held:
            hub.hold_voice()
        before = shown(hub, 10)
        assert (before == list(range(0, 100, 10))) is not held and max(before) <= 90
        hub.release_voice()
        assert hub._next_pair().is_speaking

    # Another picture altogether is not held up with the line, which would come late by as much.
    hub = _studio_hub(0, silent_first=0)
    hub.hold_voice()
    hub.frame_q.extend(pictures([50, 60]) + pictures([200], speaking=True))
    hub.frame_q[0].transition_ms = 160
    assert shown(hub, 1) == [50]
    hub.flush_media_queues()
    assert hub._still is None  # nothing of whoever comes next is mixed with it


def test_a_painted_place_slows_down_rather_than_stopping_while_she_talks_over_it():
    # Painting and speaking together need more than the GPU has, so the pictures come late.
    from gateway.webrtc_gateway import PreparedFrame, _SILENCE

    def play(pictures, voiced, cut_at=None):
        hub = GlitterMediaHub("http://127.0.0.1:1")
        hub._live_world_mode = True
        hub._enqueue([PreparedFrame(np.full((4, 4, 3), 2 * i, np.uint8), b"", b"", (_SILENCE, _SILENCE), False,
                                    transition_ms=320 * (i == cut_at), new_scene=not i) for i in range(pictures)])
        hub._enqueue([PreparedFrame(None, b"", bytes([i]), (_SILENCE, _SILENCE), True) for i in range(voiced)])
        shown, voice = [], []
        while hub.frame_q:
            pair = hub.frame_q.popleft()
            hub._pace_place(pair)
            voice.append(pair.pcm44)
            if pair.rgb is not None:
                shown.append((int(pair.rgb[0, 0, 0]), pair.transition_ms))
        assert b"".join(voice) == bytes(range(voiced))  # the voice keeps its own time
        hub._encode_pool.shutdown()
        return shown

    plenty = play(120, 0)
    assert [p for p, _ in plenty[:50]] == [2 * i for i in range(50)]
    few = [p for p, _ in play(30, 60)]
    assert len(few) >= 45 and few[-1] == 58  # far longer, and every picture is reached
    steps = np.diff(few)
    assert steps.min() >= 0 and steps.max() <= 2
    assert not any(a == b == c for a, b, c in zip(few, few[1:], few[2:]))
    cut = play(20, 40, cut_at=8)
    assert [m for _, m in cut].count(320) == 1
    assert next(p for p, m in cut if m) == 16  # shown whole, never mixed with what was there before
