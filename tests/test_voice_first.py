# SPDX-License-Identifier: Apache-2.0
"""Her voice never waits for a picture. A block's sound is there some 300 ms before its pictures, and they can be late."""
import asyncio
from collections import deque

import numpy as np
import pytest

pytest.importorskip("aiohttp")
from gateway.voice_first import VoiceFirst  # noqa: E402
from gateway.webrtc_gateway import OPUS_SAMPLES_PER_PKT, PCM44_SAMPLES_PER_FRAME, GlitterMediaHub, PreparedFrame  # noqa: E402


def spoken(first, count, picture=True):
    out = []
    for n in range(first, first + count):
        sound = np.full(OPUS_SAMPLES_PER_PKT, n, np.int16)
        out.append(PreparedFrame(np.full((8, 8, 3), n, np.uint8) if picture else None, b"", sound.tobytes(), (sound, sound), True))
    return out


def on_from(block):
    voice = VoiceFirst()
    voice.arrived(block, [])
    return voice


def names(pairs):
    return [int(p.pcm48_pkts[0][0]) for p in pairs]


def test_what_was_said_before_its_pictures_came_is_left_out_of_them():
    voice = on_from(4)
    voice.came(5, spoken(10, 6, False))
    assert names([voice.next(), voice.next()]) == [10, 11]
    assert names(voice.arrived(5, spoken(10, 1))) == []  # a block comes in parts
    assert names(voice.arrived(5, spoken(11, 3))) == [12, 13]
    assert names([voice.next()]) == [14]  # its last part is late too
    assert names(voice.arrived(5, spoken(14, 2))) == [15]
    assert voice.next() is None


def test_blocks_follow_each_other():
    voice = on_from(4)
    voice.came(5, spoken(10, 2, False))
    voice.came(6, spoken(12, 2, False))  # while the pictures of 5 are still being sent
    assert names(voice.arrived(5, spoken(10, 2))) == [10, 11]
    assert names([voice.next()]) == [12]
    assert names(voice.arrived(6, spoken(12, 2))) == [13]


def test_a_line_that_was_cut_leaves_nothing_behind():
    voice = on_from(4)
    voice.came(5, spoken(10, 4, False))
    voice.next()
    voice.clear()
    voice.came(5, spoken(10, 4, False))  # was on its way
    assert voice.next() is None
    assert names(voice.arrived(7, spoken(30, 3))) == [30, 31, 32]  # the opening of the next line comes with its pictures
    assert voice.next() is None


def test_a_change_of_scene_on_a_late_picture_is_not_lost():
    voice = on_from(4)
    voice.came(5, spoken(10, 4, False))
    voice.next()
    first, rest = spoken(10, 1), spoken(11, 3)
    first[0].transition_ms, first[0].new_scene = 400, True
    assert voice.arrived(5, first) == []
    kept = voice.arrived(5, rest)
    assert names(kept) == [11, 12, 13] and kept[0].transition_ms == 400 and kept[0].new_scene
    assert not kept[1].transition_ms


def pictures(pairs):
    return [int(p.rgb[0, 0, 0]) for p in pairs]


def test_she_catches_up_with_her_voice_without_a_jump():
    voice = on_from(4)
    voice.came(5, spoken(10, 9, False))
    for _ in range(3):
        voice.next()
    pairs = voice.arrived(5, spoken(10, 1)) + voice.arrived(5, spoken(11, 4)) + voice.arrived(5, spoken(15, 4))
    assert names(pairs) == list(range(13, 19))
    assert pictures(pairs) == [11, 13, 15, 16, 17, 18]
    voice.came(6, spoken(20, 4, False))
    for _ in range(4):
        voice.next()
    assert voice.arrived(6, spoken(20, 4)) == []  # said to its end before it could be seen
    assert pictures(voice.arrived(0, spoken(30, 5))) == [21, 23, 31, 33, 34]  # the silence after it


def test_another_scene_does_not_begin_with_pictures_of_the_last():
    voice = on_from(4)
    voice.came(5, spoken(10, 2, False))
    voice.next(), voice.next()
    voice.arrived(5, spoken(10, 2))
    there = spoken(30, 2)
    there[0].transition_ms = 400
    assert pictures(voice.arrived(0, there)) == [30, 31]


def test_late_pictures_leave_no_hole_in_her_voice():
    async def call():
        hub = GlitterMediaHub("http://127.0.0.1:1")
        heard, seen = deque(), deque()
        hub.audio_subscribers[1], hub.video_subscribers[1] = heard, seen
        hub.has_live_rgb = hub.speaking_hint = True
        hub._enqueue(spoken(1, 3), 8)
        loop = asyncio.create_task(hub._broadcast_loop())
        try:
            sound = np.repeat(np.arange(4, 12, dtype=np.int16), PCM44_SAMPLES_PER_FRAME)
            hub.voice_came(9, sound)
            await asyncio.sleep(.24)  # three pictures are 120 ms
            batch = spoken(4, 8)
            hub._enqueue(batch, 9)
            await asyncio.sleep(.3)
        finally:
            loop.cancel()
            await asyncio.gather(loop, return_exceptions=True)
            hub._encode_pool.shutdown()
        return [int(np.median(p)) for p in heard][::2], [int(p[0, 0, 0]) for p in seen]

    heard, seen = asyncio.run(call())
    line = heard[heard.index(1):heard.index(1) + 11]
    assert line == list(range(1, 12))  # all of it, once
    shown = seen[heard.index(1):heard.index(1) + 11]
    held = shown.count(3) - 1
    assert 2 <= held <= 5 and shown[-1] == 11 and max(b - a for a, b in zip(shown, shown[1:])) == 2  # and she is with it again


def test_a_line_starts_with_its_picture_and_waits_for_its_turn():
    hub = GlitterMediaHub("http://127.0.0.1:1")
    try:
        hub._enqueue([], 2)
        hub.voice_came(3, np.ones(PCM44_SAMPLES_PER_FRAME, np.int16))
        assert hub._voice_alone() is None  # nobody speaks yet
        hub.speaking_hint = hub._voice_held = True
        assert hub._voice_alone() is None
        hub._voice_held = False
        hub.frame_q.extend(spoken(1, 1))
        assert hub._voice_alone() is None  # there is one with a picture
        hub.frame_q.clear()
        assert hub._voice_alone().is_speaking and hub.voice_alone_frames_total == 1
        hub.voice_came(4, np.ones(PCM44_SAMPLES_PER_FRAME, np.int16))
        hub.silence_audio_queues()
        hub.speaking_hint = True
        assert hub._voice_alone() is None  # cut
    finally:
        hub._encode_pool.shutdown()
