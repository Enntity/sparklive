# SPDX-License-Identifier: Apache-2.0
"""What a caller's browser gets first. Apart from the tests that need the video library as it is, which turn it off."""
import asyncio
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("aiortc")
from gateway import webrtc_gateway as gateway  # noqa: E402

pytestmark = pytest.mark.skipif(not gateway.ENABLE_WEBRTC, reason="another test turned WebRTC off")


def test_her_first_still_has_the_size_of_the_pictures_after_it():
    """Another size starts the encoder over, and the call stood still for a third of a second."""
    hub = SimpleNamespace(video_subscribers={}, _pull_wake=asyncio.Event(), _detail=True, has_live_rgb=True,
                          last_rgb=np.zeros((512, 512, 3), dtype=np.uint8))

    async def widths():
        track = gateway.GlitterVideoTrack(hub)
        still = await track.recv()
        track.q.append(np.zeros((1024, 1024, 3), dtype=np.uint8))
        return still.width, (await track.recv()).width

    assert asyncio.run(widths()) == (1024, 1024)


def test_a_call_opens_on_a_live_picture_not_on_the_last_one_of_the_call_before():
    async def opens():
        hub = gateway.GlitterMediaHub("http://127.0.0.1:1")
        hub.last_rgb = np.full((512, 512, 3), 9, np.uint8)
        before = gateway.GlitterVideoTrack(hub)
        hub.has_live_rgb = True
        before.stop()
        track = gateway.GlitterVideoTrack(hub)
        loop = asyncio.create_task(hub._broadcast_loop())
        first = asyncio.create_task(track.recv())
        try:
            await asyncio.sleep(.2)
            assert not first.done() and not track.q
            zero = np.zeros(gateway.OPUS_SAMPLES_PER_PKT, np.int16)
            hub.frame_q.append(gateway.PreparedFrame(np.full((512, 512, 3), 200, np.uint8), b"", b"", (zero, zero), False))
            assert (await asyncio.wait_for(first, 1)).to_ndarray(format="rgb24")[0, 0, 0] > 190
        finally:
            loop.cancel()
            await asyncio.gather(loop, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(opens())


def test_a_direct_connection_that_never_comes_about_holds_nobody_up():
    """The page goes on over a socket after 1.2 s. Her picture stood still for the ten seconds until the peer was given up."""
    async def seen():
        hub, sent = gateway.GlitterMediaHub("http://127.0.0.1:1"), []

        class Page:
            closed = False

            async def send_bytes(self, pair):
                sent.append(pair)

        hub.register_ws_client(Page(), gateway.SRC_SR, True).ahead = True
        picture, sound = gateway.GlitterVideoTrack(hub), gateway.GlitterAudioTrack(hub)
        hub._webrtc_av_pairs[1] = picture.q, sound.q
        zero = np.zeros(gateway.OPUS_SAMPLES_PER_PKT, np.int16)
        hub.frame_q.extend(gateway.PreparedFrame(np.full((8, 8, 3), i, np.uint8), b"jpeg", b"", (zero, zero), False) for i in range(40))
        loop = asyncio.create_task(hub._broadcast_loop())
        await asyncio.sleep(1)
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)
        hub._encode_pool.shutdown()
        return len(sent)

    assert asyncio.run(seen()) >= 22


def test_a_picture_laid_over_her_is_seen_before_she_is():
    async def seen():
        hub = gateway.GlitterMediaHub("http://127.0.0.1:1")
        hub._has_overlay_media = lambda: True
        hub.compose_output_tick = lambda rgb, *rest, **_: (np.full((512, 512, 3), 90, np.uint8), b"", *rest[1:4])
        track = gateway.GlitterVideoTrack(hub)
        loop = asyncio.create_task(hub._broadcast_loop())
        try:
            assert (await asyncio.wait_for(track.recv(), 2)).to_ndarray(format="rgb24")[0, 0, 0] > 80
        finally:
            loop.cancel()
            await asyncio.gather(loop, return_exceptions=True)
            hub._encode_pool.shutdown()

    asyncio.run(seen())


def test_a_call_repeats_what_it_showed_last_not_what_comes_next():
    """The next picture may still have to be drawn into a change of scene. Home flashed up in the middle of the blur."""
    async def shown():
        hub = SimpleNamespace(video_subscribers={}, _pull_wake=asyncio.Event(), _detail=False, has_live_rgb=True,
                              last_rgb=np.full((512, 512, 3), 200, np.uint8))
        track = gateway.GlitterVideoTrack(hub)
        track.q.append(np.full((512, 512, 3), 90, np.uint8))
        return [(await track.recv()).to_ndarray(format="rgb24")[0, 0, 0] for _ in range(2)]

    assert all(abs(int(level) - 90) < 4 for level in asyncio.run(shown()))


def test_a_change_of_scene_goes_on_while_one_of_its_pictures_is_late(monkeypatch):
    """A thread can take a second to wake on a virtual machine. She stood still for as long, and then jumped."""
    asked = []

    def draws(old, new, jpg, t, drifts):
        asked.append(t)
        if len(asked) == 3:
            time.sleep(.5)
        return np.full((512, 512, 3), 20 + int(100 * t), np.uint8), b"drawn"

    async def shown():
        hub = gateway.GlitterMediaHub("http://127.0.0.1:1")
        old, new = (np.full((512, 512, 3), level, np.uint8) for level in (10, 200))
        hub.last_rgb, hub.last_jpeg, hub.has_live_rgb, hub.has_live_frame = old, b"old", True, True
        zero = np.zeros(gateway.OPUS_SAMPLES_PER_PKT, np.int16)
        hub.frame_q.extend(gateway.PreparedFrame(new, b"", b"", (zero, zero), False, new_scene=True,
                                                 transition_ms=0 if i else 1000) for i in range(60))
        pictures, sound = hub.video_subscribers[1], hub.audio_subscribers[1] = deque(), deque()
        loop = asyncio.create_task(hub._broadcast_loop())
        try:
            await asyncio.sleep(.6)
            halfway = [int(p[0, 0, 0]) for p in pictures], len(sound)
            await asyncio.sleep(.7)
            return *halfway, int(pictures[-1][0, 0, 0])
        finally:
            loop.cancel()
            await asyncio.gather(loop, return_exceptions=True)
            hub._encode_pool.shutdown()

    monkeypatch.setattr(gateway, "change_over", draws)
    levels, sounds, last = asyncio.run(shown())
    assert len(levels) >= 13 and sounds == 2 * len(levels)
    assert max(levels) < 120 and levels == sorted(levels) and len(set(levels)) >= 9
    assert last == 200
