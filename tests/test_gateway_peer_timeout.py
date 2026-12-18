# SPDX-License-Identifier: Apache-2.0
import asyncio
import os

os.environ.setdefault("SPARKLIVE_ENABLE_WEBRTC", "0")

from gateway.webrtc_gateway import (  # noqa: E402
    PEER_CONNECT_TIMEOUT_S,
    _peer_watchdogs,
    close_if_never_connected,
    watch_peer_connects,
)


class _Peer:
    def __init__(self, connection: str, ice: str = "checking"):
        self.connectionState = connection
        self.iceConnectionState = ice


def _recorder():
    reasons: list[str] = []

    async def cleanup(reason: str):
        reasons.append(reason)

    return reasons, cleanup


def test_default_timeout_is_thirty_seconds():
    assert PEER_CONNECT_TIMEOUT_S == 30.0


def test_closes_a_peer_that_never_connected():
    reasons, cleanup = _recorder()
    closed = asyncio.run(close_if_never_connected(_Peer("connecting"), cleanup, timeout_s=0.01))
    assert closed is True
    assert reasons == ["never connected within 0.01s (conn=connecting, ice=checking)"]


def test_leaves_a_connected_peer_alone():
    reasons, cleanup = _recorder()
    closed = asyncio.run(close_if_never_connected(_Peer("connected", "completed"), cleanup, timeout_s=0.01))
    assert closed is False
    assert reasons == []


def test_a_peer_that_connects_before_the_timeout_is_kept():
    reasons, cleanup = _recorder()
    peer = _Peer("new", "new")

    async def scenario():
        task = watch_peer_connects(peer, cleanup, timeout_s=0.05)
        await asyncio.sleep(0.01)
        peer.connectionState = "connected"
        return await task

    assert asyncio.run(scenario()) is False
    assert reasons == []


def test_watchdogs_are_held_until_they_finish():
    reasons, cleanup = _recorder()

    async def scenario():
        task = watch_peer_connects(_Peer("new", "new"), cleanup, timeout_s=0.01)
        assert task in _peer_watchdogs
        await task
        await asyncio.sleep(0)
        return task

    task = asyncio.run(scenario())
    assert task not in _peer_watchdogs
    assert len(reasons) == 1
