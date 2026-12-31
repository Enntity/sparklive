# SPDX-License-Identifier: Apache-2.0
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from bridge.call_session import VoiceCallBridge
from gateway.echo import PlaybackEchoGuard


def signal(seed, count):
    # Independent band-limited sources, including a secondary acoustic path.
    noise = np.random.default_rng(seed).normal(size=count)
    return np.convolve(noise, np.hanning(10), 'same') * 2100


def pcm(samples):
    return np.clip(samples, -32768, 32767).astype('<i2').tobytes()


@pytest.mark.parametrize('delay_ms', [65, 181, 458])
def test_echo_tail_and_real_interruptions(delay_ms, monkeypatch):
    monkeypatch.setenv('SPARKLIVE_BARGE_IN_RMS_RATIO', '2')
    guard = PlaybackEchoGuard()
    hub = SimpleNamespace(echo_guard=guard, speaking_hint=True)
    bridge = VoiceCallBridge('http://127.0.0.1:1', hub=hub, initial_config={
        'kind': 'echo', 'turn_detector': 'hybrid_vad',
    })
    assert bridge.fast_vad.barge_in_rms_ratio == 2
    observed = []

    async def collect(events):
        observed.extend((i, e.kind) for e in events)

    bridge._handle_turn_events = collect
    n = 640 * 100
    far = signal(1, n)
    far[75 * 640:] = 0
    reference = np.interp(np.arange(1764 * 100) * 16000 / 44100, np.arange(n), far)
    first_path = np.roll(far, 16 * delay_ms + 1)
    leak = .38 * first_path + .12 * np.roll(first_path, 131) + signal(2, n) * .025
    near = signal(3, n)
    leak[30 * 640:45 * 640] += near[30 * 640:45 * 640]

    async def feed():
        nonlocal i
        for i in range(100):
            hub.speaking_hint = i < 75
            guard.playback(pcm(reference[i*1764:(i+1)*1764]) if hub.speaking_hint else b'')
            chunk = pcm(leak[i*640:(i+1)*640])
            # Split even across sample boundaries, as transports buffer differently.
            for part in [chunk[:341], chunk[341:]]:
                await bridge.ingest_mic_pcm16k(part)

    i = 0
    asyncio.run(feed())
    starts = [tick for tick, event in observed if event == 'speech_start']
    assert len(starts) == 1 and 30 <= starts[0] <= 35, observed
    assert guard.rejected_frames > 85
    assert any(event == 'turn_end' for _, event in observed)


def test_unmatched_speech_and_disconnect_preserve_call_boundaries():
    guard = PlaybackEchoGuard()
    clip = pcm(signal(4, 1764))
    mic = pcm(signal(5, 320))
    assert guard.filter(mic[:124]) == mic[:124]
    guard.playback(clip)
    assert guard.filter(mic) == mic
    assert guard.filter(mic[:124]) == b''
    guard.reset()
    assert guard.filter(mic) == mic
    assert not guard._reference.any() and not guard._mic.any()


def test_early_voice_chunk_suppresses_long_delay_echo():
    guard = PlaybackEchoGuard()
    n_frames = 24  # one full 960 ms 0x04 early-voice block
    far = signal(9, 640 * n_frames)
    ref44 = np.interp(np.arange(1764 * n_frames) * 16000 / 44100, np.arange(far.size), far)
    guard.playback_chunk(pcm(ref44))
    # Simulate delayed speaker echo arriving after early voice left the gateway.
    leak = pcm(0.42 * far)
    filtered = guard.filter(leak)
    assert guard.rejected_frames >= n_frames * 2 - 4
    assert filtered != leak


def test_owner_check_precedes_audio_filter():
    class UnexpectedAudio:
        def filter(self, data):
            pytest.fail('untrusted audio reached owner microphone state')

    bridge = VoiceCallBridge('http://127.0.0.1:1', hub=SimpleNamespace(echo_guard=UnexpectedAudio()))
    bridge._call_owner = object()
    bridge.adapter = SimpleNamespace(on_job=True)
    asyncio.run(bridge.ingest_mic_pcm16k(bytes(640)))


def test_a_caller_who_starts_before_a_line_is_heard_is_not_talking_over_it(monkeypatch):
    now = [50.0]
    monkeypatch.setattr("bridge.call_session.time.monotonic", lambda: now[0])
    hub = SimpleNamespace(speaking_hint=True, _last_broadcast_was_speaking=False)
    bridge = VoiceCallBridge('http://127.0.0.1:1', hub=hub)
    assert bridge._is_assistant_playing() and not bridge._is_assistant_audible()
    hub._last_broadcast_was_speaking = True
    assert bridge._is_assistant_audible()
    hub._last_broadcast_was_speaking = False
    now[0] += 0.3  # still in the caller's speakers
    assert bridge._is_assistant_audible()
    now[0] += 0.5
    assert not bridge._is_assistant_audible()


@pytest.mark.parametrize("playing", [False, True])
def test_first_word_before_sustained_interruption(playing):
    from bridge.turn_engine import HybridFastVAD

    vad = HybridFastVAD(adaptive_floor=False)
    first = pcm(np.full(320, 1300))
    quiet = bytes(640)
    rest = pcm(np.full(320, 2300))
    # A short "June", then a pause, then "just texted".
    intro = [first] * 6 + [quiet] * 12 if playing else [quiet] * 18
    onset = 7 if playing else 4  # six frames of June count towards the thirteen
    frames = intro + [rest] * onset + [quiet] * 26
    events = [(i, e) for i, frame in enumerate(frames) for e in vad.push_pcm(frame, playing=playing)]
    assert [i for i, e in events if e.kind == 'speech_start'] == [len(intro) + onset - 1]
    audio = next(e.pcm_bytes for _, e in events if e.kind == 'turn_end')
    assert audio == b''.join(frames if playing else frames[8:])
