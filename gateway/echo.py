# SPDX-License-Identifier: Apache-2.0
"""Reject delayed loudspeaker copies before turn detection, including playback tails."""

import time

import numpy as np


# Compare at 8 kHz, keeping the original 16 kHz caller frames for speech recognition.
_FRAME = 160  # 20 ms
_BYTES = _FRAME * 2 * 2
_SILENCE = bytes(_BYTES)
_POSITIONS = np.arange(2 * _FRAME) * (44100 / 8000)
_SOURCE = np.arange(1764)


class PlaybackEchoGuard:
    """A short, in-memory correlation check in addition to device echo cancellation.

    Search recent *sent* audio, never queued or speculative speech. Browser
    buffering, the room and network delay vary, and playback may already have
    ended on the server when the last syllable comes back. Do not wait for
    future mic samples or use the avatar's speaking flag as a mute switch.
    """

    def __init__(self):
        self._reference = np.zeros(20000, dtype=np.float32)  # 2.5 s @ 8 kHz (covers early 0x04 voice + room/tunnel delay)
        self._mic = np.zeros(3 * _FRAME, dtype=np.float32)
        self._pending = bytearray()
        self.rejected_frames = 0
        self._until = 0.0

    def reset(self):
        self._reference.fill(0)
        self._mic.fill(0)
        self._pending.clear()
        self._until = 0.0

    def playback(self, pcm44: bytes):
        """One post-mix gateway tick, 40 ms at 44.1 kHz or empty for silence."""
        ref = self._reference
        ref[:-2 * _FRAME] = ref[2 * _FRAME:]
        tail = ref[-2 * _FRAME:]
        if len(pcm44) == 3528:
            tail[:] = np.interp(_POSITIONS, _SOURCE, np.frombuffer(pcm44, '<i2'))
        else:
            tail.fill(0)
        if np.any(tail):
            self._until = time.monotonic() + 2.0

    def playback_chunk(self, pcm44: bytes):
        """Feed a multi-frame early-voice PCM block (3528 bytes per 40 ms frame) as soon as it leaves the gateway."""
        for off in range(0, len(pcm44) - 3527, 3528):
            self.playback(pcm44[off : off + 3528])

    def filter(self, pcm16: bytes) -> bytes:
        if time.monotonic() > self._until:
            if self._until:
                pcm16 = bytes(self._pending) + pcm16
                self.reset()
            return pcm16
        self._pending.extend(pcm16)
        result = bytearray()
        while len(self._pending) >= _BYTES:
            frame = bytes(self._pending[:_BYTES])
            del self._pending[:_BYTES]
            if self._matches(frame):
                self.rejected_frames += 1
                result.extend(_SILENCE)
            else:
                result.extend(frame)
        return bytes(result)

    def _matches(self, frame: bytes) -> bool:
        mic = self._mic
        mic[:-_FRAME] = mic[_FRAME:]
        samples = np.frombuffer(frame, '<i2').astype(np.float32)
        mic[-_FRAME:] = (samples[::2] + samples[1::2]) * .5
        if np.dot(samples, samples) < samples.size * 180**2:
            return False
        # Pre-emphasis reduces false matches on unrelated, similarly pitched vowels.
        x = mic[1:] - .86 * mic[:-1]
        ref = self._reference
        y = ref[1:] - .86 * ref[:-1]
        energy = np.empty(len(ref), dtype=np.float64)
        energy[0] = 0
        np.cumsum(y * y, dtype=np.float64, out=energy[1:])
        power = energy[len(x):] - energy[:-len(x)]
        score = np.abs(np.correlate(y, x, 'valid')) / np.sqrt(
            np.maximum(power, len(x) * 20**2) * max(1., float(x @ x))
        )
        i = int(score.argmax())
        if score[i] < .55:
            return False
        # A caller can start talking over an otherwise matching window. Require
        # the newest frame itself to agree before replacing it with silence.
        a = x[-_FRAME:]
        b = y[i + len(x) - _FRAME:i + len(x)]
        return abs(float(a @ b)) > .52 * (float(a @ a) * float(b @ b)) ** .5
