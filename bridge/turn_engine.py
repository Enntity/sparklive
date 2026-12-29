# SPDX-License-Identifier: Apache-2.0
"""Full-duplex turn-detection engine for SparkLive.

Provides two interchangeable turn detectors behind one event stream (`TurnEvent`):
  1. `AtdTurnDetector`: streams 320 ms 16 kHz PCM chunks (5360 samples chunk 0, 5120 thereafter)
     to Glitter's native `POST /v1/turn/step` (Fish Audio Realtime1-Mini-ATD Sparkle) for neural
     barge-in, backchannel rejection, eager end-of-turn drafting, and turn resumption.
  2. `HybridFastVAD`: zero-dependency adaptive RMS VAD with backchannel-tolerant sustained barge-in
     during playback and two-stage end-of-utterance (`eager_end` at ~240 ms silence ->
     `turn_resumed` if speech continues -> `turn_end` at ~520 ms silence), shaving 250-350 ms off
     every turn even without the ATD Sparkle loaded.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import struct
from typing import Any

try:
    import aiohttp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

ATD_SAMPLE_RATE = 16000
ATD_CHUNK_SAMPLES = 5120           # 320 ms at 16 kHz
ATD_OVERHANG_SAMPLES = 240         # 15 ms STFT overhang
ATD_FIRST_CHUNK_SAMPLES = ATD_CHUNK_SAMPLES + ATD_OVERHANG_SAMPLES  # 5360
ATD_CHUNK_BYTES = ATD_CHUNK_SAMPLES * 2
ATD_FIRST_CHUNK_BYTES = ATD_FIRST_CHUNK_SAMPLES * 2

BG_SILENT = "<|background_user_silent|>"
BG_SPEAK = "<|background_user_speak|>"
BG_THIRD_PARTY = "<|background_third_party|>"
EV_TAKEN = "<|user_turn_taken|>"
EV_BACKCHANNEL = "<|user_backchannel|>"
EV_EAGER = "<|user_turn_end_eager|>"
EV_RESUMED = "<|user_turn_resumed|>"
EV_TURN_END = "<|user_turn_end|>"


@dataclass
class TurnEvent:
    """Normalized turn-taking event emitted by either `AtdTurnDetector` or `HybridFastVAD`."""

    kind: str  # "speech_start" | "backchannel" | "eager_end" | "turn_resumed" | "turn_end"
    pcm_bytes: bytes = b""
    source: str = "hybrid_vad"
    same_speech_as_eager: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class HybridFastVAD:
    """Adaptive 16 kHz mono int16 VAD with backchannel-tolerant barge-in and eager end-of-turn.

    - While `playing=False`: fast onset (80 ms) so short utterances are never clipped.
    - While `playing=True`: requires sustained speech (default 200 ms at elevated RMS) to trigger
      barge-in (`speech_start`). Brief acknowledgments ("uh-huh", "yeah", 80-180 ms) emit
      `backchannel` instead of interrupting the avatar.
    - Once in a user turn: fires `eager_end` at `eager_hangover_frames` (default 240 ms) so the
      bridge can speculatively run STT + LLM prefill/drafting, `turn_resumed` if speech restarts
      before commit, and `turn_end` at `commit_hangover_frames` (default 520 ms).
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        rms_threshold: float = 420.0,
        onset_frames: int = 4,
        barge_in_onset_frames: int = 10,
        barge_in_rms_ratio: float = 1.35,
        backchannel_min_frames: int = 3,
        eager_hangover_frames: int = 12,
        commit_hangover_frames: int = 26,
        clause_pause_ms: int = 0,
        unfinished_pause_ms: int = 0,
        resume_onset_frames: int = 2,
        pre_roll_frames: int = 14,
        max_utterance_s: float = 180.0,  # a story may be long. Somebody has to answer a room that is never quiet
        adaptive_floor: bool = True,
        noise_floor_ratio: float = 2.6,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_bytes = int(sample_rate * frame_ms / 1000) * 2
        self.rms_threshold = rms_threshold
        self.onset_frames = max(1, int(onset_frames))
        self.barge_in_onset_frames = max(self.onset_frames, int(barge_in_onset_frames))
        self.barge_in_rms_ratio = max(1.0, float(barge_in_rms_ratio))
        self.backchannel_min_frames = max(1, int(backchannel_min_frames))
        self.eager_hangover_frames = max(1, int(eager_hangover_frames))
        self.commit_hangover_frames = max(self.eager_hangover_frames + 2, int(commit_hangover_frames))
        self.clause_pause_frames = max(0, min(1000, clause_pause_ms)) // frame_ms
        self.unfinished_pause_frames = max(0, min(5000, unfinished_pause_ms)) // frame_ms
        self._waits = False  # this pause is in the middle of a sentence
        self.holding = False  # the caller says so itself: it has more to say, however long it is quiet,
        self.closing = False  # but these are its last lines, and an answer may be thought about
        self.finished = False  # it has said that it is done: no pause has to tell
        self.resume_onset_frames = max(1, int(resume_onset_frames))
        self.max_frames = int(max_utterance_s * 1000 / frame_ms)
        self.adaptive_floor = adaptive_floor
        self.noise_floor_ratio = noise_floor_ratio

        self._residual = bytearray()
        self._lead = max(pre_roll_frames, self.barge_in_onset_frames + 4) - self.onset_frames
        # A short first word and a pause ("Wait, make it a cat") may come before what is taken for
        # speech. An utterance starts with its first sound, and a little before that.
        self._pre_roll: deque[bytes] = deque(maxlen=2000 // frame_ms)
        self._sound_frames = 0  # since the first of the sounds that belong together
        self._still_frames = 0  # since the last of them
        self._recent: deque[bool] = deque(maxlen=600 // frame_ms)
        self._noise_floor: float = 0.0
        self._active = False
        self._eager_pending = False
        self._speech_since_eager = False
        self._speech_run = 0
        self._silence_run = 0
        self._resume_run = 0
        self._barge_in_burst_frames = 0
        self._utt_frames: list[bytes] = []

    @property
    def in_turn(self) -> bool:
        return self._active

    @property
    def eager_pending(self) -> bool:
        return self._eager_pending

    @property
    def between_words(self) -> bool:
        """The caller has not made a sound for a moment. Of one with more to say it takes the end of a sentence."""
        return self._active and self._silence_run * self.frame_ms >= (160 if self.holding and not self.closing else 40)

    @property
    def still_ms(self) -> int:
        """How long the caller has been quiet, outside an utterance."""
        return 0 if self._active else self._still_frames * self.frame_ms

    @property
    def spoken(self) -> int:
        """How long the utterance is, in frames, up to its last sound."""
        return len(self._utt_frames) - self._silence_run if self._active else 0

    def partial_audio(self) -> bytes:
        return b"".join(self._utt_frames) if self._active and not self._eager_pending else b""

    def _ends_after(self) -> int:
        # A pause after a long clause can sound like the end of a request. Let STT and the speculative
        # reply start as usual, but give the caller time to add the question or constraints.
        if self.finished:
            return self.eager_hangover_frames
        spoken = (len(self._utt_frames) - self._silence_run) * self.frame_ms
        return max(self.commit_hangover_frames, self.clause_pause_frames if spoken >= 2200 else 0,
                   self.unfinished_pause_frames if self._waits else 0)

    def wait(self) -> bool:
        """The caller has stopped in the middle of a sentence: this pause may last longer. False without a pause."""
        self._waits = self._eager_pending and self.unfinished_pause_frames > 0
        return self._waits

    def ends_in(self) -> float:
        """How many more seconds of silence end the utterance. 0 while there is no pause."""
        return (self._ends_after() - self._silence_run) * self.frame_ms / 1000 if self._eager_pending else 0.0

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    def sound(self) -> bytes:
        """What was just heard, or the utterance so far."""
        return b"".join(self._utt_frames if self._active else self._from_first_sound())

    def _from_first_sound(self) -> list[bytes]:
        return list(self._pre_roll)[-(self._lead + self._sound_frames):]

    def begin(self) -> None:
        """An utterance starts with the last sounds heard."""
        self._active = True
        self.finished = False
        self._recent.clear()
        self._eager_pending = False
        self._speech_since_eager = False
        self._silence_run = 0
        self._resume_run = 0
        self._barge_in_burst_frames = 0
        self._utt_frames = self._from_first_sound()
        self._sound_frames = 0

    def dismiss(self) -> None:
        """That was no utterance. Listen again, and keep the sound in case it starts one."""
        self._active = self._eager_pending = False
        self._speech_run = 0
        self._pre_roll.clear()
        self._pre_roll.extend(self._utt_frames)
        self._sound_frames, self._still_frames = len(self._utt_frames), 0
        self._utt_frames.clear()

    def reset(self) -> None:
        self._residual.clear()
        self.holding = self.closing = self.finished = False
        self._pre_roll.clear()
        self._recent.clear()
        self._sound_frames = 0
        self._active = False
        self._eager_pending = False
        self._speech_since_eager = False
        self._speech_run = 0
        self._silence_run = 0
        self._resume_run = 0
        self._barge_in_burst_frames = 0
        self._utt_frames.clear()

    @staticmethod
    def _frame_rms(frame: bytes) -> float:
        n = len(frame) // 2
        if n <= 0:
            return 0.0
        samples = struct.unpack(f"<{n}h", frame)
        acc = 0.0
        for s in samples:
            acc += s * s
        return math.sqrt(acc / n)

    def _effective_threshold(self, *, playing: bool) -> float:
        base = self.rms_threshold
        if self.adaptive_floor and self._noise_floor > 0.0:
            base = max(base, self._noise_floor * self.noise_floor_ratio)
        return base * self.barge_in_rms_ratio if playing else base

    def push_pcm(self, pcm_bytes: bytes, *, playing: bool = False) -> list[TurnEvent]:
        """Feed arbitrary-size 16 kHz mono int16 PCM and return normalized `TurnEvent`s."""
        events: list[TurnEvent] = []
        self._residual.extend(pcm_bytes)
        while len(self._residual) >= self.frame_bytes:
            frame = bytes(self._residual[: self.frame_bytes])
            del self._residual[: self.frame_bytes]
            rms = self._frame_rms(frame)
            thresh = self._effective_threshold(playing=playing and not self._active)
            # Keep quiet word endings in a confirmed utterance. Preserve
            # the entry and barge-in thresholds and the adaptive room floor.
            if self._active and self.clause_pause_frames:
                thresh = max(self.rms_threshold * 0.5, self._noise_floor * self.noise_floor_ratio)
            voiced = rms >= thresh

            if not self._active:
                self._pre_roll.append(frame)
                self._recent.append(playing and voiced)
                self._still_frames = 0 if voiced else self._still_frames + 1
                if self._still_frames > self._recent.maxlen:
                    self._sound_frames = 0
                elif voiced or self._sound_frames:
                    self._sound_frames += 1
                if not voiced and not playing and self.adaptive_floor:
                    # Track ambient room noise slowly when clearly quiet. Not during playback, where a
                    # voice too low to interrupt yet would count as noise and raise its own threshold.
                    if self._noise_floor <= 0.0:
                        self._noise_floor = rms
                    else:
                        self._noise_floor = 0.95 * self._noise_floor + 0.05 * rms

                if voiced:
                    self._speech_run += 1
                    if playing:
                        self._barge_in_burst_frames += 1
                    needed = self.barge_in_onset_frames if playing else self.onset_frames
                    # Most speech has gaps between its syllables. Somebody talking over a reply is
                    # heard from one solid stretch, or from a little more in pieces.
                    if self._speech_run >= needed or sum(self._recent) >= needed * 1.3:
                        self.begin()
                        events.append(
                            TurnEvent(
                                kind="speech_start",
                                source="hybrid_vad",
                                meta={"rms": round(rms, 1), "threshold": round(thresh, 1), "playing": playing},
                            )
                        )
                else:
                    if playing and self._barge_in_burst_frames >= self.backchannel_min_frames:
                        events.append(
                            TurnEvent(
                                kind="backchannel",
                                source="hybrid_vad",
                                meta={
                                    "burst_ms": self._barge_in_burst_frames * self.frame_ms,
                                    "playing": True,
                                },
                            )
                        )
                    self._speech_run = 0
                    self._barge_in_burst_frames = 0
            else:
                self._utt_frames.append(frame)
                if voiced:
                    self._silence_run = 0
                    if self._eager_pending:
                        self._resume_run += 1
                        if self._resume_run >= self.resume_onset_frames:
                            self._eager_pending = False
                            self._speech_since_eager = True
                            self._resume_run = 0
                            events.append(
                                TurnEvent(
                                    kind="turn_resumed",
                                    source="hybrid_vad",
                                    meta={"rms": round(rms, 1)},
                                )
                            )
                else:
                    self._resume_run = 0
                    self._silence_run += 1
                    if not (self.holding or self._eager_pending) and self._silence_run >= (
                            min(2, self.eager_hangover_frames) if self.finished else self.eager_hangover_frames):
                        self._silence_run = self.eager_hangover_frames  # one that has just said it is done may still be heard
                        self._eager_pending = True
                        self._waits = False
                        self._speech_since_eager = False
                        events.append(
                            TurnEvent(
                                kind="eager_end",
                                pcm_bytes=b"".join(self._utt_frames),
                                source="hybrid_vad",
                                meta={
                                    "silence_ms": self._silence_run * self.frame_ms,
                                    "utt_ms": len(self._utt_frames) * self.frame_ms,
                                },
                            )
                        )

                if self._silence_run >= self._ends_after() and not self.holding or len(self._utt_frames) >= self.max_frames:
                    raw = b"".join(self._utt_frames)
                    same_as_eager = self._eager_pending and not self._speech_since_eager
                    self._active = False
                    self._eager_pending = False
                    self._speech_since_eager = False
                    self._speech_run = 0
                    self._silence_run = 0
                    self._resume_run = 0
                    self._barge_in_burst_frames = 0
                    self._utt_frames = []
                    self._pre_roll.clear()
                    events.append(
                        TurnEvent(
                            kind="turn_end",
                            pcm_bytes=raw,
                            source="hybrid_vad",
                            same_speech_as_eager=same_as_eager,
                            meta={"utt_bytes": len(raw)},
                        )
                    )
        return events


class AtdTurnDetector:
    """Streaming 320 ms neural turn detector backed by Glitter `POST /v1/turn/step`.

    Automatically handles ATD's exact `5360`-sample chunk-0 overhang followed by `5120`-sample
    320 ms chunks, keeps a pre-roll buffer of raw PCM for Parakeet STT, and translates ATD's
    8-token stream into normalized `TurnEvent`s (`speech_start`, `backchannel`, `eager_end`,
    `turn_resumed`, `turn_end`).
    """

    def __init__(
        self,
        engine_url: str,
        *,
        preroll_chunks: int = 3,
        max_utterance_chunks: int = 64,
        http_timeout_s: float = 1.5,
    ) -> None:
        self.engine_url = engine_url.rstrip("/")
        self.max_utterance_chunks = max_utterance_chunks
        self.http_timeout_s = http_timeout_s
        self._residual = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=max(1, preroll_chunks))
        self._utt_chunks: list[bytes] = []
        self._sent_first_chunk = False
        self._in_turn = False
        self._eager_pending = False
        self._speech_since_eager = False
        self.last_token: str = BG_SILENT
        self.last_step_ms: float = 0.0
        self.consecutive_errors: int = 0

    @property
    def in_turn(self) -> bool:
        return self._in_turn

    @property
    def eager_pending(self) -> bool:
        return self._eager_pending

    def reset_local(self) -> None:
        self._residual.clear()
        self._pre_roll.clear()
        self._utt_chunks.clear()
        self._sent_first_chunk = False
        self._in_turn = False
        self._eager_pending = False
        self._speech_since_eager = False
        self.last_token = BG_SILENT
        self.consecutive_errors = 0

    async def reset_remote(self, http: Any) -> None:
        self.reset_local()
        try:
            async with http.post(
                f"{self.engine_url}/v1/turn/reset",
                json={},
                timeout=aiohttp.ClientTimeout(total=self.http_timeout_s) if aiohttp else None,
            ):
                pass
        except Exception:
            pass

    def _apply_decoded_token(self, decoded: str, chunk_pcm: bytes, *, playing: bool, meta: dict[str, Any]) -> list[TurnEvent]:
        """Translate one ATD decoded token + chunk PCM into normalized `TurnEvent`s."""
        self.last_token = decoded
        events: list[TurnEvent] = []

        if decoded == EV_TAKEN or (decoded == EV_BACKCHANNEL and not playing):
            self._utt_chunks = [*self._pre_roll, chunk_pcm]
            self._pre_roll.clear()
            self._in_turn = True
            self._eager_pending = False
            self._speech_since_eager = False
            events.append(TurnEvent(kind="speech_start", source="atd", meta=meta))
            return events

        if decoded == EV_BACKCHANNEL and playing:
            self._pre_roll.append(chunk_pcm)
            events.append(TurnEvent(kind="backchannel", source="atd", meta=meta))
            return events

        if decoded == EV_RESUMED:
            if not self._in_turn:
                self._utt_chunks = [*self._pre_roll, chunk_pcm]
                self._pre_roll.clear()
                self._in_turn = True
            else:
                self._utt_chunks.append(chunk_pcm)
            was_eager = self._eager_pending
            self._eager_pending = False
            self._speech_since_eager = True
            if was_eager:
                events.append(TurnEvent(kind="turn_resumed", source="atd", meta=meta))
            return events

        if decoded == EV_EAGER:
            if not self._in_turn:
                self._utt_chunks = [*self._pre_roll, chunk_pcm]
                self._pre_roll.clear()
                self._in_turn = True
            else:
                self._utt_chunks.append(chunk_pcm)
            self._eager_pending = True
            self._speech_since_eager = False
            events.append(
                TurnEvent(
                    kind="eager_end",
                    pcm_bytes=b"".join(self._utt_chunks),
                    source="atd",
                    meta=meta,
                )
            )
            return events

        if decoded == EV_TURN_END:
            if not self._in_turn:
                self._utt_chunks = [*self._pre_roll, chunk_pcm]
            else:
                self._utt_chunks.append(chunk_pcm)
            raw = b"".join(self._utt_chunks)
            same_as_eager = self._eager_pending and not self._speech_since_eager
            self._utt_chunks.clear()
            self._pre_roll.clear()
            self._in_turn = False
            self._eager_pending = False
            self._speech_since_eager = False
            events.append(
                TurnEvent(
                    kind="turn_end",
                    pcm_bytes=raw,
                    source="atd",
                    same_speech_as_eager=same_as_eager,
                    meta=meta,
                )
            )
            return events

        # Background tokens (BgSilent, BgSpeak, BgThirdParty)
        if self._in_turn:
            self._utt_chunks.append(chunk_pcm)
            if len(self._utt_chunks) >= self.max_utterance_chunks:
                raw = b"".join(self._utt_chunks)
                self._utt_chunks.clear()
                self._pre_roll.clear()
                self._in_turn = False
                self._eager_pending = False
                self._speech_since_eager = False
                events.append(
                    TurnEvent(
                        kind="turn_end",
                        pcm_bytes=raw,
                        source="atd",
                        same_speech_as_eager=False,
                        meta={**meta, "reason": "max_utterance_chunks"},
                    )
                )
        else:
            self._pre_roll.append(chunk_pcm)
        return events

    async def push_pcm(self, pcm_bytes: bytes, *, playing: bool, http: Any) -> tuple[list[TurnEvent], bool]:
        """Feed 16 kHz mono int16 PCM; returns `(events, ok)`. `ok=False` triggers VAD fallback."""
        self._residual.extend(pcm_bytes)
        events: list[TurnEvent] = []
        while True:
            need = ATD_CHUNK_BYTES if self._sent_first_chunk else ATD_FIRST_CHUNK_BYTES
            if len(self._residual) < need:
                break
            chunk_pcm = bytes(self._residual[:need])
            del self._residual[:need]
            try:
                async with http.post(
                    f"{self.engine_url}/v1/turn/step",
                    data=chunk_pcm,
                    headers={
                        "Content-Type": "audio/pcm",
                        "X-Atd-Playing": "1" if playing else "0",
                    },
                    timeout=aiohttp.ClientTimeout(total=self.http_timeout_s) if aiohttp else None,
                ) as r:
                    if r.status != 200:
                        self.consecutive_errors += 1
                        return events, False
                    data = await r.json()
            except Exception:
                self.consecutive_errors += 1
                return events, False

            self._sent_first_chunk = True
            self.consecutive_errors = 0
            decoded = str(data.get("decoded_token") or BG_SILENT)
            self.last_step_ms = float(data.get("step_ms") or 0.0)
            # For STT capture on chunk 0, drop the leading 15 ms overhang bytes (only 480 B) if desired;
            # keeping the full chunk is harmless and preserves exact onset audio.
            meta = {
                "chunk": data.get("chunk"),
                "raw_token": data.get("raw_token"),
                "decoded_token": decoded,
                "step_ms": self.last_step_ms,
                "playing": playing,
                "probs": data.get("probs"),
            }
            events.extend(self._apply_decoded_token(decoded, chunk_pcm, playing=playing, meta=meta))
        return events, True
