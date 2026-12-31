# SPDX-License-Identifier: Apache-2.0
"""Real-time full-duplex Voice-Call Bridge for SparkLive.

Owns the hard real-time voice/video turn loop when connecting local Glitter Q4 or ANY external bot
(Hermes, OpenClaw, Claude Code, Codex, OpenAI/Anthropic SSE, or custom `/ws/agent` bots):
  - Mic PCM (16 kHz mono int16 from WebRTC Opus uplink OR `/ws/call` binary frames)
  - Full-duplex turn engine (`AtdTurnDetector` via Glitter `/v1/turn/step` when ATD Sparkle is
    loaded, or zero-dep `HybridFastVAD` with adaptive noise floor & backchannel tolerance)
  - Speculative eager drafting: starts Parakeet STT + SparkScore tone + LLM streaming on
    `eager_end`, cancels silently on `turn_resumed`, and promotes directly to Drama 3 on `turn_end`
  - Instant barge-in (<30 ms: aborts foreground reply + hits Glitter `/v1/live/barge_in`) while
    keeping background tool tasks alive and delivering their results cleanly once quiet
  - Post-turn Bank-0 KV warm (`/v1/chat/warm`) for local Glitter Q4
  - Live token streaming -> `StreamingSentenceSplitter` -> Drama 3 register-steered `/v1/live/speak`
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import io
import ipaddress
from urllib.parse import quote, urlsplit
import json
import math
import os
import random
import re
import struct
import textwrap
import time
import unicodedata
import uuid
import wave
from typing import Any

import aiohttp
from PIL import Image
from .canvas import Canvas, result_of
from .call_contract import PRIVATE_CALL, Caller, policy, wire_event, incoming_event, delivery_override, register_override
from aiohttp import web

from .adapters import (
    AgentWSAdapter,
    BotAdapter,
    BotEvent,
    DEFAULT_VOICE_SYSTEM_PROMPT,
    LOCAL_KINDS,
    create_adapter_from_config,
)
from .embodiment import (
    ENERGY_QUESTION,
    ENERGY_WHEN_ALONE,
    EmbodimentDirector,
    REGISTER_PROFILES,
    SpeechSegmentPlan,
    StreamingSentenceSplitter,
    VISION_ATTENTION_CRITERIA,
    VISION_EMOTION_CRITERIA,
    VISION_NOTABLE_CRITERIA,
    OWN_TONES,
    REPLY_TONES,
    TONE_TO_DIRECTIVE,
    VOICE_TONE_CRITERIA,
)
from .tool_runner import BackgroundTask, BackgroundToolManager, canvas_tool, dream_tool, gesture_tool, parse_tool_arguments
from .turn_engine import AtdTurnDetector, HybridFastVAD, TurnEvent

_AUTO_SYNTH_CUE_PREFIX_RE = re.compile(
    r"^(?:\[(?:warm|curious|playful|teasing|laughs softly|laughs|sarcastic|angry|upset|excited|surprised|softly|thoughtful|sighs)\]\s*)+",
    re.I,
)
# Path 1 conversational mode strips only redundant [warm] tags on plain chat while preserving
# real emotional cues ([curious], [playful], [excited], [gently], [thoughtful], [sarcastic],
# [angry], [upset]) and non-verbal sounds ([laughs], [chuckles], [sighs], [whispering]).
_STAGE_DIR_INLINE_RE = re.compile(
    r"\[warm\]\s*",
    re.I,
)
_CONVERSATIONAL_SAMPLER: dict[str, Any] = {
    "temperature": 0.92,
    "top_p": 0.92,
    "top_k": 30,
    "tower_temperature": 0.84,
    "tower_top_p": 0.88,
    "cfg_gamma": 1.0,
}
# Fallback warm cues when a conversational bank omits a mood from `delivery.registers`.
_CONVERSATIONAL_WARM_CUES: frozenset[str] = frozenset({"playful", "excited", "thoughtful"})


def pcm16k_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


_READS = 28 * 32_000  # bytes, which the recognizer can take at once
_OUR_SOUND = struct.pack("<HHI", 1, 1, 16_000)  # in a WAV header: plain samples, one channel, their rate


class EnergyVAD:
    """Zero-dependency 16 kHz mono int16 VAD with pre-roll and silence hangover."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        rms_threshold: float = 420.0,
        onset_frames: int = 4,
        hangover_frames: int = 28,
        pre_roll_frames: int = 12,
        max_utterance_s: float = 20.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_bytes = int(sample_rate * frame_ms / 1000) * 2
        self.rms_threshold = rms_threshold
        self.onset_frames = onset_frames
        self.hangover_frames = hangover_frames
        self.max_frames = int(max_utterance_s * 1000 / frame_ms)
        self._residual = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        self._active = False
        self._speech_run = 0
        self._silence_run = 0
        self._utt_frames: list[bytes] = []

    def reset(self) -> None:
        self._residual.clear()
        self._pre_roll.clear()
        self._active = False
        self._speech_run = 0
        self._silence_run = 0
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

    def push_pcm(self, pcm_bytes: bytes) -> list[tuple[str, bytes]]:
        """Feed arbitrary-size 16 kHz int16 PCM; returns events: ('speech_start', b'') | ('utterance', wav_pcm)."""
        events: list[tuple[str, bytes]] = []
        self._residual.extend(pcm_bytes)
        while len(self._residual) >= self.frame_bytes:
            frame = bytes(self._residual[: self.frame_bytes])
            del self._residual[: self.frame_bytes]
            rms = self._frame_rms(frame)
            voiced = rms >= self.rms_threshold
            if not self._active:
                self._pre_roll.append(frame)
                if voiced:
                    self._speech_run += 1
                    if self._speech_run >= self.onset_frames:
                        self._active = True
                        self._silence_run = 0
                        self._utt_frames = list(self._pre_roll)
                        events.append(("speech_start", b""))
                else:
                    self._speech_run = 0
            else:
                self._utt_frames.append(frame)
                if voiced:
                    self._silence_run = 0
                else:
                    self._silence_run += 1
                if self._silence_run >= self.hangover_frames or len(self._utt_frames) >= self.max_frames:
                    raw = b"".join(self._utt_frames)
                    self._active = False
                    self._speech_run = 0
                    self._silence_run = 0
                    self._utt_frames = []
                    self._pre_roll.clear()
                    events.append(("utterance", raw))
        return events


def _register(tone: str) -> str:
    return "soft" if tone == "concerned" else tone


@dataclass
class DraftTone:
    """A suggestion belongs to one utterance only. Freeze even an empty result."""
    status: str = "pending"
    choice: str = ""
    confidence: float = 0.0
    elapsed_ms: float | None = None
    backend: str = ""
    selected: str | None = None
    prior: str = ""
    until: float = 0.0  # when to go without

    def write(self, tone: str) -> bool:
        """The mind says itself how it means the reply, which needs no vote."""
        if tone not in {**REPLY_TONES, **OWN_TONES} and tone != "soft":
            return False
        if self.selected is None:
            self.status, self.choice, self.confidence, self.backend = "ready", _register(tone), 1.0, "mind"
        return True

    def freeze(self) -> str:
        if self.selected is None:
            self.selected = ""
            if self.status == "pending":
                self.status = "late"
            elif self.status == "ready" and 0 <= self.confidence <= 1:
                if self.choice in ("warm", "neutral"):
                    # An intentional return to neutral differs from a weak or missing vote.
                    self.prior = ""
                # Keep amusement in the voice. A literal laugh is up to the speaker.
                if self.choice in ("amused", "playful"):
                    self.selected = "playful"
                elif self.choice in ("excited", "soft", "surprised", "thoughtful", "curious", *OWN_TONES):
                    self.selected = self.choice
                # Only for a caller who asks, not one who mentions it. Then it lasts until the mood changes.
                elif self.choice == "whisper" and (self.confidence >= .9 or self.prior == "whisper"):
                    self.selected = "whisper"
        return self.selected

    def trace(self) -> dict[str, Any]:
        return {"status": self.status, "choice": self.choice, "confidence": self.confidence,
                "backend": self.backend, "score_ms": self.elapsed_ms, "selected": self.selected}


# Whether a moment can take a gesture nobody expects. What it is, is for the avatar's mind to say.
_PLAYFUL = {"still": "plain talk, business, or something sad or worrying: hands stay still",
            "play": "a funny, silly, embarrassing or happy story: a prank with the hands fits"}
# What a sound over the avatar's voice means, in any language. Only its first word may have been heard yet.
_MEANT = {"on": "listens on: a sound of agreement, interest or amusement",
          "stop": "cuts in: wait, hold on, a name, a question, a request, a no, or the first words of something they want to say"}
# Whether the avatar lets a caller finish, once it has something to say. In made-up stories in four languages a
# plain reply came to a share of .48 at most, on a call once to .60, and an outburst never to less than .68.
_FLOOR = {"wait": "waits: it is a reply, and it is as good once they have finished",
          "now": "breaks in: it is an outburst, a correction or a warning that comes too late once they have finished"}
# A small mind calls every joke playful. The line says which it is: in 16 of them the scorer took 14 as a person would,
# in 60 ms.
_JOKE = {"playful": "Laughing along: it is silly, warm or about themselves",
         "sarcastic": "Dry and biting: mocks the other, is not impressed, or means the opposite"}
# What a pause means. Asked in these words the scorer told the middle of a sentence from its end best.
_PAUSE = {"done": "the user is done speaking", "mid": "the user is mid sentence"}
_ENDING = 8  # frames before its last sound the other side is told of it: an answer needs that long to be heard
_NOTICE = 20  # frames of its voice, .8 s, before a caller it cut in on can be expected to have noticed
LULL_LONGEST = 20.0  # seconds. A lull is offered to a mind again and again, less often the longer it lasts
_MANNER_WAITS = (10.0, 60.0, 300.0)  # before the engine is asked again for a manner it had no time to write
MOVES_ASKED = 6  # The engine turns down a longer question. With these, 240 characters of talk fit

FOLLOW_EVERY_S = 2.0  # how often the face follows them. A reply waits for the look that takes
LISTEN_EVERY_S = .4  # how often the caller's words so far are looked at,
WORD_EVERY_S = .1  # and how often at most when a word ends, which is when there may be a new one
SPEAK_AHEAD_S = .6  # how long before the end of a turn its first line is begun
SCENE_ARRIVES = 12.0  # seconds a painted scene has before its story is told without it


_MISHEARD_PHONETIC = str.maketrans({"b": "v", "f": "v", "z": "s", "q": "k"})


def misheard(name: str, text: str) -> tuple[str, str]:
    """A word in `text` that could be the avatar's name as speech recognition heard it, and that name."""
    def sound(word: str) -> tuple[bool, str]:
        word = "".join(c for c in unicodedata.normalize("NFKD", word.lower()) if c.isalnum())
        skeleton = re.sub(r"[aeiouyhw]", "", word).translate(_MISHEARD_PHONETIC)
        return word[:1] in tuple("aeiou"), re.sub(r"(.)\1+", r"\1", skeleton)

    words, names = (re.findall(r"[^\W\d_]+", said) for said in (text, name))
    if {n.lower() for n in names} & {w.lower() for w in words}:
        return "", ""
    return next(((word, own.capitalize()) for own in names for word in words if sound(own)[1] and sound(word) == sound(own)), ("", ""))


def caption_pages(said: list[str]) -> list[str]:
    """What is said, in captions of two lines: whole sentences, and a long one in even parts."""
    pages: list[str] = []
    for segment in re.split(r"(?<=[.!?…])\n", "\n".join(said)):
        segment, page = segment.replace("\n", " "), ""
        for sentence in re.split(r"(?<=[.!?…]) +", segment):
            if len(page) + len(sentence) < 100:
                page = f"{page} {sentence}".strip()
                continue
            parts = -(-len(sentence) // 100)
            *whole, page = [page] * bool(page) + textwrap.wrap(sentence, min(100, len(sentence) // parts + 8))
            pages += whole
        pages += [page] * bool(page)
    return pages


def plain_words(text: str) -> list[str]:
    return re.findall(r"\w+", re.sub(r"['’-]", "", text.lower()))


def letters(text: str) -> str:
    """Its words without the spaces, where hearing the same twice may differ."""
    return "".join(plain_words(text))


@dataclass
class Reply:
    """What the avatar has been given to say to one turn, and how much voice had been sent before it."""
    user_text: str
    start: int
    said: list[str] = field(default_factory=list)
    kept: bool = False  # already in the history, whole
    aside: bool = False  # said between turns: nobody's answer, so an interruption cuts no exchange short
    did: list[dict[str, Any]] = field(default_factory=list)  # the gestures and dreams its mind called for

    def answer(self, said: str) -> dict[str, Any]:
        """Its line in the history. What it did belongs there: a mind that sees only that a gesture was
        asked for makes it again, whatever is said next."""
        return {"role": "assistant", "content": said, **({"did": self.did} if self.did else {})}

    def heard(self, sent: int) -> str:
        """The words that much voice covers, at some 16 characters a second."""
        text, count = " ".join(self.said), max(0, sent - self.start) * 16 // 25
        return text if count >= len(text) else text[:count + 1].rpartition(" ")[0]

    def line(self, sent: int) -> tuple[str, bool]:
        """The caption for that much voice, and whether it is the last. Nothing before the first word."""
        heard, end, page = self.heard(sent), -1, ""
        for page in caption_pages(self.said) if heard else ():
            end += len(page) + 1
            if len(heard) <= end:
                break
        return page, bool(heard) and heard == " ".join(self.said)


@dataclass
class Stage:
    """A first phrase that is given its voice before anybody may hear it."""
    id: str = ""  # none, not begun
    phrase: str = ""  # as the mind wrote it
    text: str = ""
    register: str = ""
    payload: dict | None = None
    direction: tuple[tuple[str, str, str], SpeechSegmentPlan] | None = None
    delivery: DraftTone | None = None
    ack: asyncio.Event = field(default_factory=asyncio.Event)
    outcome: str = "not_started"
    started_at: float = 0.0
    task: asyncio.Task[Any] | None = None
    commit: asyncio.Task[Any] | None = None  # it goes to the live queue


@dataclass
class SpeculativeDraft:
    """In-flight eager turn draft: runs STT + tone + LLM streaming while holding TTS & tools."""

    cancel_event: asyncio.Event
    confirmed: asyncio.Event = field(default_factory=asyncio.Event)
    ready_evt: asyncio.Event = field(default_factory=asyncio.Event)
    queue: asyncio.Queue[BotEvent | None] = field(default_factory=asyncio.Queue)
    task: asyncio.Task[Any] | None = None
    check: asyncio.Task[Any] | None = None  # whether these are all the words, asked when the caller pauses
    paused: asyncio.Event = field(default_factory=asyncio.Event)  # they are, so far
    successor: SpeculativeDraft | None = None  # answers the rest of them too
    tone_task: asyncio.Task[str] | None = None
    delivery: DraftTone | None = None
    user_text: str = ""
    prosody_raw: dict[str, Any] | None = None
    prosody_obs: Any = None
    delivery_hint: str = ""
    social_note: str = ""
    mirror_reg: str = ""
    included_pending_ids: list[str] = field(default_factory=list)
    told: dict[str, Any] = field(default_factory=dict)  # what its mind heard about the last gesture
    stt_error: str = ""
    started_at: float = field(default_factory=time.monotonic)
    stt_done_at: float = 0.0
    stt_engine_ms: float | None = None
    first_token_at: float = 0.0
    first_segment_at: float = 0.0
    preview_state: str = "none"
    preview_turn_id: str = ""
    missing_at_commit: str = ""
    stage: Stage = field(default_factory=lambda: Stage())  # the voice of its first phrase
    before: Stage | None = None  # that of the draft it replaces, in case it begins the same
    recent_tone: str = ""
    entity: str = ""
    promoted: bool = False
    audio_wav: bytes | None = None
    speaker: str = ""

    def hear(self, stt: dict[str, Any]) -> None:
        self.user_text = stt["text"]
        if isinstance(stt.get("prosody"), dict):
            self.prosody_raw = dict(stt["prosody"])


def local_session_owner(req: web.Request) -> bool:
    """Only a same-origin browser on the loopback listener (including SSH forwarding)."""
    if any(h in req.headers for h in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP")):
        return False  # somebody else's browser, through a proxy on this machine
    try:
        origin = urlsplit(req.headers.get("Origin", ""))
        return (ipaddress.ip_address(req.remote or "").is_loopback and
                origin.scheme in ("http", "https") and origin.netloc == req.host and
                origin.hostname in ("127.0.0.1", "::1", "localhost"))
    except ValueError:
        return False


def local_call_review(req, adapter) -> bool:
    """Offer caller-side diagnostics only for the opted-in registered Lite pack."""
    reg = getattr(adapter, "registration", None)
    pack = os.environ.get("SPARKLIVE_REVIEW_AVATAR", "")
    return bool(pack and reg and reg.kind == "lite" and reg.pack == pack and local_session_owner(req))


class VoiceCallBridge:
    """Manages interactive full-duplex voice/video calls between clients, Glitter, and a BotAdapter."""

    def __init__(
        self,
        engine_url: str,
        *,
        hub: Any = None,
        initial_config: dict[str, Any] | None = None,
    ) -> None:
        self.engine_url = engine_url.rstrip("/")
        self.hub = hub
        self.agent_ws = AgentWSAdapter()
        self.agent_ws.on_agent_event = self._on_external_agent_event
        self.config: dict[str, Any] = dict(
            initial_config
            or {
                "kind": os.environ.get("SPARKLIVE_BOT_KIND", "local-glitter"),
                "base_url": os.environ.get("SPARKLIVE_BOT_URL", ""),
                "model": os.environ.get("SPARKLIVE_BOT_MODEL", "default"),
                "api_key_env": os.environ.get("SPARKLIVE_BOT_API_KEY_ENV", "OPENAI_API_KEY"),
                "system_prompt": os.environ.get("SPARKLIVE_SYSTEM_PROMPT", DEFAULT_VOICE_SYSTEM_PROMPT),
                "entity": os.environ.get("SPARKLIVE_ENTITY", ""),
                "enable_vision_perception": True,
                "enable_sparkscore_tone": True,
                "sparkscore_tone_mode": os.environ.get("SPARKLIVE_SPARKSCORE_TONE_MODE", "auto"),
                "enable_eager_drafting": True,
                "enable_staged_tts": True,
                "enable_kv_warm": True,
                "conversational": os.environ.get("SPARKLIVE_CONVERSATIONAL", "0") == "1",
                "first_clause_chars": int(os.environ.get("SPARKLIVE_FIRST_CLAUSE_CHARS", "28")),
                "turn_detector": os.environ.get("SPARKLIVE_TURN_DETECTOR", "auto"),
                "reasoning_effort": os.environ.get("SPARKLIVE_REASONING_EFFORT", "off"),
                "voice_consistency_mode": os.environ.get("SPARKLIVE_VOICE_CONSISTENCY_MODE", ""),
                "max_history_frames": int(os.environ.get("SPARKLIVE_MAX_HISTORY_FRAMES", "80")),
            }
        )
        self.adapter: BotAdapter = create_adapter_from_config(
            self.config, engine_url=self.engine_url, agent_ws=self.agent_ws
        )
        self.embodiment = EmbodimentDirector()
        self._energy_posts: set[asyncio.Task[Any]] = set()
        self._aux_tasks: set[asyncio.Task[Any]] = set()
        self.history: list[dict[str, str]] = []
        self._call_job_id = self._worked_with = ""  # the job in hand, and the move made for it
        self._canvas, self._canvas_turn = Canvas(), asyncio.Lock()
        self._canvas_authors: dict[str, str] = {}  # item id -> participant who created/updated it
        self._pending_canvas_image_id: str = ""  # newly synced peer/caller image to show VLM on next turn
        self._result = ""  # the job whose result is up
        self._listen_to_mind()
        self._answers: list[str] = []  # jobs whose answer waits for a quiet moment, first come first told
        self.work_gesture_seconds = 8.0
        self._pause_task: asyncio.Task | None = None
        self._lulls, self._lull_from = 0, 0.0  # how often a mind was offered this one, and since when nobody speaks
        self._over: tuple[float, int] | None = None  # when it began to talk over the caller, and the voice sent by then
        self._recent_reactions: deque[str] = deque(maxlen=2)
        self._surprise_at = 0.0  # when the next gesture nobody asked for may come
        self._shown: set[str] = set()  # those that came on this call, or were asked for
        self._lately: deque[str] = deque(maxlen=2)  # the last exchanges, while a call is on
        self._call_profile: str | None = None
        self._call_owner: web.WebSocketResponse | None = None
        self._http_active = False
        self.call_clients: set[web.WebSocketResponse] = set()

        # Turn detection: `vad` kept for legacy compatibility; `fast_vad` & `atd` power full-duplex
        self.vad = EnergyVAD()
        self._anchored_cfg = float(os.environ.get("SPARKLIVE_ANCHORED_CFG", REGISTER_PROFILES["warm"]["cfg_gamma"]))
        if not 1.0 <= self._anchored_cfg <= 3.0:
            raise ValueError("SPARKLIVE_ANCHORED_CFG must be between 1 and 3")
        self._default_reservation = (
            "SPARKLIVE_CONVERSATIONAL" not in os.environ and "conversational" not in (initial_config or {})
        )
        self._explicit_max_history_frames = (
            "SPARKLIVE_MAX_HISTORY_FRAMES" in os.environ
            or (initial_config is not None and "max_history_frames" in initial_config)
        )
        self._default_vad = not (initial_config and "turn_detector" in initial_config) and "SPARKLIVE_TURN_DETECTOR" not in os.environ
        self.fast_vad = HybridFastVAD(
            barge_in_rms_ratio=float(os.environ.get("SPARKLIVE_BARGE_IN_RMS_RATIO", "2.0")),
            eager_hangover_frames=int(os.environ.get("SPARKLIVE_VAD_EAGER_MS", "240")) // 20,
            commit_hangover_frames=int(os.environ.get("SPARKLIVE_VAD_COMMIT_MS", "500")) // 20,
            clause_pause_ms=int(os.environ.get("SPARKLIVE_VAD_CLAUSE_MS", "600")),
            unfinished_pause_ms=int(os.environ.get("SPARKLIVE_VAD_UNFINISHED_MS", "1500")),
        )
        self._partial_enabled = os.getenv("SPARKLIVE_INTERIM_STT", "1") == "1"
        self._partial_started = 0.
        self._partial_spoken = 0
        self._judged = ""  # what of a caller with more to say was last thought about
        self._listened_at = 0.
        self._heard = ""  # the mood the caller's words have so far
        self._pieces: dict[bytes, tuple[int, str]] = {}  # of a long story: how long each is, and what was said in it
        self._tone_from: Any = None  # the mind that says how it means its replies
        self._said = ""  # the last thing the avatar said
        self._partial_task = None
        self._audible_at = 0.0  # when the assistant's voice last went out
        self.scenes: dict[str, str] = {}  # the last few scenes asked for, and what each shows
        self._initial_eager_frames = self.fast_vad.eager_hangover_frames
        self.atd = AtdTurnDetector(self.engine_url)
        self._atd_available: bool | None = None
        self._atd_checked_at: float = 0.0

        # Barge-in-independent background tool manager
        self.tool_manager = BackgroundToolManager(
            on_event=self.broadcast,
            on_task_finished=self._on_background_task_finished,
        )

        self._http: aiohttp.ClientSession | None = None
        self._turn_task: asyncio.Task[Any] | None = None
        self._gestured: asyncio.Task[Any] | None = None  # the last turn that made a gesture
        self._staging: asyncio.Task[Any] | None = None  # until the last one that must not be cut off has been on screen
        self._asked_to_see: asyncio.Task[Any] | None = None  # the last of those, which an answer waits for as well
        self.gesture_arrives = 2.5  # seconds. A line or an idle clip ends before it
        self._cancel_event: asyncio.Event | None = None
        self._spec_draft: SpeculativeDraft | None = None
        self._ahead: asyncio.Task[Any] | None = None  # the last voice that was made before its turn
        self._later: asyncio.TimerHandle | None = None  # when a line is begun whose turn is a while off
        self._taking_back: asyncio.Task[Any] | None = None  # one that was not wanted after all
        self._stage_counter: int = 0
        self._barge_epoch: int = 0
        self._speaking_live: bool = False
        self._told: str | None = None  # the words of a caller that hands them over
        self._told_speaker: str = ""  # display name of the peer avatar behind `_told`
        self._last_peer_sig: tuple[str, float] = ("", 0.0)  # dedupe peer fallback against VAD turns
        self._last_peer_text: str = ""  # recent peer utterance text for suppressing draining peer-audio tail echoes
        self._last_peer_at: float = 0.0
        self._says_when = False  # it is one that says when it is done, and leaves the floor by itself
        self._room_note: str = ""  # multi-participant call context (peers & join/observe mode)
        self._room_info: dict[str, Any] = {}  # structured multi-participant room state (`enntity/room`)
        self._floor: dict[str, str] = {"holder": "", "state": "open"}
        self._caller_name: str = "Caller"  # display name of the human caller in group calls
        self._camera_source: str = ""  # who/what the current camera frame depicts
        self._drama_has_history: bool = False
        self._drama_last_entity: str = ""
        self._drama_last_register: str = ""
        self._session_warmed: bool = False
        self._pending_delivery_timer: asyncio.Task[Any] | None = None
        self._camera_active: bool = False
        self._latest_cam_b64: str = ""
        self._latest_cam_at: float = 0.0
        self._last_vision_scored_at: float = 0.0
        self._vision_in_flight: bool = False
        self._last_vision_notable: bool = False
        self._last_vision_event_at: float = 0.0
        self._canvas_event_task: asyncio.Task[Any] | None = None
        self._canvas_event_pending: tuple[str, str] | None = None  # (author, event_text)
        self._turn_lock = asyncio.Lock()
        self.minds: Any = None  # bridge.minds.MindStore, set by mount_mind_routes
        self.voice_profiles: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        self.motions_for: Any = None  # slug -> motion inventory (studio), set by the gateway
        self.learn_gesture: Any = None  # slug, name, description -> clip to play (studio), set by the gateway
        self.forget_gesture: Any = None  # slug, name -> whether the avatar no longer has it (studio)
        self.dreamt: Any = None  # slug, scene: it is on camera now (studio)
        self.rest_in: Any = None  # slug, scene: what an avatar does there while nobody speaks (studio)
        self._words = ""  # names the recognizer should know: the avatar's own, and those its mind was given
        self.find_manner: Any = None  # slug, persona -> how it comes across on a call (studio), set by the gateway
        self._learning: dict[tuple[str, str], str] = {}  # an avatar's gestures in the making, and the clip once there is one
        self._moves: list[str] | None = None  # the gestures of an avatar that can learn others
        self._manner: dict[str, Any] = {}  # how this avatar comes across, as its pack says (`studio.manner`)
        self._manner_found = False  # since the mind was set up
        self._manners_asked: dict[str, int] = {}
        self._dreams: list[str] = []  # what this avatar can dream: itself elsewhere ("me"), a painted "scene"
        self.dream_seconds = 45.0  # one that has not appeared by then is not coming
        self._dream = ""  # the scene asked for last
        self._dreamt: dict[str, str] = {}  # which kind each one is
        self._reply: Reply | None = None  # the one being spoken
        self._weighing: asyncio.Task[bool] | None = None  # was that sound an interruption?
        self._reading_ahead: asyncio.Task[bool] | None = None
        # The last one it set out to learn in this call, and whether it did (None: still at it), until the mind has been told.
        self._learned: dict[str, Any] = {}
        self._times_told = 0
        self._mind_sig: tuple[Any, ...] | None = None
        self._config_without_mind: dict[str, Any] | None = None

    async def _session(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60))
        return self._http

    def _track_aux(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._aux_tasks.add(task)
        task.add_done_callback(self._aux_tasks.discard)
        return task

    async def close(self) -> None:
        self._cancel_speculative_draft(reason="close")
        self._reset_drama_voice_history()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        await self.tool_manager.cancel_all(reason="bridge_close")
        for t in list(self._aux_tasks):
            if not t.done():
                t.cancel()
        self._aux_tasks.clear()
        await self.adapter.close()
        if self._http and not self._http.closed:
            await self._http.close()
            self._http = None

    def kind_without_mind(self) -> str:
        """The bot that answers for an avatar with no mind of its own."""
        return str((self._config_without_mind or self.config).get("kind") or "local-glitter").strip().lower()

    async def _engine_capabilities(self) -> dict[str, Any]:
        health = getattr(self.hub, "telemetry", None) or {}
        if "capabilities" not in health:
            try:
                http = await self._session()
                async with http.get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                    if r.status == 200:
                        health = await r.json()
            except Exception:
                return {}
        caps = health.get("capabilities")
        return caps if isinstance(caps, dict) else {}

    async def has_local_model(self) -> bool:
        """Whether the engine on this box runs a language model."""
        return bool((await self._engine_capabilities()).get("llm"))

    def _early_call(self) -> bool:
        return bool(self.config.get("_registration") and self.config.get("enable_eager_drafting", True)
                    and policy(self.adapter).get("preview") in ("draft", "readonly"))

    def _reserve_for_preview(self) -> bool:
        return bool(self.config.get("conversational") or (self._default_reservation and self._early_call()))

    def _turn_detector(self) -> str:
        mode = str(self.config.get("turn_detector") or "auto").strip().lower()
        # Explicit ATD/auto selections still win. Registered preview-capable
        # calls use the same two-phase detector as the conversational launcher.
        return "hybrid_vad" if mode == "auto" and self._default_vad and self._early_call() else mode

    def _set_draft_window(self) -> None:
        if "SPARKLIVE_VAD_EAGER_MS" not in os.environ:
            self.fast_vad.eager_hangover_frames = (
                min(1, self._initial_eager_frames) if self._early_call() else self._initial_eager_frames
            )

    async def _use_atd(self) -> bool:
        mode = self._turn_detector()
        if mode in ("hybrid_vad", "energy_vad", "vad"):
            return False
        if mode == "atd":
            return True
        now = time.monotonic()
        if self._atd_available is None or (now - self._atd_checked_at) > 15.0:
            caps = await self._engine_capabilities()
            self._atd_available = bool(caps.get("atd"))
            self._atd_checked_at = now
        return bool(self._atd_available)

    def _is_assistant_playing(self) -> bool:
        hub_speaking = bool(getattr(self.hub, "speaking_hint", False)) if self.hub else False
        return hub_speaking or self._speaking_live

    def _is_assistant_audible(self) -> bool:
        """Whether any of the assistant's voice may be in the room. A line on its way is not heard for
        most of a second: whoever starts talking then is not talking over it."""
        if not self._is_assistant_playing():
            return False
        now = time.monotonic()
        if getattr(self.hub, "_last_broadcast_was_speaking", True):
            self._audible_at = now
        return now - self._audible_at < 0.6

    def _is_user_speaking(self) -> bool:
        return self.fast_vad.holding or self.fast_vad.in_turn or self.atd.in_turn

    def _talks_over(self) -> bool:
        """The avatar has begun to talk over the caller. What they still say for a moment is no answer to it."""
        if self._over is not None:
            since, before = self._over
            voiced = self.hub.voice_frames - before
            at_it = self._is_assistant_playing() or self._turn_task is not None and not self._turn_task.done()
            # Until it is heard they can only talk on, and it has the first word to find. After that they fall silent,
            # or mean to be heard themselves.
            if (voiced >= _NOTICE * (2 if self._says_when else 1) or self.fast_vad.still_ms >= 300 or not at_it
                    if voiced else time.monotonic() - since > (6 if at_it else 3)):
                self._over = None
        return self._over is not None

    async def _break_in(self, stt: dict[str, Any]) -> None:
        """A caller with more to say gets no reply yet, so none is written. Whether the avatar can wait is asked
        after each sentence, which takes a moment and not a second."""
        if not self._feature("callMoments") or not hasattr(self.hub, "voice_frames"):
            return
        votes = await self._vote(f"The avatar is like {self._like()[:80]}.\nThe caller, still talking: {stt['text'][-300:]}",
                                 _FLOOR, "Can the avatar wait until they have finished, or does it break in now?", "over_speech")
        if votes.get("now", 0) > .65 and self.fast_vad.holding and self.fast_vad.in_turn:
            print(f"[call] breaks in share={votes['now']:.2f}", flush=True)
            draft = self._new_draft()
            self._think(draft, stt)
            draft.stt_done_at = time.monotonic()
            self._speak_over(draft)

    async def _burst_in(self, draft: SpeculativeDraft, line: str) -> None:
        """A mind that speaks when it wants to need not wait for the caller to finish. How it comes across says when."""
        if not self._feature("callMoments") or not hasattr(self.hub, "voice_frames"):
            return
        votes = await self._vote(
            f"The avatar is like {self._like()[:80]}.\nThe caller, still talking: {draft.user_text[-220:]}\nThe avatar could say now: {line[:90]}",
            _FLOOR, "Is this a reply that can wait until they have finished, or does the avatar break in with it?", "over_speech")
        if votes.get("now", 0) > .65 and draft is self._spec_draft and self.fast_vad.in_turn:
            print(f"[call] cuts in share={votes['now']:.2f}", flush=True)
            self._speak_over(draft)

    def _speak_over(self, draft: SpeculativeDraft) -> None:
        """Answer now, though the caller may still be heard for a moment."""
        self.fast_vad.dismiss()  # what they say next is another turn
        self.fast_vad.holding = False
        self._answer(draft)
        self._over = time.monotonic(), self.hub.voice_frames

    def public_config(self) -> dict[str, Any]:
        safe = {k: v for k, v in self.config.items() if k not in ("api_key", "_registration")}
        safe["has_api_key"] = bool(self.config.get("api_key"))
        safe["agent_ws_connected"] = self.agent_ws.connected
        safe["agent_ws_info"] = self.agent_ws.agent_info
        safe["active_adapter"] = self.adapter.name
        entity = str(self.config.get("entity") or (getattr(self.hub, "telemetry", None) or {}).get("entity") or "")
        if entity in self.voice_profiles:
            active, cues = self._voice_policy(entity)
            safe["voice_delivery"] = {"entity": entity, "registers": sorted(active), "warm_cues": sorted(cues)}
        safe["call_clients"] = len(self.call_clients)
        detector = self._turn_detector()
        safe["active_turn_detector"] = "atd" if detector == "auto" and self._atd_available else detector
        safe["running_background_tasks"] = len(self.tool_manager.running_tasks())
        return safe

    def _registered(self) -> bool:
        """Whether the mind on stage has an identity of its own to protect."""
        return bool(getattr(self.config.get("_registration"), "kept", False))

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if "_registration" in patch or ((self._registered() or (self.minds and self.minds.registry.bound)) and
                set(patch) - {"turn_detector", "enable_kv_warm", "clear_history"}):
            raise web.HTTPConflict(text="Bound runtime settings are private")
        await self.barge_in(reason="config_change")
        clean = {k: v for k, v in patch.items() if v is not None}
        if "turn_detector" in clean:
            self._default_vad = False
        if "max_history_frames" in clean:
            self._explicit_max_history_frames = True
        if ("base_url" in clean or "runtime_url" in clean) and "api_key" not in clean:
            clean["api_key"] = ""
        if self._config_without_mind is not None:
            self._config_without_mind.update(clean)
            self._mind_sig = self._mind_sig and self._mind_sig[:1]
        await self._use_config(clean)
        if patch.get("clear_history"):
            self.forget_call()
            self.embodiment.reset()
            self._reset_drama_voice_history()
        await self.broadcast({"type": "bridge.config", "config": self.public_config()})
        return self.public_config()

    async def check_agent(self, ask: Any, seconds: float) -> Any:
        """Ask the attached agent something outside a call, as a turn of its own on its one session:
        never across a call's turn, and a call's turn or a barge-in ends it."""
        if self._turn_lock.locked() or (self._turn_task and not self._turn_task.done()):
            raise RuntimeError("it is answering on a call right now")
        async with self._turn_lock:
            self._turn_task = task = asyncio.ensure_future(asyncio.wait_for(ask(), seconds))
            try:
                return await task
            except asyncio.TimeoutError:
                await self.agent_ws.notify_barge_in()
                raise RuntimeError(f"no answer in {seconds:.0f} seconds") from None
            except asyncio.CancelledError:
                if not task.cancelled():
                    task.cancel()
                    raise
                raise RuntimeError("a call took its turn") from None

    async def _use_config(self, patch: dict[str, Any]) -> None:
        old_adapter = self.adapter
        candidate = {**self.config, **patch}
        if "kind" in patch and "_registration" not in patch:
            candidate.pop("_registration", None)
        adapter = create_adapter_from_config(candidate, engine_url=self.engine_url, agent_ws=self.agent_ws)
        self.config, self.adapter = candidate, adapter
        old_adapter.on_look = old_adapter.on_canvas = old_adapter.on_dream = old_adapter.on_unprompted = None
        self._listen_to_mind()
        self._set_draft_window()
        if old_adapter is not self.agent_ws and old_adapter is not self.adapter:
            await old_adapter.close()

    def forget_call(self) -> None:
        """What was said and learned in one call is not carried into the next."""
        self.history.clear()
        self._learned, self._times_told = {}, 0
        self._told, self._told_speaker, self._says_when = None, "", False
        self._last_peer_sig = ("", 0.0)
        self._room_note, self._caller_name, self._camera_source = "", "Caller", ""
        self._room_info = {}
        self._floor = {"holder": "", "state": "open"}
        self._canvas_authors.clear()
        self._pending_canvas_image_id = ""
        self._last_vision_notable = False
        self._last_vision_event_at = 0.0
        self._canvas_event_pending = None
        if self._canvas_event_task and not self._canvas_event_task.done():
            self._canvas_event_task.cancel()
        self._canvas_event_task = None

    async def _sync_mind(self, entity: str, caller: Caller | None = None) -> None:
        """Think as the avatar on the call. An avatar with no saved mind leaves the bridge as configured.
        One that a private caller has brought along stays until they hang up."""
        prior = self.config.get("_registration")
        if self.minds is None or (self._call_owner is not None and caller is None and isinstance(prior, Caller)):
            return
        if self._mind_sig and self._mind_sig[0] != entity and (
                self._registered() or entity in self.minds.registry.bound) and (self.call_clients or self._call_owner):
            raise ValueError("End the active call before changing registered identity")
        self.agent_ws.avatar = entity
        mind = None if caller else self.minds.get(entity)
        if mind is None and not caller and self.kind_without_mind() in LOCAL_KINDS:
            mind = self.minds.from_pack(entity)
        name = (mind or {}).get("name") or entity
        self._words = ",".join(dict.fromkeys(re.findall(
            r"[^\s,]+", f"{name.title() if name.islower() else name} {(mind or {}).get('words', '')}")))
        sig = (entity, caller or (mind and mind.get("updated_at")), self.minds.keys_version)
        if sig == self._mind_sig:
            return
        if self._mind_sig is not None and self._mind_sig[0] != entity:
            self.forget_call()
            self.embodiment.reset()
            self._reset_drama_voice_history()
        if self.minds.registry.bound.get(entity) and mind is None:
            raise ValueError("Registered runtime has no active mind")
        motions = None
        if self.motions_for:
            try:
                motions = await asyncio.get_running_loop().run_in_executor(None, self.motions_for, entity)
            except Exception:
                motions = None
        from .minds import adapter_config_for, presentation_for
        avatar = presentation_for({"slug": entity}, motions)["avatar"]
        self._moves = list(avatar["gestures"]) if avatar["learnsGestures"] else None
        self._dreams, self._manner, self._manner_found = avatar["dreams"], avatar["manner"], False
        if mind is not None or caller:
            if self._config_without_mind is None:
                self._config_without_mind = dict(self.config)
            await self._use_config(adapter_config_for(mind, self.minds, motions) if mind else {
                "kind": "enntity-runtime", "_registration": caller, "presentation": presentation_for({"slug": entity}, motions)})
        elif self._config_without_mind is not None:
            self.config = {}
            restored, self._config_without_mind = self._config_without_mind, None
            await self._use_config(restored)
        self._mind_sig = sig
        self.look_for_manner(entity)

    def look_for_manner(self, entity: str, own: Any = None) -> None:
        """Have the pack say how its avatar comes across: what somebody chose as its `own`, or else what the
        engine's mind makes of its persona, if the pack says nothing yet or that has changed. A call that is
        on takes up its timing. What it does to the way they talk begins with the next one."""
        def persona() -> str:
            return str(((self.minds and (self.minds.get(entity) or self.minds.from_pack(entity))) or {}).get("persona") or "")

        asked = self._manners_asked[entity] = self._manners_asked.get(entity, 0) + 1

        async def look() -> None:
            for wait in (*_MANNER_WAITS, None):
                try:
                    found = await asyncio.get_running_loop().run_in_executor(None, self.find_manner, entity, persona(), own)
                    break
                except Exception as exc:  # the engine turns it away while somebody talks
                    if wait is None:
                        print(f"[call] no manner for {entity}: {exc}", flush=True)
                        return
                await asyncio.sleep(wait)
                if self._manners_asked[entity] != asked:
                    return
            if found != self._manner and self._mind_sig and self._mind_sig[0] == entity:
                self._manner, self._manner_found = found, True

        if self.find_manner and (persona() or own):
            self._track_aux(look())

    # ---- the canvas (docs/CANVAS.md) ---------------------------------------------------------

    def _listen_to_mind(self) -> None:
        self.adapter.on_canvas = lambda command: self._track_aux(self._mind_canvas(command))
        self.adapter.on_dream = lambda show, words: self._track_aux(self._dream_late(show, words))
        self.adapter.on_unprompted = lambda text, tone: self._track_aux(self._speak_up(text, tone))
        self.adapter.on_look = self._picture

    async def _picture(self, of_itself: bool) -> str | None:
        """The caller's camera, or the avatar as the caller sees it, for a mind that asks to look."""
        if not of_itself:
            return self._fresh_camera_b64()
        shown = await self.hub.capture_live_snapshot(include_overlay=False, pull_if_idle=False)
        if not shown:
            return None

        def small() -> bytes:
            out = io.BytesIO()
            with Image.open(io.BytesIO(shown["jpeg"])) as im:
                im = im.convert("RGB")
                im.thumbnail((512, 512))
                im.save(out, "JPEG", quality=85)
            return out.getvalue()

        return base64.b64encode(await asyncio.to_thread(small)).decode("ascii")

    async def _mind_canvas(self, command: Any) -> None:
        """What the mind of the avatar puts there. It hears why if it cannot be done."""
        try:
            await self.canvas(command)
        except ValueError as exc:
            name = command.get("id") if isinstance(command, dict) else None
            self._canvas.failed = {"id": name[:40] if isinstance(name, str) else "", "state": "failed", "reason": str(exc)[:200]}
            await self._tell_canvas(self._canvas.failed)

    async def _tell_canvas(self, state: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):  # it may have hung up meanwhile
            await self.adapter.canvas_state(state)

    async def canvas(self, command: Any) -> None:
        """Do what a command says, all of it or nothing: raises ValueError with the reason."""
        async with self._canvas_turn:
            canvas, up, filmed = self._canvas, set(self._canvas.items), self._canvas.picture
            if filmed and self.hub is not None and not self.hub.overlay_status()["active"]:
                filmed = canvas.picture = None  # a dream took its place
            pages = [ws for ws in self.call_clients if getattr(ws, "canvas", False)]
            item = canvas.take(command)
            if isinstance(command, dict) and command.get("op") == "hide":
                cid = command.get("id")
                if cid is None:
                    self._canvas_authors.clear()
                    self._pending_canvas_image_id = ""
                else:
                    self._canvas_authors.pop(cid, None)
                    if self._pending_canvas_image_id == cid:
                        self._pending_canvas_image_id = ""
            elif item is not None:
                own_name = str(self._avatar().get("displayName") or self.config.get("entity") or "You")
                self._canvas_authors[item["id"]] = own_name
                if self._pending_canvas_image_id == item["id"]:
                    self._pending_canvas_image_id = ""
            in_picture = item is not None and item is canvas.picture
            if in_picture:
                command = {"op": "hide", "id": item["id"]}
            elif item and self.call_clients and not pages:
                canvas.take({"op": "hide", "id": item["id"]})
                raise ValueError("the page of this caller has no canvas")
            elif item and item["id"] not in up:
                command = {"op": "show", **item, "place": canvas.place}
            await self.broadcast({"type": "call.canvas", "canvas": command})
            if canvas.picture is not filmed:
                await self._film(canvas.picture)
            if in_picture:
                self._track_aux(self._tell_canvas({"id": item["id"], "state": "shown"}))

    async def _film(self, item: dict[str, Any] | None) -> None:
        """Put an image or a clip into the avatar's own picture, or take it out again."""
        if self.hub is None:
            http, route = await self._session(), "overlay" if item else "overlay/clear"
            await http.post(f"{self.engine_url}/v1/live/{route}", json={} if item is None else {
                "video_b64" if item["kind"] == "video" else "image_b64": item["data"], "loop": True, "audio": False,
                "caption": item.get("title", ""), "duration_sec": item.get("seconds", 0)})
            return
        if item is None:
            self.hub.clear_overlay()
            return
        from gateway.webrtc_gateway import decode_overlay_image, decode_overlay_video

        about = {"caption": item.get("title", ""), "duration_sec": item.get("seconds", 0)}
        raw, side = base64.b64decode(item["data"]), self.hub.output_side
        try:
            if item["kind"] == "image":
                self.hub.set_overlay(*await asyncio.to_thread(decode_overlay_image, raw, side=side), **about)
            else:
                film = await asyncio.to_thread(decode_overlay_video, raw, fit="contain", include_audio=False, side=side)
                self.hub.set_video_overlay(film["frames_jpeg"], loop=True, **about)
        except Exception as exc:
            self._canvas.picture = None
            raise ValueError("this file cannot be read") from exc

    @staticmethod
    def _tail_excerpt(raw: str, limit: int = 440) -> str:
        """Keep both the opening context and the newest appended tail of a canvas document."""
        body = " ".join(str(raw or "").split())
        if len(body) <= limit:
            return body
        head = min(110, limit // 4)
        tail = max(60, limit - head - 5)
        return f"{body[:head]} ... {body[-tail:]}"

    def _schedule_canvas_event(self, author: str, event_text: str) -> None:
        """Debounce peer/caller shared-canvas updates into a single room event so the avatar
        notices new board edits or shared pictures and chooses via cognition whether to respond."""
        if not author or not event_text or self._call_owner is None:
            return
        self._canvas_event_pending = (author, event_text)
        if self._canvas_event_task and not self._canvas_event_task.done():
            self._canvas_event_task.cancel()

        async def _fire() -> None:
            try:
                await asyncio.sleep(1.2)
                pending = self._canvas_event_pending
                self._canvas_event_pending = None
                if not pending or self._call_owner is None:
                    return
                if self._speaking_live or self._is_assistant_playing() or self._turn_lock.locked():
                    return
                if self._turn_task and not self._turn_task.done():
                    return
                ev_author, ev_text = pending
                print(f"[call] canvas_event author={ev_author} text={ev_text[:90]!r}", flush=True)
                self._launch_turn(text=ev_text, attach_camera=False, speaker=ev_author)
            except asyncio.CancelledError:
                pass

        self._canvas_event_task = self._track_aux(_fire())

    async def sync_canvas(
        self, command: Any, *, author: str = "", exclude_ws: Any = None, replay: bool = False
    ) -> None:
        """Mirror a canvas update created by another participant (peer avatar or human caller)
        into this seat's Canvas state so this avatar can see, read, and contribute to the same items."""
        if not isinstance(command, dict):
            return
        who = " ".join(str(author or "").split())[:48]
        event_text = ""
        async with self._canvas_turn:
            try:
                item = self._canvas.take(command)
            except ValueError:
                return
            op = command.get("op")
            cid = command.get("id")
            if op == "hide":
                if cid is None:
                    self._canvas_authors.clear()
                    self._pending_canvas_image_id = ""
                else:
                    self._canvas_authors.pop(cid, None)
                    if self._pending_canvas_image_id == cid:
                        self._pending_canvas_image_id = ""
                self._track_aux(self._tell_canvas({"id": cid or "", "state": "closed"}))
            elif item is not None:
                if who:
                    self._canvas_authors[item["id"]] = who
                self._canvas._states[item["id"]] = "shown"
                if item.get("kind") == "image" and item.get("data"):
                    self._pending_canvas_image_id = item["id"]
                self._track_aux(self._tell_canvas({"id": item["id"], "state": "shown"}))
                if who and not replay and (self._room_info or item.get("kind") == "image"):
                    title = str(item.get("title") or item["id"])[:80]
                    kind = str(item.get("kind") or "text")
                    if kind == "image":
                        event_text = f'shared image "{title}" on the shared canvas'
                    else:
                        delta = command.get("text") if command.get("append") else item.get("text")
                        snippet = self._tail_excerpt(str(delta or ""), limit=220)
                        event_text = (
                            f'updated "{title}" on the shared canvas: {snippet}'
                            if snippet else f'updated "{title}" on the shared canvas'
                        )
            # Forward to any other canvas-capable viewer on this seat without echoing back to sender.
            for ws in list(self.call_clients):
                if ws is exclude_ws or ws.closed or not getattr(ws, "canvas", False):
                    continue
                with contextlib.suppress(Exception):
                    await ws.send_json(wire_event(ws, {"type": "call.canvas", "canvas": command}))
        self._fire_kv_warm()
        if event_text:
            self._schedule_canvas_event(who, event_text)

    def _canvas_room_summary(self) -> str:
        """Concise shared-canvas summary (authors + content excerpts) so peer avatars can read
        and collaboratively edit items created by others on a group call."""
        if not self._room_note or not self._canvas.items:
            return ""
        parts: list[str] = []
        budget = 1400
        for cid, item in self._canvas.items.items():
            kind = str(item.get("kind") or "text")
            title = str(item.get("title") or cid)[:80]
            author = self._canvas_authors.get(cid, "")
            by = f" by {author}" if author else ""
            header = f'- "{title}" (id="{cid}", {kind}{by})'
            snippet = ""
            if isinstance(item.get("text"), str) and item["text"].strip():
                snippet = ": " + self._tail_excerpt(item["text"], limit=420)
            elif item.get("url"):
                snippet = f": {item['url'][:140]}"
            elif kind == "image":
                snippet = " [image on shared canvas]"
            entry = header + snippet
            if len(entry) > budget:
                break
            parts.append(entry)
            budget -= len(entry) + 1
        if not parts:
            return ""
        return (
            "Shared workspace canvas (visible to everyone on this call; you can reference, append to, "
            "or edit any item with canvas(action='add' or 'show', name='<id>')):\n"
            + "\n".join(parts)
        )

    async def _pending_canvas_image(self) -> tuple[str | None, str]:
        """If another participant just placed an image on the shared canvas, return a compact
        <=512px JPEG and provenance note so this avatar can visually inspect it on her next turn."""
        cid = self._pending_canvas_image_id
        if not cid:
            return None, ""
        item = self._canvas.items.get(cid)
        if not item or item.get("kind") != "image" or not item.get("data"):
            self._pending_canvas_image_id = ""
            return None, ""
        raw_b64 = item["data"]
        title = str(item.get("title") or cid)[:80]
        author = self._canvas_authors.get(cid) or "another participant"

        def _shrink() -> str:
            raw = base64.b64decode(raw_b64)
            out = io.BytesIO()
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert("RGB")
                im.thumbnail((512, 512))
                im.save(out, "JPEG", quality=82)
            return base64.b64encode(out.getvalue()).decode("ascii")

        try:
            jpeg_b64 = await asyncio.to_thread(_shrink)
        except Exception:
            self._pending_canvas_image_id = ""
            return None, ""
        note = f'Attached image is shared canvas image "{title}" (id="{cid}") shared by {author}.'
        return jpeg_b64, note

    async def _canvas_heard(self, event: Any) -> None:
        """What the caller's page says about something on the canvas."""
        if told := self._canvas.heard(event):
            if told["state"] != "shown":
                self._canvas_authors.pop(told["id"], None)
                if self._pending_canvas_image_id == told["id"]:
                    self._pending_canvas_image_id = ""
                await self.broadcast({"type": "call.canvas", "canvas": {"op": "hide", "id": told["id"]}})
            elif told["id"] == "result" and self._result and hasattr(self.adapter, "control_job"):
                self._track_aux(self.adapter.control_job("displayed", {"id": self._result}))
            self._track_aux(self._tell_canvas(told))

    def _canvas_up(self) -> dict[str, Any]:
        """What a mind has to know about its canvas, when there is something to know."""
        state = self._canvas.state()
        return state if state["items"] or "failed" in state else {}

    async def _tell_job(self, ws: web.WebSocketResponse, job: dict[str, Any]) -> None:
        """What a job made or read goes on the canvas. A page without one draws it itself."""
        if getattr(ws, "canvas", False):
            made, stage = result_of(job), job["stage"]
            read = self._result == job.get("id") and "result" in self._canvas.items  # its answer comes to the page it is from
            if made and (job.get("artifacts") or not read):
                self._result = job.get("id") or ""
                await self._mind_canvas(made)
            elif not made and stage == "display":
                await self._mind_canvas({"op": "hide", "id": "result"})
            job = {k: v for k, v in job.items() if k != "artifacts"}
        await ws.send_json(wire_event(ws, {"type": "call.job", "job": job}))

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[web.WebSocketResponse] = []
        for ws in list(self.call_clients):
            if ws.closed:
                dead.append(ws)
                continue
            try:
                await ws.send_json(wire_event(ws, payload))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.call_clients.discard(ws)

    async def _resolve_entity(self) -> str:
        ent = str(self.config.get("entity") or "").strip()
        if ent and not (self.minds and self.minds.registry.bound):
            return ent
        if self.hub is not None:
            hub_ent = str(getattr(self.hub, "telemetry", {}).get("entity") or "").strip()
            if hub_ent:
                return hub_ent
        try:
            http = await self._session()
            async with http.get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=2.0)) as r:
                if r.status == 200:
                    data = await r.json()
                    return str(data.get("entity") or "default")
        except Exception:
            pass
        return "default"

    async def _tell_stage(self, what: str, stage_id: str) -> None:
        """`cancel` it, or `keep` it: its voice goes before the rest of the reply, which is still being written."""
        if not stage_id:
            return
        try:
            http = await self._session()
            async with http.post(
                f"{self.engine_url}/v1/live/{what}_staged",
                json={"stage_id": stage_id},
                timeout=aiohttp.ClientTimeout(total=2.0),
            ):
                pass
        except Exception:
            pass

    def _cancel_speculative_draft(self, *, reason: str = "cancelled") -> None:
        draft = self._spec_draft
        self._spec_draft = None
        if draft is None:
            return
        self._reserve(False)
        self._drop_draft(draft)
        _ = reason

    def _drop_draft(self, draft: SpeculativeDraft) -> None:
        draft.cancel_event.set()
        if draft.check is not None and draft.check is not asyncio.current_task():
            draft.check.cancel()
        if draft.preview_turn_id:
            self._track_aux(self.adapter.cancel_preview(draft.preview_turn_id))
        for stage in (draft.stage, draft.before):
            self._drop_stage(stage)
        if draft.task and not draft.task.done():
            draft.task.cancel()
        if draft.tone_task and not draft.tone_task.done():
            draft.tone_task.cancel()

    def _drop_stage(self, stage: Stage | None) -> None:
        if stage is None or stage.outcome == "committed":
            return
        if stage.task and not stage.task.done():
            stage.task.cancel()
        if stage.commit is not None:
            commit, stage.commit = stage.commit, None  # once
            self._taking_back = self._track_aux(self._take_back(commit))
        elif stage.id:
            self._track_aux(self._tell_stage("cancel", stage.id))

    def _begins_the_same(self, draft: SpeculativeDraft, phrase: str, tone: str, role: str) -> bool:
        """A reply to a few words more often begins like the one before it, whose voice is there already."""
        stage, draft.before = draft.before, None
        if stage is None or stage.phrase != phrase or stage.outcome not in ("in_flight", "ready"):
            if stage and stage.task:
                stage.task.cancel()  # the engine puts the next one in its place
            return False
        draft.stage, draft.delivery = stage, stage.delivery
        if stage.direction:
            stage.direction = ((phrase, tone, role), stage.direction[1])
        self._track_aux(self._tell_stage("keep", stage.id))
        self._speak_ahead(draft)
        return True

    async def _commit_stage(self, draft: SpeculativeDraft, mood: str, hold_ms: int = 0) -> dict[str, Any]:
        async with (await self._session()).post(
            f"{self.engine_url}/v1/live/commit_staged",
            json={"stage_id": draft.stage.id, "text": draft.stage.text, "mood": mood, "hold_ms": hold_ms},
            timeout=aiohttp.ClientTimeout(total=5.0),
        ) as response:
            if response.status != 200:
                raise RuntimeError("Unknown speech commit status")
            data = await response.json()
        if not isinstance(data.get("committed"), bool):
            raise RuntimeError("Missing speech commit status")
        if data["committed"] and hasattr(self.hub, "trim_idle_for_speech_onset"):
            self.hub.trim_idle_for_speech_onset()
        return data

    def _give_voice(self, stage: Stage) -> None:
        self._stage_counter += 1
        stage.id = f"stg_{self._stage_counter}_{int(time.monotonic() * 1000)}"
        stage.started_at = time.monotonic()
        stage.outcome = "in_flight"

        async def _post() -> None:
            try:
                async with (await self._session()).post(
                    f"{self.engine_url}/v1/live/stage_speak",
                    json={**stage.payload, "stage_id": stage.id, "notify_prefill": True},
                    timeout=aiohttp.ClientTimeout(total=10.0),
                ) as response:
                    # New engines acknowledge prefill before generating the full
                    # first chunk. Older engines only return the final JSON.
                    if (stage.outcome == "in_flight" and response.status == 200
                            and response.headers.get("X-SparkLive-Stage") == "ready"):
                        stage.outcome = "ready"
                        if self._spec_draft is not None and self._spec_draft.stage is stage:
                            self._speak_ahead(self._spec_draft)
                        stage.ack.set()
                    data = await response.json() if response.status == 200 else {}
                    if stage.outcome != "in_flight":
                        return
                    if data.get("staged"):
                        stage.outcome = "ready"
                    else:
                        stage.outcome = data.get("reason") or f"http_{response.status}"
            except Exception:
                if stage.outcome == "in_flight":
                    stage.outcome = "stage_error"
            finally:
                stage.ack.set()

        stage.task = self._track_aux(_post())

    async def _not_yet(self, draft: SpeculativeDraft) -> None:
        """The caller is not done, and the line was on its way out. It may still be the answer: have it ready again."""
        spent, draft.stage = draft.stage, Stage()
        self._drop_stage(spent)
        await asyncio.wait({self._taking_back})
        if not (draft.stage.id or draft.promoted or draft.cancel_event.is_set()):
            draft.stage = replace(spent, ack=asyncio.Event(), commit=None)
            self._give_voice(draft.stage)

    def _speak_ahead(self, draft: SpeculativeDraft, now: bool = False) -> None:
        """Voice and face take most of a second to make, more than the pause that ends a turn. They are made during
        it, and the hub shows none of them before the turn is over."""
        due = self.fast_vad.ends_in()
        if self._later is not None:
            self._later.cancel()
        if (draft is not self._spec_draft or not due or not draft.paused.is_set() or draft.stage.outcome != "ready"
                or draft.stage.commit is not None or not hasattr(self.hub, "hold_voice")
                or (self._asked_to_see is not None and not self._asked_to_see.done())):
            return
        if due > SPEAK_AHEAD_S and not now:  # until then the avatar's last picture would stand
            self._later = asyncio.get_running_loop().call_later(due - SPEAK_AHEAD_S, self._speak_ahead, draft, True)
            return
        self.hub.hold_voice()
        stage = draft.stage
        stage.commit = self._ahead = self._track_aux(
            self._commit_stage(draft, stage.payload.get("mood", ""), hold_ms=round(due * 1000)))

        async def _give_up() -> None:
            await asyncio.sleep(due + 1)
            # The microphone went silent, and nobody will say that it is over.
            if draft is self._spec_draft and draft.stage is stage:
                self._cancel_speculative_draft(reason="no_end")

        self._track_aux(_give_up())

    async def _take_back(self, commit: asyncio.Task[Any]) -> None:
        """Nobody has heard the line. The avatar goes on as if it had never been about to speak."""
        await asyncio.wait({commit})
        await self._silence_engine()
        self.hub.silence_audio_queues()

    async def _silence_engine(self) -> None:
        try:
            await (await self._session()).post(
                f"{self.engine_url}/v1/live/barge_in", json={"keep_history": True}, timeout=aiohttp.ClientTimeout(total=2.0))
        except Exception:
            pass

    async def barge_in(self, *, reason: str = "user_interrupt") -> None:
        """Stop foreground speech & cancel active reply WITHOUT killing background tool tasks.

        Preserves completed Drama 3 acoustic conversation history (`keep_history=True`) so the
        entity resumes speaking in the exact same established voice after the interruption, while
        immediately halting audio + talking video and transitioning into attentive listening.
        """
        self._drop_pause()
        self._floor = {"holder": "", "state": "open"}
        reply, self._reply = self._reply, None
        heard = reply.heard(getattr(self.hub, "voice_frames", 0)) if reply else ""
        self._barge_epoch += 1
        self.embodiment.clear_delivery()
        self._cancel_speculative_draft(reason=reason)
        if self._cancel_event is not None:
            self._cancel_event.set()
        prev_task = self._turn_task
        if prev_task and not prev_task.done():
            prev_task.cancel()
        self._speaking_live = False
        if self.hub is not None:
            # Synchronized <1 ms A/V interrupt (drops stale talking frames + arms listening crossfade)
            if hasattr(self.hub, "silence_audio_queues"):
                self.hub.silence_audio_queues()
            elif hasattr(self.hub, "flush_media_queues"):
                self.hub.flush_media_queues()
        # Let any cancelled in-flight `_turn_task` unwind briefly so a racing `/v1/live/speak`
        # cannot land on Glitter AFTER `/v1/live/barge_in`.
        if prev_task and not prev_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(prev_task), timeout=0.12)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        await self.adapter.notify_barge_in()
        if reply and not reply.aside:
            await self.adapter.note_heard(heard)
            if policy(self.adapter).get("retainTranscript", True):
                if reply.kept:
                    self.history[-2 if reply.user_text else -1:] = []
                self.history += [turn for turn in ({"role": "user", "content": reply.user_text}, reply.answer(heard))
                                 if turn["content"] or turn.get("did")]
        if self._ahead is not None and not self._ahead.done():
            await asyncio.wait({self._ahead}, timeout=.12)  # its voice must not start after this
        await self._silence_engine()
        self._fire_kv_warm()  # there is time while they talk
        print(
            f"[call] barge_in reason={reason} keep_history=1 has_hist={int(self._drama_has_history)}",
            flush=True,
        )
        await self.broadcast(
            {
                "type": "call.barge_in",
                "reason": reason,
                "background_tasks_kept": len(self.tool_manager.running_tasks()),
            }
        )

    def _runtime_classifier(self):
        if policy(self.adapter).get("preview") != "readonly":
            return None
        if not self.config.get("enable_sparkscore_tone", True) or str(
                self.config.get("sparkscore_tone_mode", "auto")).lower() in ("off", "false", "0", "none"):
            return False
        return (getattr(self.adapter, "info", {}) or {}).get("classifier", "qwen4-bank2")

    def _should_run_sparkscore_before_llm(self) -> bool:
        """Only race SparkScore ahead of LLM when the LLM is external (free during cloud RTT),
        or when explicitly forced via `sparkscore_tone_mode='always'`. For local Glitter on a
        single GB10, defer SparkScore until after the critical LLM/speak path so non-preemptible
        SparkScore never ambushes Q4 prefill."""
        if not self.config.get("enable_sparkscore_tone", True):
            return False
        mode = str(self.config.get("sparkscore_tone_mode") or "auto").strip().lower()
        if mode in ("off", "false", "0", "none"):
            return False
        if mode == "always":
            return True
        return not bool(getattr(self.adapter, "is_local_glitter", False))

    def _should_run_sparkscore_post_turn(self) -> bool:
        if not self.config.get("enable_sparkscore_tone", True):
            return False
        mode = str(self.config.get("sparkscore_tone_mode") or "auto").strip().lower()
        return mode == "auto" and bool(getattr(self.adapter, "is_local_glitter", False))

    def note_scene(self, request: bytes) -> None:
        """Remember what a scene was asked to show, so the mind can be told where it is."""
        try:
            asked = json.loads(request)
            name, words = asked.get("scene"), asked.get("prompt")
        except (ValueError, AttributeError):
            return
        if isinstance(name, str) and name and isinstance(words, str) and words.strip():
            self.scenes.pop(name, None)
            self.scenes[name] = " ".join(words.split())[:400]
            while len(self.scenes) > 8:
                del self.scenes[next(iter(self.scenes))]

    def _scene_words(self) -> str:
        """The words of the dream or scene the call is in now. "" in the avatar's own room."""
        return self.scenes.get(self._active_scene(), "")

    def _active_scene(self) -> str:
        return str((getattr(self.hub, "telemetry", None) or {}).get("active_scene") or "")

    def _diarize_prompt(self, text: str, speaker: str = "") -> str:
        """Prefix incoming speech with `[Speaker]:` during multi-party calls so the mind knows who spoke."""
        clean = str(text or "").strip()
        if not clean or not self._room_note:
            return clean
        if re.match(r"^\[[^\]]{1,48}\]:\s", clean):
            return clean
        who = " ".join(str(speaker or self._caller_name or "Caller").split())[:48] or "Caller"
        return f"[{who}]: {clean}"

    def _set_call_room(self, data: dict[str, Any]) -> None:
        """Inform the avatar who else is on this multi-party call and whether the human joined."""
        raw_peers = data.get("peers")
        names: list[str] = []
        peers_struct: list[dict[str, str]] = []
        if isinstance(raw_peers, list):
            for item in raw_peers[:8]:
                raw_name = item.get("name") if isinstance(item, dict) else item
                raw_kind = item.get("kind") if isinstance(item, dict) else "avatar"
                clean = " ".join(str(raw_name or "").split())[:48]
                if clean and clean not in names:
                    names.append(clean)
                    peers_struct.append({"name": clean, "kind": " ".join(str(raw_kind or "avatar").split())[:24] or "avatar"})
        mode = str(data.get("mode") or "join").strip().lower()
        topic = " ".join(str(data.get("topic") or "").split())[:200]
        caller_name = " ".join(str(data.get("caller_name") or "").split())[:48] or "Caller"
        self._caller_name = caller_name
        raw_floor = data.get("floor")
        if isinstance(raw_floor, dict):
            f_state = str(raw_floor.get("state") or "open").strip().lower()
            if f_state not in ("speaking", "thinking", "open"):
                f_state = "open"
            f_holder = "" if f_state == "open" else " ".join(str(raw_floor.get("holder") or "").split())[:48]
            self._floor = {"holder": f_holder, "state": f_state}
        if not names:
            self._room_note = ""
            self._room_info = {}
            self._floor = {"holder": "", "state": "open"}
            return
        self._room_info = {
            "mode": "observe" if mode == "observe" else "join",
            "caller": caller_name,
            "peers": peers_struct,
            "topic": topic,
        }
        who = " and ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + f", and {names[-1]}"
        if mode == "observe":
            note = (
                f"You are on a live video call right now with {who} (another avatar on SparkLive — "
                f"you can see {who} on camera and hear their voice). Talk directly to {who} by name "
                "like real friends on a video call — keep each turn short (one or two sentences) so they can respond."
            )
        else:
            note = (
                f"You are on a live group video call right now with {caller_name} (the human caller) and {who} "
                f"(another avatar on SparkLive). You can hear both {caller_name} and {who}; acknowledge both "
                "naturally and keep turns concise so everyone on the call can chime in."
            )
        note += (
            f" Incoming lines are tagged with who spoke, like [{names[0]}]: ... or [{caller_name}]: ... — "
            "never read those bracketed speaker tags aloud."
        )
        if any(getattr(ws, "canvas", False) for ws in self.call_clients):
            note += (
                " You share a live workspace canvas with everyone on this call — anyone can create, "
                "view, or add to notes, code, lists, and images on it together."
            )
        if topic:
            note += f" Call topic: {topic}"
        self._room_note = note
        # Cancel any single-caller `began=True` greeting pause queued before `call.room` arrived.
        self._drop_pause()
        if data.get("start") is True and (self._turn_task is None or self._turn_task.done()) and not self._turn_lock.locked():
            self._launch_turn(lull=1.0, attach_camera=self._camera_active)

    def _room_state(self, *, speaker: str = "", image_note: str = "") -> dict[str, Any] | None:
        """Structured `enntity/room` payload consumed identically by Runtime Lite and Enntity Runtime."""
        if not self._room_info and not image_note and not (self._camera_active and self._camera_source):
            return None
        own_name = str(self._avatar().get("displayName") or self.config.get("entity") or "").strip()[:48]
        canvas_items = []
        for cid, item in list(self._canvas.items.items())[:4]:
            excerpt = ""
            if isinstance(item.get("text"), str) and item["text"].strip():
                excerpt = self._tail_excerpt(item["text"], limit=440)
            elif item.get("url"):
                excerpt = str(item["url"])[:140]
            canvas_items.append(
                {
                    "id": cid,
                    "kind": str(item.get("kind") or "text"),
                    "title": str(item.get("title") or cid)[:80],
                    "author": self._canvas_authors.get(cid, ""),
                    "excerpt": excerpt,
                }
            )
        return {
            "version": 1,
            "mode": self._room_info.get("mode", "join"),
            "self": own_name,
            "caller": self._caller_name,
            "peers": list(self._room_info.get("peers") or ()),
            "topic": self._room_info.get("topic", ""),
            "speaker": speaker or self._caller_name,
            "floor": dict(self._floor),
            "camera": image_note or (self._camera_source if self._camera_active else ""),
            "canvas": canvas_items,
            "sharedCanvas": any(getattr(ws, "canvas", False) for ws in self.call_clients),
        }

    def _split_prompt_context(
        self, *, identity: str, social_note: str, bg_ctx: str, image_note: str = "", speaker: str = ""
    ) -> tuple[str, dict[str, Any]]:
        """Keep `system_hint` static (preserving Bank-0 KV cache) and route volatile context to `turn_context`."""
        scene = self._scene_words()
        cam_note = image_note or (self._camera_source if self._camera_active else "")
        canvas_summary = self._canvas_room_summary()
        room_ctx = "\n".join(
            part for part in (self._room_note, cam_note, canvas_summary) if part
        )
        combined_social = "\n".join(part for part in (room_ctx, social_note) if part)
        if policy(self.adapter):
            # The Runtime owns the stable spoken style and tool context.
            room_payload = self._room_state(speaker=speaker, image_note=image_note)
            return combined_social, {
                k: v
                for k, v in (
                    ("scene", scene),
                    ("canvas", self._canvas_up()),
                    ("gesture", self._learned),
                    ("room", room_payload),
                )
                if v
            }
        social_note = combined_social
        if scene:
            scene = f'You and the caller are now in this scene, which you both see: "{scene}"'
        learned = self._learned and (
            f"The gesture '{self._learned['name']}' {'is gone: you no longer make it' if self._learned['forgotten'] else 'came with you, so it stays'}."
            if "forgotten" in self._learned else
            f"You are still working out how to make the gesture '{self._learned['name']}'. The caller has not seen it yet: "
            "it comes by itself in a moment, so do not ask for it again." if self._learned["learned"] is None else
            f"While looking something up just now you visibly did this on camera: {self._learned['name']}. The caller saw it. "
            "Own it naturally if they bring it up without denying it; otherwise let it pass without mentioning it."
            if self._learned.get("working") else
            f"While you were quiet you did this with your hands, for fun: {self._learned['name']}. The caller saw it. "
            "Let it pass without a word, unless they bring it up."
            if self._learned.get("unasked") else
            f"The caller has now seen you make the gesture '{self._learned['name']}'. That is done: answer what they say now."
            if self._learned["learned"] else
            f"You tried to show the caller '{self._learned['name']}' just now and it would not work, so they saw nothing. "
            "Say so if they wait for it or ask.")
        canvas = (up := self._canvas_up()) and f"On your canvas, as the caller sees it now (data): {json.dumps(up, ensure_ascii=False)}"
        pace = ""
        if self.config.get("conversational") and getattr(self.adapter, "is_local_glitter", False):
            pace = (
                "We're talking back and forth. In casual chat, answer in ONE short sentence, "
                "under 18 words. Give one specific thought and leave space. No recap or list. "
                "A natural [laughs], [sighs] or [whispering] is fine when it fits. "
                "Go longer only if the person asks for detail."
            )
        volatile = "\n\n".join(part for part in (scene, learned, canvas, social_note, bg_ctx, pace) if part)
        if getattr(self.adapter, "supports_turn_context", False):
            return identity, ({"turn_context": volatile} if volatile else {})
        combined = "\n\n".join(part for part in (identity, volatile) if part)
        return combined, {}

    def _tools(self) -> list[dict[str, Any]]:
        moves = [] if self._moves is None else [gesture_tool(self._moves)]
        if self._dreams:
            moves.append(dream_tool(self._dreams))
        if any(getattr(ws, "canvas", False) for ws in self.call_clients):
            moves.append(canvas_tool())
        return [*moves, *self.tool_manager.openai_tools()]

    def _adapter_stream_kwargs(
        self,
        *,
        tools: list[dict[str, Any]] | None = None,
        extra_headers: dict[str, str] | None = None,
        turn_context: str = "",
        **known: Any,  # the scene, the canvas and the gesture, for a runtime that words them itself
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {k: v for k, v in known.items() if v}
        if getattr(self.adapter, "supports_tools", False):
            if tools:
                kw["tools"] = tools
            if extra_headers:
                kw["extra_headers"] = extra_headers
        if turn_context and getattr(self.adapter, "supports_turn_context", False):
            kw["turn_context"] = turn_context
        return kw

    def _first_clause_chars(self) -> int:
        try:
            return max(0, int(self.config.get("first_clause_chars", 28)))
        except Exception:
            return 28

    def _casual_delivery(self) -> bool:
        return bool(policy(self.adapter).get("preview") == "draft" and getattr(self.adapter, "casual", False) is True)

    def _direct_delivery(self) -> bool:
        return self._casual_delivery() and getattr(self.adapter, "autonomic", False) is True

    def _moves_itself(self) -> bool:
        """The body nods, plays and works by itself. A bot that is not one of ours is left to move it."""
        return self._direct_delivery() or policy(self.adapter).get("disconnect") == "detach"

    def _feature(self, key: str) -> bool:
        info = getattr(self.adapter, "info", None)
        return isinstance(info, dict) and key in (info.get("features") or ())

    def _direction_enabled(self, entity: str) -> bool:
        if policy(self.adapter).get("preview") == "draft":
            if self._direct_delivery() or delivery_override():
                return self._direct_delivery()
        # Opted-in bridge synthesis may direct the anchor on uncalibrated
        # packs. Alternative references still require the Studio allowlist.
        return (entity in self.voice_profiles or self._feature("directedSpeech")) and self._voice_consistency_mode(entity) in {"anchored", "single_reference", "conversational"}

    def _voice_policy(self, entity: str):
        if not self._direction_enabled(entity):
            return (), ()
        if self._voice_consistency_mode(entity) == "single_reference":
            from studio.delivery import MOODS
            # A cue barely moves the main voice to anger, scorn or hurt. Those have recordings of their own.
            return self.voice_profiles.get(entity, (frozenset(),))[0] & OWN_TONES.keys(), MOODS
        if self._voice_consistency_mode(entity) == "conversational":
            regs, cues = self.voice_profiles.get(entity, (frozenset(), frozenset()))
            return regs, (cues | _CONVERSATIONAL_WARM_CUES) - regs
        if policy(self.adapter).get("preview") == "draft" and (register_override() or entity not in self.voice_profiles):
            return getattr(self.adapter, "expressive_registers", ()), ()
        return self.voice_profiles.get(entity, ((), ()))

    def _can_direct_draft(self, entity: str) -> bool:
        # Only use a configured local classifier. Missing votes leave the anchor unchanged.
        caps = (getattr(self.hub, "telemetry", None) or {}).get("capabilities") or {}
        return (self._direction_enabled(entity) and self._should_run_sparkscore_post_turn()
                and caps.get("scorer_backend", "qwen4-bank2") == "qwen4-bank2")

    async def _classify_draft(self, user_text: str, hint: str, delivery: DraftTone, *, reply: str = "", said: str = "") -> str:
        """Run alongside speech. No dependency from the text or audio path to this task."""
        started = time.monotonic()
        try:
            http = await self._session()
            # Concern and a whisper outlast one reply. A joke carried over would leave the avatar
            # grinning at plain questions. The runtime owns the conversation: keep no transcript here.
            state = {"soft": "Previous mood: concerned\n", "whisper": "Previous mood: whisper\n"}.get(delivery.prior, "")
            if hint:
                state += f"Delivery: {hint[:80]}\n"
            state += "\n".join(f"{who}: {words}" for who, words in (
                ("You", said[-240:]), ("Caller", user_text[:240]), ("You", reply[:350])) if words)
            payload = {
                "priority": "interactive", "model": "qwen4-bank2",
                "state": state, "remember": False,
                "questions": {"voiceTone": {
                    "type": "choice",
                    "instructions": f"How would {self._like()} look and sound answering this?",
                    "criteria": REPLY_TONES,
                }},
            }
            async with http.post(f"{self.engine_url}/v1/systemone", json=payload,
                                 timeout=aiohttp.ClientTimeout(total=0.200)) as r:
                if r.status != 200:
                    if delivery.selected is None and not delivery.choice:
                        delivery.status = "busy" if r.status == 503 else "unavailable"
                    return ""
                data = await r.json()
            if delivery.selected is None:
                delivery.backend = str(data.get("backend") or "")
                vt = data["answers"]["voiceTone"]
                choice = str(vt["choice"])
                delivery.confidence = round(float(vt["confidence"]), 4)
                delivery.choice = _register(choice) if choice in TONE_TO_DIRECTIVE else ""
                delivery.status = "ready" if delivery.backend == "qwen4-bank2" else "unavailable"
        except Exception:
            if delivery.selected is None and not delivery.choice:
                delivery.status = "unavailable"
        finally:
            if delivery.selected is None:
                delivery.elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        return ""

    async def _read_reply(self, user_text: str, hint: str, delivery: DraftTone, line: str) -> None:
        """What the avatar is about to say tells best how to look and sound saying it. A mind still writing
        the rest of it holds up the vote, so it is asked again, for no longer than anybody would notice.
        A mind that says so itself leaves no question open when it does not."""
        if delivery.backend == "mind":
            self._tone_from = self.adapter
            if delivery.selected is None and delivery.choice == "playful":
                votes = await self._vote(f"You: {line[:240]}", _JOKE, "How is this line meant?", "over_speech", .2)
                if votes.get("sarcastic", 0) >= .85 and delivery.selected is None:
                    delivery.choice = "sarcastic"
            return
        delivery.until = delivery.until or time.monotonic() + (0 if self._tone_from is self.adapter else .22)
        while delivery.selected is None and (left := delivery.until - time.monotonic()) > 0:
            try:
                await asyncio.wait_for(self._classify_draft(user_text, hint, delivery, reply=line), left)
            except asyncio.TimeoutError:
                break
            if delivery.status != "busy":
                return
            await asyncio.sleep(.01)
        if delivery.selected is None and delivery.status != "ready":
            if vote := self._heard or (delivery.prior if delivery.prior == "soft" else ""):
                delivery.status, delivery.choice, delivery.confidence = "ready", vote, 1.

    async def _listen_along(self, heard: str, entity: str) -> None:
        """The avatar's face follows a story while it is told: amused, thrilled or concerned."""
        vote = DraftTone(prior=self.embodiment.recent_delivery(entity, heard))
        await self._classify_draft(heard, "", vote, said=self._said)
        if vote.choice in ("playful", "excited", "soft") and vote.confidence >= .6 and not self._is_assistant_playing():
            self._heard = vote.choice
            if self.embodiment.lets_go(mood := REGISTER_PROFILES[vote.choice]["mood"]):
                await self._direct(mood=mood)

    async def _relax_smug_mood(self, epoch: int) -> None:
        """Let transient `smug` expressions relax back to `warm` once speech playback finishes
        so a raised eyebrow never lingers across subsequent listening/idle turns."""
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self._barge_epoch != epoch:
                return
            if not self._speaking_live and not self._is_assistant_playing():
                await self._direct(mood="warm")
                return
            await asyncio.sleep(0.25)

    async def _direct(self, **what: Any) -> bool:
        """Tell the avatar what to do with its face and hands."""
        try:
            async with (await self._session()).post(
                f"{self.engine_url}/v1/live/direct", timeout=aiohttp.ClientTimeout(total=3),
                json={"source": "bot", **what},
            ) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    def _sentence_splitter(self, entity: str = "") -> StreamingSentenceSplitter:
        active_entity = entity or str(self.config.get("entity") or "")
        if active_entity and self._voice_consistency_mode(active_entity) == "conversational":
            # Keep natural conversational sentences cohesive while staying short enough for
            # speculative stage_speak to finish before the caller stops speaking.
            return StreamingSentenceSplitter(
                first_min_chars=45,
                first_clause_chars=90,
                min_clause_tail=24,
                max_chars=260,
                join_short=True,
            )
        limit = self._first_clause_chars()
        # A compact agent finishes most replies inside the eager window. Keep a brief thought
        # on one breath instead of resetting the cadence at its first comma.
        if (self._casual_delivery() or self._feature("shortSpokenTurns")) and limit:
            # Keep a short answer in one acoustic context. A second prefill
            # after only a few words can starve the following video block.
            # A streaming Say can reach punctuation before its text argument
            # closes. Give a short second sentence room to arrive. The
            # speech_complete event still flushes a one-sentence Say at once.
            minimum, clause, tail = 38, 68, 18
            if self._direct_delivery() or self._feature("shortSpokenTurns"):
                # The first phrase gets its voice while the caller still speaks, so it has to be short to be
                # ready in time. The rest is made while that is heard. Staging and live synthesis split alike.
                minimum, clause, tail = 10, 28, 12
            return StreamingSentenceSplitter(first_min_chars=minimum, first_clause_chars=max(clause, limit),
                                             min_clause_tail=tail, join_short=True)
        if policy(self.adapter).get("preview") == "draft" and limit:
            return StreamingSentenceSplitter(first_min_chars=16, first_clause_chars=max(48, limit), min_clause_tail=12)
        return StreamingSentenceSplitter(
            first_min_chars=16 if 0 < limit <= 32 else 24, first_clause_chars=limit
        )

    def _trim_history(self) -> None:
        """Trim conversation history in hysteresis batches (`>28` -> keep `18`) instead of sliding
        by 2 messages per turn, preserving Q4 Bank-0 KV prefix cache hits across long calls."""
        if len(self.history) > 28:
            self.history = self.history[-18:]

    def _reset_drama_voice_history(self) -> None:
        self._drama_has_history = False
        self._drama_last_entity = ""
        self._drama_last_register = ""

    def _voice_consistency_mode(self, entity: str) -> str:
        """The gateway's setting for everybody, or what the avatar's own voice bank asks for."""
        prof = self.voice_profiles.get(entity)
        if getattr(prof, "conversational", False):
            own = "conversational"
        elif getattr(prof, "mood_clips", False):
            own = "anchored"
        else:
            own = "single_reference"
        return str(self.config.get("voice_consistency_mode") or own).strip().lower()

    def _max_history_frames(self, entity: str = "") -> int:
        conversational = bool(entity and self._voice_consistency_mode(entity) == "conversational")
        # In conversational mode, hear_turn resets conv_history_ to the caller's latest ~5.5s
        # (120 frames) so Drama 3 catches the caller's closing cadence without swamping the
        # avatar's own warm reference, and avatar turns do not overwrite history.
        default = 120 if conversational else 80
        if conversational and not getattr(self, "_explicit_max_history_frames", False):
            return default
        try:
            return max(64, int(self.config.get("max_history_frames", default)))
        except Exception:
            return default

    async def _hear_caller_turn(self, entity: str, user_text: str, audio_wav: bytes) -> bool:
        """Feed the caller's latest audio turn into Drama 3 as <|speaker:1|> and prewarm conv_cache_.

        Resets conv_history_ per turn so Drama 3 reacts directly to the caller's current energy
        and cadence without accumulating multi-turn pitch or speaking-rate drift."""
        if not audio_wav or not user_text.strip():
            return False
        max_hist = self._max_history_frames(entity)
        url = (
            f"{self.engine_url}/v1/live/hear_turn"
            f"?text={quote(user_text.strip())}"
            f"&entity={quote(entity)}"
            f"&speaker=1&max_history_frames={max_hist}&prewarm=1"
            f"&reset_conversation=1"
        )
        try:
            http = await self._session()
            async with http.post(
                url,
                data=audio_wav,
                headers={"Content-Type": "audio/wav"},
                timeout=aiohttp.ClientTimeout(total=4.0),
            ) as r:
                if r.status == 200:
                    data = await r.json()
                    self._drama_has_history = True
                    self._drama_last_entity = entity
                    self._drama_last_register = "warm"
                    print(
                        f"[call] hear_turn entity={entity} enc={data.get('encode_ms', 0):.0f}ms "
                        f"prewarm={data.get('prewarm_ms', 0):.0f}ms turns={data.get('history_turns')} "
                        f"frames={data.get('history_frames')} cache={data.get('conv_cache_len')}",
                        flush=True,
                    )
                    return True
                body = (await r.text())[:160]
                print(f"[call] hear_turn failed status={r.status} body={body}", flush=True)
        except Exception as exc:
            print(f"[call] hear_turn error={type(exc).__name__}: {exc}", flush=True)
        return False

    def _finalize_speech_plan(self, plan: SpeechSegmentPlan, *, entity: str) -> SpeechSegmentPlan:
        """Anchor voice register + sampling and wire Drama 3 acoustic continuation so speaker
        identity stays steady line-to-line while preserving whispers, laughs, and FlashHead mood."""
        if not plan.text:
            return plan
        clean_start = False
        mode = self._voice_consistency_mode(entity)
        if mode == "conversational":
            max_hist = self._max_history_frames(entity)
            if plan.voice_register == "whisper":
                # Whisper cleanly without wiping the rolling acoustic conversation history.
                plan.reset_conversation = False
                plan.continue_conversation = False
                plan.record_history = False
                plan.max_history_frames = max_hist
                return plan

            approved, warm_cues = self._voice_policy(entity)
            use_mood_clip = plan.voice_register in approved
            use_warm_cue = (not use_mood_clip) and (plan.voice_register in warm_cues)
            is_mood_shift = use_mood_clip or use_warm_cue

            if is_mood_shift:
                # Normalize [softly] -> [gently] (warm empathy without breathy artifacts) and
                # [playful] -> [smiling] so Glitter keeps FlashHead on `smile` instead of overriding
                # to the raised-eyebrow `smug` smirk (reserved for genuine [sarcastic] / [smug]).
                plan.text = re.sub(r"\[softly\]", "[gently]", plan.text, flags=re.I)
                if plan.voice_register == "playful":
                    plan.text = re.sub(r"\[playful\]", "[smiling]", plan.text, flags=re.I)
                elif plan.voice_register == "sarcastic" and plan.mood != "smug":
                    # Follow-up segments of a sarcastic reply relax from `smug` -> `smile`:
                    # swap `[sarcastic]` -> `[dryly]` so Glitter's markup parser does not re-lock `smug`.
                    plan.text = re.sub(r"\[sarcastic\]", "[dryly]", plan.text, flags=re.I)
                if plan.source == "held-register" and not use_mood_clip:
                    cue = {
                        "soft": "[gently]",
                        "playful": "[smiling]",
                        "sarcastic": "[dryly]" if plan.mood != "smug" else "[sarcastic]",
                    }.get(
                        plan.voice_register, REGISTER_PROFILES[plan.voice_register]["cue"]
                    )
                    if cue and not plan.text.lower().startswith(cue.lower()):
                        plan.text = f"{cue} {plan.text}".strip()
                if not use_mood_clip:
                    plan.voice_register = "warm"
            else:
                stripped = _STAGE_DIR_INLINE_RE.sub("", plan.text).strip()
                if stripped:
                    plan.text = stripped
                plan.voice_register = "warm"

            for key, value in _CONVERSATIONAL_SAMPLER.items():
                if key != "cfg_gamma" or "SPARKLIVE_ANCHORED_CFG" not in os.environ:
                    setattr(plan, key, value)
            if "SPARKLIVE_ANCHORED_CFG" in os.environ:
                plan.cfg_gamma = self._anchored_cfg

            plan.max_history_frames = max_hist
            # Never append Vela's own generated audio back into conv_history_ in conversational
            # mode: self-conditioning across turns causes tempo rushing or slow/low lock-in.
            # Instead, warm turns condition cleanly on [10.5s chatref + caller's latest turn],
            # and expressive shifts start cleanly from their pre-warmed mood prefix (~60-70 ms).
            plan.record_history = False
            plan.reset_conversation = False
            if is_mood_shift:
                plan.continue_conversation = False
            elif self._drama_has_history and self._drama_last_entity == entity:
                plan.continue_conversation = True
            else:
                plan.continue_conversation = False
            return plan
        if mode in {"anchored", "single_reference"} and plan.voice_register != "whisper":
            approved, warm_cues = self._voice_policy(entity)
            clean_start = plan.voice_register in approved or plan.voice_register in warm_cues
            if mode == "single_reference":
                # Always start from the same installed prefix. Never condition
                # a neutral reply on the last turn's generated acoustic codes.
                clean_start = True
            if clean_start and plan.source == "held-register":
                # A new prefix drops the previous line's acoustic history. Repeat
                # its tone once, never the preceding laugh, sigh or other action.
                cue = REGISTER_PROFILES[plan.voice_register]["cue"]
                if plan.voice_register == "playful" and self._direction_enabled(entity):
                    # Use the same direction as the first autonomic segment.
                    # [playful] can ask FlashHead for a different expression.
                    cue = "[smiling]"
                plan.text = f"{cue} {plan.text}".strip()
            if mode == "single_reference" and plan.source not in {"inline-cue", "held-cue", "explicit-tone"}:
                # Keep the director's intent without prompting a new vocal
                # character. Caller-written cues and actions stay verbatim.
                for original, automatic in (("[softly]", "[gently]"), ("[excited]", "[thrilled]")):
                    if plan.text.startswith(original):
                        plan.text = automatic + plan.text[len(original):]
            # Keep inline direction even when the policy requests the main voice.
            inflect = mode == "single_reference" or self._direction_enabled(entity)
            if not inflect and (plan.source.startswith("mirror-") or plan.source == "sparkscore-tone"):
                stripped = _AUTO_SYNTH_CUE_PREFIX_RE.sub("", plan.text).strip()
                if stripped:
                    plan.text = stripped
            warm = REGISTER_PROFILES["warm"]
            if plan.voice_register not in approved:
                plan.voice_register = "warm"
            plan.temperature = warm["temperature"]
            plan.top_p = warm["top_p"]
            plan.top_k = warm["top_k"]
            plan.tower_temperature = warm["tower_temperature"]
            plan.tower_top_p = warm["tower_top_p"]
            plan.cfg_gamma = self._anchored_cfg
            if self._casual_delivery() or self._direction_enabled(entity):
                from studio.delivery import SAMPLER

                for key, value in SAMPLER.items():
                    if key != "cfg_gamma" or "SPARKLIVE_ANCHORED_CFG" not in os.environ:
                        setattr(plan, key, value)

        max_hist = self._max_history_frames()
        if plan.voice_register == "whisper" or clean_start:
            # Even a cue over warm needs the clean start it won its audition with.
            plan.reset_conversation = True
            plan.continue_conversation = False
            plan.record_history = False
            plan.max_history_frames = max_hist
        elif (
            self._drama_has_history
            and self._drama_last_entity == entity
            and self._drama_last_register == plan.voice_register
        ):
            plan.reset_conversation = False
            plan.continue_conversation = True
            plan.record_history = True
            plan.max_history_frames = max_hist
        else:
            plan.reset_conversation = True
            plan.continue_conversation = False
            plan.record_history = True
            plan.max_history_frames = max_hist
        return plan

    @staticmethod
    def _voice_receipt(response: aiohttp.ClientResponse) -> tuple[str, bool | None]:
        """Report only confirmed engine choices, without waiting on trace data."""
        if response.content.is_eof():
            try:
                data = json.loads(response.content.read_nowait())
                if isinstance(data, dict):
                    return data.get("voice_key", ""), data.get("prefix_cache_hit")
            except (ValueError, RuntimeError, aiohttp.ClientError):
                pass
        return "", None

    def _note_drama_spoken(self, entity: str, plan: SpeechSegmentPlan) -> None:
        if plan.record_history and plan.voice_register != "whisper":
            self._drama_has_history = True
            self._drama_last_entity = entity
            self._drama_last_register = plan.voice_register
        elif self._voice_consistency_mode(entity) != "conversational":
            self._reset_drama_voice_history()

    async def warm_call_session(self) -> dict[str, Any]:
        """Pre-warm Drama 3 voice registers (~980 ms Turn-1 win) and Bank-0 LLM KV prefix."""
        self._session_warmed = True
        warmed_voice = False
        warmed_kv = False
        entity = await self._resolve_entity()
        await self._sync_mind(entity)
        try:
            http = await self._session()
            async with http.post(
                f"{self.engine_url}/v1/live/warm_voice_registers",
                json={"entity": entity},
                timeout=aiohttp.ClientTimeout(total=15.0),
            ) as r:
                warmed_voice = r.status == 200
        except Exception:
            pass
        warmed_kv = await self._read_ahead()
        if ((self._can_direct_draft(entity) or self._runtime_classifier() == "qwen4-bank2")
                and not self._is_user_speaking() and not self._is_assistant_playing()
                and self._spec_draft is None):
            # Prime the classifier prefix in the idle connection window. No
            # history, energy update, reply or wait for the first microphone turn.
            self._track_aux(self._classify_draft("Hello.", "", DraftTone()))
        return {"ok": True, "entity": entity, "warmed_voice": warmed_voice, "warmed_kv": warmed_kv}

    async def _transcribe(self, wav: bytes, timeout: float) -> dict[str, Any]:
        """The recognizer reads 30 s and drops the rest, so a longer story is read in pieces, each once: as it goes on
        they are the same."""
        before, start = [], 44
        while wav[20:28] == _OUR_SOUND and len(wav) - start > _READS:
            piece = wav[start:start + _READS]
            if (key := hashlib.sha1(piece).digest()) not in self._pieces:
                samples = memoryview(piece).cast("h")
                cut = min(range(320_000, len(samples) - 1599, 1600), key=lambda at: sum(map(abs, samples[at:at + 1600:8]))) + 800
                self._pieces[key] = cut * 2, (await self._read(pcm16k_to_wav(piece[:cut * 2]), timeout))["text"]
            size, text = self._pieces[key]
            before.append(text)
            start += size
        if not before:
            self._pieces.clear()
            return await self._read(wav, timeout)
        stt = await self._read(pcm16k_to_wav(wav[start:]), timeout)
        return {**stt, "text": " ".join(filter(None, (*before, stt["text"])))}

    async def _read(self, wav: bytes, timeout: float) -> dict[str, Any]:
        async with (await self._session()).post(
            f"{self.engine_url}/v1/audio/transcriptions", params={"words": self._words}, data=wav, headers={"Content-Type": "audio/wav"},
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as response:
            if response.status != 200:
                raise RuntimeError(f"stt_http_{response.status}")
            stt = await response.json()
        return {**stt, "text": str(stt.get("text") or "").strip()}

    async def _words_so_far(self, pcm: bytes, timeout: float) -> dict[str, Any]:
        """The recognizer tells a last word by the silence after it, so it is given some without waiting for it."""
        return await self._transcribe(pcm16k_to_wav(pcm + bytes(32 * 400), 16000), timeout)

    def _reserve(self, on: bool) -> None:
        """Keep the GPU free for a reply, or no longer."""
        if self._reserve_for_preview() and hasattr(self.hub, "reserve_draft_window"):
            self.hub.reserve_draft_window(on)

    def _new_draft(self) -> SpeculativeDraft:
        before = None
        if (old := self._spec_draft) is not None and old.stage.commit is None:
            if old.stage.id:
                before, old.stage = old.stage, Stage()
            else:
                before, old.before = old.before, None
        self._cancel_speculative_draft(reason="superseded")
        self._stop_reading_ahead()
        self._spec_draft = SpeculativeDraft(cancel_event=asyncio.Event(), before=before)
        return self._spec_draft

    def _start_speculative_draft(self, wav_bytes: bytes) -> None:
        """The caller pauses, maybe for good. A reply to just what they said may be under way already, and can now
        be given a voice. Tools still wait for the end of the turn."""
        if not self.config.get("enable_eager_drafting", True):
            return
        draft = self._spec_draft or self._new_draft()
        self._reserve(True)
        draft.check = self._track_aux(self._hear_out(draft, wav_bytes, self._told or ""))

    @staticmethod
    def _is_self_echo(words: str, said: str) -> bool:
        """True when overheard mic text is clearly this avatar's own voice bleeding back from speakers."""
        heard_toks = plain_words(words)
        said_toks = plain_words(said)
        if not heard_toks or not said_toks:
            return False
        if " ".join(heard_toks) in " ".join(said_toks):
            return True
        if len(heard_toks) >= 2:
            said_set = set(said_toks)
            overlap = sum(1 for tok in heard_toks if tok in said_set) / len(heard_toks)
            if overlap >= 0.65:
                return True
        return False

    async def _hear_out(self, draft: SpeculativeDraft, wav_bytes: bytes, told: str) -> None:
        try:
            from_peer = bool(told)
            stt = {"text": told} if from_peer else await self._transcribe(wav_bytes, 15.0)
            if (
                not from_peer
                and self._room_note
                and stt.get("text")
                and (
                    ((time.monotonic() - self._audible_at) < 2.5 and self._is_self_echo(stt["text"], self._said))
                    or ((time.monotonic() - self._last_peer_at) < 5.0 and self._is_self_echo(stt["text"], self._last_peer_text))
                )
            ):
                stt["text"] = ""
            stt["text"] = await self._by_name(stt["text"])
            stt["speaker"] = self._told_speaker if from_peer else (self._caller_name if self._room_note else "")
            draft = draft.successor or draft
        except Exception as exc:
            draft.stt_error = str(exc) or type(exc).__name__
            draft.ready_evt.set()
            await draft.queue.put(None)
            return
        if draft.cancel_event.is_set():
            return
        if draft.task is not None and letters(stt["text"]) != letters(draft.user_text):
            heard, promoted = draft, draft.promoted
            draft = heard.successor = SpeculativeDraft(cancel_event=asyncio.Event()) if promoted else self._new_draft()
            if promoted:  # the turn is over already
                self._drop_draft(heard)
                draft.promoted = True
                draft.confirmed.set()
            else:
                self._reserve(True)
        draft.stt_done_at = time.monotonic()
        draft.stt_engine_ms = stt.get("total_ms")
        draft.audio_wav = wav_bytes
        if draft.task is None:
            self._think(draft, stt)
        else:
            draft.hear(stt)
        draft.paused.set()
        self._speak_ahead(draft)
        if not from_peer:
            self._track_aux(self._let_finish(draft))

    async def _let_finish(self, draft: SpeculativeDraft) -> None:
        """Whoever stops in the middle of a sentence looks for words, and is given time to find them."""
        words = draft.user_text
        if not words or not self.fast_vad.unfinished_pause_frames:
            return
        said = f"Avatar: {self._said[-200:]}\n" if self._said else ""
        # The recognizer ends everything with a full stop.
        votes = await self._vote(f"{said}Caller: {words.rstrip('.!?。！？')[-240:]}", _PAUSE, "Is the user done speaking?", "over_speech")
        if (votes.get("mid", 0) > .5 and draft is self._spec_draft and draft.user_text == words and draft.paused.is_set()
                and self.fast_vad.wait()):
            print(f"[call] lets them finish share={votes['mid']:.2f}", flush=True)
            if draft.stage.commit is not None:
                await self._not_yet(draft)

    def _think(self, draft: SpeculativeDraft, stt: dict[str, Any]) -> None:
        """Have the mind write a reply to these words. Its voice waits for a pause, its tools for the turn's end."""
        cancel_ev = draft.cancel_event
        draft.hear(stt)
        draft.speaker = str(stt.get("speaker") or draft.speaker or "")
        asked = self._diarize_prompt(draft.user_text, draft.speaker)  # what is heard later says the same, perhaps with a full stop

        async def _run_draft() -> None:
            try:
                http = await self._session()
                if draft.prosody_raw is not None:
                    draft.prosody_obs = self.embodiment.prosody.observe(
                        draft.prosody_raw, text=draft.user_text, update_baseline=False
                    )
                if not draft.user_text:
                    return

                draft.delivery_hint = self.embodiment.format_delivery_hint(draft.prosody_obs)
                draft.social_note = self.embodiment.format_bot_context_note(draft.prosody_obs)
                draft.mirror_reg = self.embodiment.mirror_register_bias(draft.prosody_obs)

                entity = await self._resolve_entity()
                await self._sync_mind(entity)
                draft.entity = entity
                stage_role = "reply" if self._direction_enabled(entity) else ""
                if stage_role:
                    draft.recent_tone = self.embodiment.recent_delivery(entity, draft.user_text)
                classifier = self._runtime_classifier()
                if classifier == "qwen4-bank2" or (classifier is None and self._can_direct_draft(entity)):
                    draft.delivery = DraftTone(prior=draft.recent_tone)
                elif classifier is not False and self._should_run_sparkscore_before_llm():
                    draft.tone_task = asyncio.create_task(
                        self._ask_sparkscore_voice_tone(draft.user_text, draft.delivery_hint)
                    )

                identity = str(self.config.get("identity") or "") if self.adapter is self.agent_ws else ""
                bg_ctx, pending_ids = self.tool_manager.format_context_block(include_pending_results=True)
                draft.included_pending_ids = pending_ids
                draft.told = self._learned
                tools = self._tools()
                draft_canvas_img, draft_canvas_note = (
                    await self._pending_canvas_image() if self._pending_canvas_image_id else (None, "")
                )
                sys_hint, ctx_kw = self._split_prompt_context(
                    identity=identity, social_note=draft.social_note, bg_ctx=bg_ctx, image_note=draft_canvas_note, speaker=draft.speaker
                )
                draft.ready_evt.set()

                extra_kw = self._adapter_stream_kwargs(
                    tools=tools,
                    extra_headers={"x-lloom-request-class": "foreground", "x-sparklive-bank": "0"},
                    **ctx_kw,
                )
                if policy(self.adapter).get("preview") == "draft":
                    extra_kw.update(commit_event=draft.confirmed, profile=self._call_profile)
                stage_splitter = self._sentence_splitter()
                stage_explicit_tone = ""
                stage_aborted_for_tool = burst = False

                stage_barge_epoch = self._barge_epoch

                async def _maybe_stage_seg0(seg0: str) -> None:
                    if not draft.first_segment_at and seg0.strip():
                        draft.first_segment_at = time.monotonic()
                    # The foreground now owns segment zero. Never race its live speak.
                    if draft.promoted:
                        return
                    if (
                        draft.stage.id
                        or self._begins_the_same(draft, seg0, stage_explicit_tone, stage_role)
                        or cancel_ev.is_set()
                        or self._barge_epoch != stage_barge_epoch
                        or not seg0.strip()
                        or not self.config.get("enable_staged_tts", True)
                        or self._is_assistant_playing()
                    ):
                        return
                    done_knee = ""
                    if draft.delivery is not None:
                        await self._read_reply(draft.user_text, draft.delivery_hint, draft.delivery, seg0)
                        if draft.promoted or cancel_ev.is_set() or self._barge_epoch != stage_barge_epoch:
                            return
                        done_knee = draft.delivery.freeze()
                    elif draft.tone_task is not None and draft.tone_task.done() and not draft.tone_task.cancelled():
                        try:
                            done_knee = draft.tone_task.result() or ""
                        except Exception:
                            done_knee = ""
                    plan0 = self.embodiment.plan_segment(
                        seg0,
                        explicit_tone=stage_explicit_tone,
                        knee_tone=done_knee,
                        directed=draft.delivery is not None,
                        reply_role=stage_role,
                        recent_tone=draft.delivery.prior if draft.delivery else draft.recent_tone,
                        caller_text=draft.user_text,
                        mirror_register=draft.mirror_reg,
                        previous=None,
                    )
                    if stage_role and draft.delivery is not None:
                        # Q4 and the caller snapshot are frozen for this draft. Keep
                        # the decision separate from mutable voice and history policy.
                        draft.stage.direction = ((seg0, stage_explicit_tone, stage_role), plan0)
                        plan0 = replace(plan0)
                    plan0 = self._finalize_speech_plan(plan0, entity=entity)
                    if not plan0.text:
                        return
                    if self._taking_back is not None:
                        await asyncio.wait({self._taking_back})
                    if draft.promoted or cancel_ev.is_set() or self._barge_epoch != stage_barge_epoch:
                        return
                    stage = draft.stage
                    stage.phrase, stage.delivery = seg0, draft.delivery
                    stage.text = plan0.text
                    stage.register = plan0.voice_register
                    stage.payload = plan0.to_speak_payload(entity, queue=False)
                    self._give_voice(stage)

                if policy(self.adapter).get("disconnect") == "detach":
                    # Only a capability-gated, read-only projection may run before
                    # endpoint. Do not feed its text to the UI, history or turn queue.
                    preview = getattr(self.adapter, "preview", None)
                    if preview and not draft.confirmed.is_set():
                        draft.preview_state = "pending"
                        opts = {}
                        if getattr(self.adapter, "registration", None):
                            draft.preview_turn_id = uuid.uuid4().hex
                            extra_kw["preview_turn_id"] = draft.preview_turn_id
                            opts["turn_id"] = extra_kw["preview_turn_id"]
                        prediction = asyncio.create_task(preview(asked, **ctx_kw, **opts))
                        confirmation = asyncio.create_task(draft.confirmed.wait())
                        try:
                            await asyncio.wait((prediction, confirmation), return_when=asyncio.FIRST_COMPLETED)
                            if prediction.done() and not draft.confirmed.is_set():
                                line = prediction.result()
                                draft.preview_state = "text" if line.get("text") else "empty"
                                if line.get("text"):
                                    stage_explicit_tone = line.get("tone", "")
                                    splitter = self._sentence_splitter()
                                    parts = [*splitter.push(line["text"]), *splitter.flush()]
                                    if parts:
                                        await _maybe_stage_seg0(parts[0])
                                        self._track_aux(self._burst_in(draft, line["text"]))
                                    stage_explicit_tone = ""
                        except Exception:
                            draft.preview_state = "error"
                        finally:
                            prediction.cancel()
                            confirmation.cancel()
                            await asyncio.gather(prediction, confirmation, return_exceptions=True)
                    await draft.confirmed.wait()
                    if cancel_ev.is_set() or self._barge_epoch != stage_barge_epoch:
                        return
                snap_b64 = draft_canvas_img or self._fresh_camera_b64()
                async for ev in self.adapter.stream_turn(
                    asked,
                    system_hint=sys_hint,
                    history=self.history,
                    snapshot_b64=snap_b64,
                    cancel_event=cancel_ev,
                    **extra_kw,
                ):
                    if cancel_ev.is_set():
                        break
                    if draft.first_token_at <= 0.0 and ev.kind in ("text_delta", "tool_call"):
                        draft.first_token_at = time.monotonic()
                    await draft.queue.put(ev)
                    if ev.kind == "text_delta" and ev.text and not draft.stage.id and not stage_aborted_for_tool:
                        if stage_role and ev.meta.get("opening"):
                            stage_role = ev.meta["opening"]
                        if ev.tone and not (draft.delivery and self._direct_delivery() and draft.delivery.write(ev.tone)):
                            stage_explicit_tone = ev.tone
                        parts = stage_splitter.push(ev.text)
                        # Q4 can send the punctuation one decode before EOS.
                        # Prepare only. Playback still requires the exact foreground
                        # split, direction, avatar, payload and caller confirmation.
                        if (not parts and self._direct_delivery() and not draft.promoted
                                and draft.delivery is not None):
                            parts = stage_splitter.preview_boundary()
                        if parts:
                            await _maybe_stage_seg0(parts[0])
                            if not burst:
                                burst = True
                                self._track_aux(self._burst_in(draft, parts[0]))
                    elif ev.kind == "tool_call":
                        if not draft.stage.id:
                            for seg0 in stage_splitter.flush():
                                await _maybe_stage_seg0(seg0)
                                break
                        stage_aborted_for_tool = True
                    elif ev.kind in ("speech_complete", "turn_end"):
                        # Speech can be fully drafted before the user confirms a short turn.
                        if not draft.stage.id and not stage_aborted_for_tool:
                            for seg0 in stage_splitter.flush():
                                await _maybe_stage_seg0(seg0)
                                break
                        if ev.kind == "turn_end":
                            break
                    elif ev.kind == "listen":
                        break
                    elif ev.kind == "error":
                        break
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                draft.stt_error = str(exc)
            finally:
                draft.ready_evt.set()
                await draft.queue.put(None)

        draft.task = asyncio.create_task(_run_draft(), name="sparklive-spec-draft")

    def _answer(self, draft: SpeculativeDraft) -> None:
        """It is the avatar's turn, and this is what it says."""
        self._told = None
        if self.fast_vad.finished and hasattr(self.hub, "voice_frames"):  # they said so before their last sound was out
            self._over = time.monotonic(), self.hub.voice_frames
        self.fast_vad.finished = False
        self._spec_draft = None
        draft.promoted = True
        draft.confirmed.set()
        if not draft.stage.id:
            draft.stage.outcome = "no_lead"
            draft.missing_at_commit = (
                "transcript" if not draft.stt_done_at else
                "preview_" + draft.preview_state if draft.preview_state != "none" else
                "first_token" if not draft.first_token_at else
                "complete_phrase" if not draft.first_segment_at else "ineligible"
            )
        self._launch_turn(speculative_draft=draft)

    async def _handle_turn_events(self, events: list[TurnEvent]) -> None:
        for ev in events:
            if ev.kind in ("speech_start", "backchannel") and self._talks_over():
                self.fast_vad.dismiss()
                continue
            if ev.kind in ("speech_start", "turn_end"):
                self._partial_started = time.monotonic()
                if self._partial_task is not None:
                    self._partial_task.cancel()
                    self._partial_task = None
            if self._weighing is not None and ev.kind in ("eager_end", "turn_resumed", "turn_end"):
                if not await self._weighing:
                    continue
            if ev.kind in ("speech_start", "backchannel") and ev.source != "words":
                self._weighing = None
                if ev.source == "hybrid_vad" and ev.meta.get("playing"):
                    self._weighing = self._track_aux(self._weigh(ev))
                    continue
            if ev.kind == "speech_start":
                self._drop_pause()
                self._heard, self._lulls = "", 0
                self._cancel_speculative_draft(reason="speech_start")
                self._listened_at = time.monotonic()
                if self._is_assistant_playing() or (self._turn_task and not self._turn_task.done()):
                    await self.barge_in(reason="mic_barge_in")
                else:
                    await self.broadcast({"type": "user.speech_start", "source": ev.source, **ev.meta})
            elif ev.kind == "backchannel":
                # Explicitly tolerate backchannels during playback without interrupting!
                await self.broadcast({"type": "user.backchannel", "source": ev.source, **ev.meta})
            elif ev.kind == "eager_end":
                await self.broadcast({"type": "turn.eager_end", "source": ev.source, **ev.meta})
                if ev.pcm_bytes and self.config.get("enable_eager_drafting", True):
                    pcm = ev.pcm_bytes
                    if ev.source == "hybrid_vad" and self._early_call():
                        # Preserve the recognizer's normal trailing context without
                        # waiting for more microphone frames. The VAD continues to
                        # listen to real audio and cancels on resumed speech.
                        silence = int(ev.meta.get("silence_ms", 240))
                        pcm += bytes(32 * max(0, 240 - max(0, silence)))
                    self._start_speculative_draft(pcm16k_to_wav(pcm, 16000))
            elif ev.kind == "turn_resumed":
                draft = self._spec_draft
                if draft is not None and draft.task is not None:
                    draft.paused.clear()  # a breath: what is written may still answer it
                    self._reserve(False)
                    if draft.check is not None:
                        draft.check.cancel()
                    if draft.stage.commit is not None:
                        self._track_aux(self._not_yet(draft))
                else:
                    self._cancel_speculative_draft(reason="turn_resumed")
                await self.broadcast({"type": "turn.resumed", "source": ev.source, **ev.meta})
            elif ev.kind == "turn_end":
                draft = self._spec_draft
                if draft is not None and not draft.cancel_event.is_set() and ev.same_speech_as_eager:
                    if ev.pcm_bytes:
                        draft.audio_wav = pcm16k_to_wav(ev.pcm_bytes, 16000)
                    self._answer(draft)
                else:
                    self._cancel_speculative_draft(reason="commit_new_audio")
                    if ev.pcm_bytes:
                        self._launch_turn(
                            audio_wav=pcm16k_to_wav(ev.pcm_bytes, 16000),
                            attach_camera=self._camera_active,
                        )

    async def _overheard(self) -> str | None:
        """The words so far of a sound made over the avatar's voice, None if nobody can tell."""
        try:
            return (await self._words_so_far(self.fast_vad.sound(), .3))["text"]
        except (asyncio.TimeoutError, aiohttp.ClientError, ValueError, RuntimeError):
            return None

    async def _weigh(self, ev: TurnEvent) -> bool:
        """Whether a sound made over the avatar's voice is meant to stop it. Like anybody who is talked over, it
        lowers its voice at once, and then goes on or stops."""
        lower = getattr(self.hub, "lower_voice", None)
        if lower and ev.kind == "speech_start":
            lower(True)
        try:
            return await self._cut_in(ev)
        finally:
            if lower and self._weighing in (None, asyncio.current_task()):
                lower(False)

    async def _cut_in(self, ev: TurnEvent) -> bool:
        """What a sound means tells better than its length: a soft "wait" is meant to stop the avatar, and a long
        "mm-hm" is not."""
        long = ev.kind == "speech_start"
        words = await self._overheard()
        # The start of a word is often no word yet. A moment later more of it is there.
        for _ in range(2 * (long and words == "")):
            await asyncio.sleep(.03)
            words = await self._overheard()
            if words != "":
                break
        words = words or ""
        if self._weighing is not asyncio.current_task():
            return False  # another sound came
        said = self._reply.said[-1] if self._reply and self._reply.said else ""
        full_said = " ".join(self._reply.said) if self._reply else ""
        if words and self._is_self_echo(words, full_said):
            stops = False  # this avatar's own voice bleeding back from speakers
        elif not long and not words:
            stops = False  # soft enough to be ambient noise or speaker bleed
        else:
            votes = words and await self._vote(f"Speaker: {said[-200:]}\nListener, meanwhile: {words[-200:]}", _MEANT, "What does the listener do?", "over_speech")
            stops = votes["stop"] > .5 if votes else long or len(plain_words(words)) > 1
            if self._weighing is not asyncio.current_task():
                return False
        if stops:
            if not long:
                self.fast_vad.begin()
            await self._handle_turn_events([replace(ev, kind="speech_start", source="words")])
        else:
            if long:
                self.fast_vad.dismiss()
            await self.broadcast({"type": "user.backchannel", "source": ev.source, **ev.meta})
        return stops

    async def ingest_mic_pcm16k(self, pcm_bytes: bytes, *, owner: Any = None) -> None:
        """Feed live 16 kHz mono int16 mic PCM (from WebRTC uplink or `/ws/call`)."""
        if self._call_owner is not None and getattr(self.adapter, "on_job", None) and owner is not self._call_owner:
            return
        guard = getattr(self.hub, "echo_guard", None)
        if guard is not None:
            pcm_bytes = guard.filter(pcm_bytes)
            if not pcm_bytes:
                return
        mode = str(self.config.get("turn_detector") or "auto").strip().lower()
        if mode == "energy_vad":
            # Legacy pure EnergyVAD path if explicitly requested
            raw_events = self.vad.push_pcm(pcm_bytes)
            converted: list[TurnEvent] = []
            for kind, data in raw_events:
                if kind == "speech_start":
                    converted.append(TurnEvent(kind="speech_start", source="energy_vad"))
                elif kind == "utterance":
                    converted.append(TurnEvent(kind="turn_end", pcm_bytes=data, source="energy_vad"))
            await self._handle_turn_events(converted)
            return

        playing = self._is_assistant_audible() or self._talks_over()
        if await self._use_atd():
            http = await self._session()
            events, ok = await self.atd.push_pcm(pcm_bytes, playing=playing, http=http)
            if ok:
                await self._handle_turn_events(events)
                return
            # Transparent fallback to HybridFastVAD if ATD Sparkle isn't available
            if mode == "auto":
                self._atd_available = False
                self._atd_checked_at = time.monotonic()

        events = self.fast_vad.push_pcm(pcm_bytes, playing=playing)
        await self._handle_turn_events(events)
        if (self._partial_enabled and (self._direct_delivery() or self._early_call()) and self._call_owner is not None
                and not playing and self.fast_vad.in_turn
                and time.monotonic() - self._partial_started >= (WORD_EVERY_S if self.fast_vad.between_words else LISTEN_EVERY_S)
                and self.fast_vad.spoken != self._partial_spoken
                and (self._partial_task is None or self._partial_task.done())):
            sample = self.fast_vad.partial_audio()
            if sample:
                answer = self.fast_vad.between_words or not self.fast_vad.holding or self._told is not None
                self._partial_started, self._partial_spoken = time.monotonic(), self.fast_vad.spoken if answer else 0
                self._partial_task = self._track_aux(self._keep_up(self._call_owner, sample, answer))

    def _caller_turn(self, turn: dict[str, Any]) -> None:
        """A caller that knows when it is done, such as another avatar, says whether it has more to say (`open`), and
        whether these are its `last` lines. It can hand over its words: what has been said so far, and with the last
        lines all of them. Hearing them takes nothing then, and nothing is misheard, but an answer still waits until
        they have been said."""
        vad, self._says_when = self.fast_vad, True
        was, vad.holding, vad.closing = vad.holding, turn.get("open") is True, turn.get("last") is True
        cut = turn.get("cut") is True
        vad.finished = was and not vad.holding and not cut
        if "text" in turn or vad.holding and not vad.closing:
            text = turn.get("text")
            if isinstance(text, str):
                clean_t = text.strip()[:4000]
                if vad.holding or clean_t:
                    self._told = clean_t
                if clean_t:
                    self._last_peer_text = clean_t
                    self._last_peer_at = time.monotonic()
            elif text is None:
                self._told = None
            self._partial_started = self._partial_spoken = 0  # there is something new to look at
        if "speaker" in turn:
            spk = " ".join(str(turn.get("speaker") or "").split())[:48]
            self._told_speaker = spk
        elif not vad.holding and not vad.closing and self._told is None:
            self._told_speaker = ""
        if vad.holding and self._told_speaker:
            self._floor = {"holder": self._told_speaker, "state": "speaking"}
        elif not vad.holding:
            self._floor = {"holder": "", "state": "open"}
        draft = self._spec_draft
        if (vad.finished and vad.in_turn and draft and draft.stage.id and hasattr(self.hub, "voice_frames")
                and self._told and letters(draft.user_text) == letters(self._told)):
            self._speak_over(draft)  # nobody who knows what to say waits for the very end
            return
        # Guaranteed handoff fallback: if a peer avatar finished cleanly with non-empty text
        # but our audio VAD missed/dismissed their audio (e.g. after echo/barge-in), still answer!
        if (
            vad.finished
            and not vad.in_turn
            and self._told
            and not self._is_assistant_playing()
            and (self._turn_task is None or self._turn_task.done())
            and not self._turn_lock.locked()
        ):
            sig = letters(self._told)
            prev_sig, prev_at = self._last_peer_sig
            if sig and not (sig == prev_sig and (time.monotonic() - prev_at) < 3.0):
                peer_text = self._told
                peer_speaker = self._told_speaker
                self._told = None
                self._last_peer_sig = (sig, time.monotonic())
                self._launch_turn(text=peer_text, speaker=peer_speaker, attach_camera=self._camera_active)

    async def _keep_up(self, ws, sample, answer=True):
        """What the caller has said so far: they see it, and a reply to it is begun, because they often say no more.
        Nobody else hears of either."""
        try:
            from_peer = self._told is not None
            stt = {"text": self._told} if from_peer else await self._words_so_far(sample, .24)
            if (
                not from_peer
                and self._room_note
                and stt.get("text")
                and (time.monotonic() - self._last_peer_at) < 5.0
                and self._is_self_echo(stt["text"], self._last_peer_text)
            ):
                return
            text = stt["text"] = await self._by_name(stt["text"])
            stt["speaker"] = self._told_speaker if from_peer else (self._caller_name if self._room_note else "")
            draft, pause = self._spec_draft, self.fast_vad.eager_pending
            if not (text and ws is self._call_owner and not ws.closed and self.fast_vad.in_turn
                    and self._partial_task is asyncio.current_task()
                    and not (pause and (draft is None or draft.check is None or draft.check.done()))):
                return
            if draft is not None and letters(draft.user_text).startswith(letters(text)):
                return  # nothing new. Fewer words were only heard worse: nobody can unsay one
            if self.fast_vad.holding and not self.fast_vad.closing:
                if answer and letters(text) != self._judged:
                    self._judged = letters(text)
                    self._track_aux(self._break_in(stt))
            elif self._early_call():
                # The caller may have paused meanwhile. Whether these are all the words is still being checked.
                check = draft.check if pause else None
                if check:
                    draft.check = None
                new = self._new_draft()
                if check:
                    draft.successor, new.check = new, check
                    self._reserve(True)
                self._think(new, stt)
            await ws.send_json(wire_event(ws, {"type": "user.partial", "text": text}))
            entity = await self._resolve_entity()
            if time.monotonic() - self._listened_at >= FOLLOW_EVERY_S and len(text.split()) >= 4 and self._can_direct_draft(entity):
                self._listened_at = time.monotonic()
                self._track_aux(self._listen_along(text, entity))
        except (asyncio.TimeoutError, aiohttp.ClientError, ConnectionError, ValueError, RuntimeError):
            pass

    def _on_external_agent_event(self, msg: dict[str, Any]) -> None:
        """Handle proactive speech or background tool updates pushed over `/ws/agent`."""
        mtype = str(msg.get("type") or "")
        if policy(self.adapter):
            return
        if mtype == "assistant.proactive":
            text = str(msg.get("text") or "").strip()
            tone = str(msg.get("tone") or "")
            if text:
                self._track_aux(self._speak_proactive_text(text, tone=tone))
        else:
            self._track_aux(self.broadcast(msg))

    async def dream(self, entity: str, show: str, words: str = "") -> None:
        """Be somewhere else on camera, or show a scene to talk over, or come home. The conversation carries on."""
        call, http = self._call_owner, await self._session()
        home = show == "home"
        name = "dream-" + hashlib.sha1(f"{show}:{words}".encode()).hexdigest()[:12]  # dreamt again, it is there at once
        self._dream = wanted = "" if home else name
        body = {} if home else {"entity": entity, "scene": name, "prompt": words, "async": True}
        try:
            if not home and (show not in self._dreams or not words.strip()):
                raise ValueError(f"cannot dream {show!r}")
            if not home:
                self._dreamt[name] = show
                self.note_scene(json.dumps(body).encode())  # before it is made: a caller can hang up meanwhile
                await self.broadcast({"type": "call.scene", "show": show, "stage": "coming"})
            route = "wake" if home else "dream" if show == "me" else "world"
            async with http.post(f"{self.engine_url}/v1/live/{route}", json=body) as r:
                if r.status not in (200, 202):
                    raise RuntimeError((await r.text())[:200])
                if home:
                    if self.hub:
                        self.hub.begin_scene_transition(live_world=False, engine_scene_gen=int((await r.json()).get("scene_gen") or 0))
                    await self.broadcast({"type": "call.scene", "show": show, "stage": "home"})
                elif self.hub:
                    self.hub.note_async_scene_staging()
            until = time.monotonic() + self.dream_seconds
            while self.hub and self._dream == wanted and (self._scene_words() if home else self._active_scene() != name):
                if time.monotonic() > until:
                    raise RuntimeError("it never appeared")
                await asyncio.sleep(0.1)
            if call is self._call_owner and self._dream == wanted:
                self._fire_kv_warm()  # what they see now is part of the next turn
                for told in (self.dreamt if not home else None, self.rest_in if show == "me" else None):
                    if told:
                        asyncio.get_running_loop().run_in_executor(None, told, entity, name)
        except Exception as exc:
            print(f"[call] dream: {exc}", flush=True)
            if call is self._call_owner and self._dream == wanted:
                self._learned = {"name": "home" if home else "a dream", "learned": False}
                await self.broadcast({"type": "call.scene", "show": show, "stage": "failed"})

    async def _dream_late(self, show: str, words: str) -> None:
        if self._call_owner is not None:
            await self.dream(await self._resolve_entity(), show, words)

    async def leave_scene(self) -> None:
        """A call that went somewhere ends at home."""
        if self.scenes:
            self.scenes.clear()
            self._dreamt.clear()
            self._dream = ""
            async with (await self._session()).post(f"{self.engine_url}/v1/live/wake", json={}):
                pass

    async def perform(self, entity: str, gesture: str, description: str = "") -> None:
        """Play a gesture, filmed first when the avatar does not know it, or is in a dream. The conversation carries on."""
        call, asked, loop = self._call_owner, (entity, gesture), asyncio.get_running_loop()
        if self._learning.get(asked) == "":
            return  # it plays when it is ready
        scene = self._active_scene()
        shows = self._dreamt.get(scene)
        scene = scene if shows else ""
        if shows == "scene":  # nobody is on camera to make it
            self._learned = {"name": gesture, "learned": False}
            return
        waited = shown = False
        self._gestured = self._turn_task

        async def play(clip: str) -> None:
            nonlocal shown
            showing = str(self.config.get("entity") or "")
            if call is not self._call_owner or (showing and showing != entity):
                return
            shown = True
            self._shown.add(clip)
            if asked in self._learning:
                self._learning[asked] = clip
            await self._direct(gesture=clip, asked=True, mood="warm")  # whatever was sad is over
            if hasattr(self.hub, "trim_idle_for_gesture"):
                self.hub.trim_idle_for_gesture()
            self._staging = self._asked_to_see = self._track_aux(self._watch(clip))
            if waited:
                self._learned = {"name": gesture, "learned": True}
                await self.broadcast({"type": "call.gesture", "name": gesture, "stage": "ready"})

        if clip := self._learning.get(asked):  # seen, and not kept yet
            return await play(clip)
        try:
            if len(self._learning) >= 3:  # one is filmed at a time
                raise RuntimeError("too many gestures are waiting to be learned")
            self._learning[asked] = ""
            if not self.learn_gesture:
                return await play(gesture)
            show = lambda clip: asyncio.run_coroutine_threadsafe(play(clip), loop).result(10)
            making = loop.run_in_executor(None, self.learn_gesture, entity, gesture, description, show, scene)
            if not (await asyncio.wait({making}, timeout=0.5))[0]:
                waited = True
                if not shown:
                    self._learned = {"name": gesture, "learned": None}
                await self.broadcast({"type": "call.gesture", "name": gesture, "stage": "learning"})
                if not scene:  # it starts at home
                    await self._direct(wait_ms=20000)
            kept = await making
            if not kept and not shown:
                raise RuntimeError("no film showed it")
            if kept and not scene and call is self._call_owner:
                known = self._add_gesture(gesture)
                if self._moves is not None and known not in self._moves:
                    self._moves.append(known)
        except Exception as exc:
            print(f"[call] gesture '{gesture}': {exc}", flush=True)
            if shown:
                return  # seen, though it could not be kept
            await self.broadcast({"type": "call.gesture", "name": gesture, "stage": "failed"})
            if call is self._call_owner:
                self._learned = {"name": gesture, "learned": False}
                self._consider_pause(failed=gesture)  # whoever is waiting for it is told
        finally:
            self._learning.pop(asked, None)
            if waited:
                self._fire_kv_warm()  # which waited too, and the tool may name it now

    async def forget(self, entity: str, gesture: str) -> None:
        """Lose a gesture that the avatar says is not like it. It is told whether it did: one it came with stays."""
        while (entity, gesture) in self._learning:  # it can say so while it sees it
            await asyncio.sleep(0.1)
        gone = False
        try:
            gone = bool(self.forget_gesture and await asyncio.get_running_loop().run_in_executor(None, self.forget_gesture, entity, gesture))
        except Exception as exc:
            print(f"[call] gesture '{gesture}' stays: {exc}", flush=True)
        if gone:
            for its in (self._moves, self._avatar().get("gestures"), self._avatar().get("learned")):
                if its and gesture in its:
                    its.remove(gesture)
        self._learned = {"name": gesture, "learned": not gone, "forgotten": gone}

    def _avatar(self) -> dict[str, Any]:
        return (self.config.get("presentation") or {}).get("avatar") or {}

    def _like(self) -> str:
        return self._manner.get("like") or "an attentive friend"

    def _add_gesture(self, name: str) -> str:
        """One it learned on this call is one of its own from here on."""
        known = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        for kind in ("gestures", "learned"):
            if known not in (listed := self._avatar().get(kind, (known,))):
                listed.append(known)
        return known

    async def _watch(self, clip: str, job: str = "", begun: Any = None) -> bool:
        """Ends when a gesture has been on screen, or never was. Speech would cut it off with the hands still up.
        One made for a job is dropped if the job is over before it begins. `begun` is called when it does."""
        seen, waited = False, time.monotonic()
        while time.monotonic() - waited < (9 if seen else self.gesture_arrives):
            try:
                async with (await self._session()).get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=1.0)) as r:
                    on = str((await r.json()).get("active_clip") or "").removeprefix("forged_") == clip
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                break
            if not on and (seen or (job and job != self._call_job_id)):
                break
            if on and not seen and begun:
                begun()
            if on != seen or (not seen and self._is_assistant_playing()):  # it follows the line she is saying
                seen, waited = on, time.monotonic()
            await asyncio.sleep(0.1)
        return seen

    async def _vote(self, state: str, criteria: dict[str, str], instructions: str, priority: str = "interactive",
                    within: float = 0.45) -> dict[str, float]:
        """How much each choice suits the moment, asked beside the conversation. Nothing without a quick answer,
        nor while the avatar writes or speaks, unless the question is `over_speech`."""
        try:
            async with (await self._session()).post(
                f"{self.engine_url}/v1/systemone", timeout=aiohttp.ClientTimeout(total=within), json={
                    "priority": priority, "model": "qwen4-bank2", "remember": False, "state": state[:480],
                    "questions": {"gesture": {"type": "choice", "criteria": criteria, "instructions": instructions}}},
            ) as r:
                data = await r.json() if r.status == 200 else {}
            votes = data["answers"]["gesture"]["probabilities"] if data.get("backend") == "qwen4-bank2" else {}
            return {choice: float(share) for choice, share in votes.items() if choice in criteria}
        except (aiohttp.ClientError, asyncio.TimeoutError, AttributeError, KeyError, ValueError, TypeError):
            return {}

    async def _by_name(self, text: str) -> str:
        """Speech recognition does not know the avatar's name. A word that sounds like it is it, when that is
        who they speak to."""
        name = str(self._avatar().get("displayName") or await self._resolve_entity())
        word, own = misheard(name, text)
        if word:
            votes = await self._vote(f"Said on the phone: {text}", {
                "no": "no, it is somebody or something they mention", "yes": "yes, it is who they speak to"},
                f"Do they call the person on the other end '{word}'?", "over_speech")
            if votes.get("yes", 0) > .5:
                return re.sub(rf"\b{word}\b", own, text)
        return text

    async def _move(self, gesture: str, mood: str = "") -> bool:
        """Have the avatar make a gesture by itself, once it is quiet."""
        moved = await self._direct(gesture=gesture, **({"mood": mood} if mood else {}))
        if moved and hasattr(self.hub, "trim_idle_for_gesture"):
            self.hub.trim_idle_for_gesture()
        return moved

    def _moment(self, ws: web.WebSocketResponse, job: str = "") -> Any:
        """Whether the moment a movement is meant for is still there, whenever that is asked."""
        epoch, turn = self._barge_epoch, self._turn_task
        return lambda: (ws is self._call_owner and not ws.closed and self._barge_epoch == epoch
                        and not self._is_user_speaking() and job == self._call_job_id and (job or turn is self._turn_task))

    async def _choose_motion(self, ws: web.WebSocketResponse, state: str, *, job: str = "") -> bool:
        """One autonomic decision on committed events, optional unless a job is running. Never block playback."""
        avatar, current = self._avatar(), self._moment(ws, job)
        working = avatar.get("working") or {}
        choices = dict(working) if job else {
            g: g.replace("-", " ") for g in avatar.get("gestures") or ()
            if isinstance(g, str) and g and g not in ("none", "head-shake")  # shaking the head is an answer: no
            and g not in working and g not in (avatar.get("learned") or ())}
        if not choices or not current():
            return False
        # Space out optional reactions across listening turns. The director
        # can choose rest. Explicit directions are unfiltered.
        if job and len(choices) > 1:
            choices.pop(self._worked_with, None)
        elif not job:
            for recent in self._recent_reactions:
                choices.pop(recent, None)
            self._recent_reactions.append("")
            if not choices:
                return False
            choices = {"none": "natural resting movement",
                       **dict(random.sample(list(choices.items()), min(MOVES_ASKED, len(choices))))}
        votes = await self._vote(state, choices, "Which movement fits this work best?" if job
                                 else "What silent gesture fits now? Prefer none in ordinary conversation.")
        gesture = max(votes, key=votes.get) if votes else random.choice(list(choices)) if job else "none"
        if gesture == "none" or not current() or not await self._move(gesture, "warm" if job else ""):
            return False
        if job:
            self._worked_with = gesture
            desc = str(choices.get(gesture) or gesture.replace("-", " ")).strip()
            def begun() -> None:
                if ws is self._call_owner and not (self._learned and self._learned.get("learned") is None):
                    self._learned = {"name": desc, "learned": True, "working": True}
                    self._times_told = 0
            self._staging = self._track_aux(self._watch(gesture, job, begun=begun))
        elif current() and self._recent_reactions:
            self._recent_reactions[-1] = gesture
        return True

    async def _idle_hands(self, ws: web.WebSocketResponse, said: str) -> None:
        """What the body does by itself once a line is over: mostly nothing, or a nod."""
        self._lately.append(said)
        if not await self._surprise(ws):
            await self._choose_motion(ws, said)

    async def _surprise(self, ws: web.WebSocketResponse) -> bool:
        """Once in a while the moment can take a gesture nobody expects, one the avatar learned before. A new one is
        only filmed when somebody asks for it: the chip that films is the one that listens, thinks and talks."""
        avatar, gap, now = self._avatar(), self._surprise_gap(), time.monotonic()
        choices = {g: g.replace("-", " ") for g in avatar.get("learned") or ()
                   if g not in (avatar.get("working") or {}) and g not in self._shown}
        if not gap or not choices or now < self._surprise_at or self._scene_words():
            return False
        said, current = "\n".join(self._lately), self._moment(ws)
        if (await self._vote(said, _PLAYFUL, "What fits this moment on a video call?")).get("play", 0) <= .5:
            return False
        self._surprise_at = now + gap
        choices = {"none": "none of them has to do with it", **dict(random.sample(list(choices.items()), min(MOVES_ASKED, len(choices))))}
        votes = await self._vote(said, choices, "Which prank with the hands is just right for what was said last?")
        gesture = max(votes, key=votes.get) if votes else "none"
        if gesture == "none" or not current() or self._is_assistant_playing() or not await self._move(gesture):
            return False
        self._shown.add(gesture)
        self._staging = self._track_aux(self._own_up(ws, gesture))
        return True

    def _surprise_gap(self) -> float:
        return float(self._manner.get("surprises", 120))

    async def _own_up(self, ws: web.WebSocketResponse, gesture: str) -> None:
        """The hands make a gesture by themselves. The mind hears of it as they do: "what was that?" comes at once."""
        def begun() -> None:
            if ws is self._call_owner:
                self._learned = self._learned or {"name": gesture.replace("-", " "), "learned": True, "unasked": True}

        if await self._watch(gesture, begun=begun) and self.learn_gesture:  # which keeps when each was last made
            await asyncio.get_running_loop().run_in_executor(
                None, self.learn_gesture, await self._resolve_entity(), gesture, "", None)

    async def _look_busy(self, ws: web.WebSocketResponse, state: str, jid: str) -> None:
        """A job can take a minute. The avatar works on it for as long, between the things it says."""
        self._worked_with = ""
        if self._pause_task is not None:  # a word to pass the time comes first: it could not be said with the hands up
            await asyncio.wait({self._pause_task})
        while ws is self._call_owner and not ws.closed and self._call_job_id == jid:
            if not self._worked_with or not self._is_assistant_playing():
                await self._choose_motion(ws, state, job=jid)
            await asyncio.sleep(self.work_gesture_seconds)

    async def _call_job(self, ws: web.WebSocketResponse, job: dict[str, Any]) -> None:
        """Only the initiating call can receive results. Keep the microphone free."""
        if ws is not self._call_owner or ws.closed:
            return
        jid, stage = job["id"], job["stage"]
        first = stage == "progress" and self._call_job_id != jid
        if stage == "progress":
            self._call_job_id = jid
        elif self._call_job_id == jid and not (stage == "display" and job.get("sources")):  # a page read on the way
            self._call_job_id = ""
        if stage == "answered" and jid in self._answers:
            self._answers.remove(jid)
        await self._tell_job(ws, job)
        if not self._call_job_id and self._worked_with:
            self._track_aux(self._direct(drop=self._worked_with))  # a move that has not begun yet would come too late
            self._worked_with = ""
        if first and job.get("long"):
            self._consider_pause(after=.8)
        if first and self._moves_itself():
            self._track_aux(self._look_busy(ws, f"On a video call, busy with: {job.get('label') or job.get('name', '')}", jid))
        if stage in ("done", "error", "cancelled"):
            self._fire_kv_warm()  # there are other tools again
        if stage not in ("done", "error") or not job.get("message"):
            return
        self._answers.append(jid)
        waiting = lambda: ws is self._call_owner and not ws.closed and jid in self._answers

        async def deliver() -> None:
            spoken = await self._speak_proactive_text(job["message"][:350], requested=True, tone=delivery.freeze())
            if spoken and waiting():
                self._answers.remove(jid)
                await self.adapter.control_job("spoken", {"id": jid})
                self._fire_kv_warm()

        quiet, tries = time.monotonic(), 0
        # Overlap the director with the existing playout drain, never await it.
        delivery = DraftTone()
        if self._runtime_classifier() == "qwen4-bank2" or self._direct_delivery():
            self._track_aux(self._classify_draft("", "", delivery, reply=job["message"]))
        pause = 0.36
        while waiting() and tries < 3:  # an engine without a voice for it gets no more
            if (self._is_user_speaking() or self._is_assistant_playing() or self._turn_lock.locked()
                    or (self._turn_task and not self._turn_task.done()) or self._answers[0] != jid):
                quiet = time.monotonic()
                if self._is_user_speaking():
                    pause = 0.42
            elif time.monotonic() - quiet > pause:
                tries += 1
                self._turn_task = self._track_aux(deliver())
                # Cut off before its first word, it is still owed.
                await asyncio.wait({self._turn_task})
                quiet = time.monotonic()
            await asyncio.sleep(0.06)
        if jid in self._answers:
            self._answers.remove(jid)

    def _begin_reply(self, user_text: str, *, aside: bool = False) -> Reply:
        """What is said from here on, with its captions."""
        due = getattr(self.hub, "voice_frames_due", None)
        self._reply = reply = Reply(user_text, due() if due else 0, aside=aside)
        if due:
            self._track_aux(self._caption(reply))
        return reply

    async def _caption(self, reply: Reply) -> None:
        """Send each line of a reply as its voice goes out, and say when all of it will have. The words are written long before."""
        turn, shown, given, sent = self._turn_task, ("", False), 0, reply.start
        while reply is self._reply:
            line, _ = reply.line(self.hub.voice_frames)
            if given != len(reply.said):  # until its voice begins, a line is not to be taken for one that is over
                given, sent = len(reply.said), self.hub.voice_frames
            written = turn is None or turn.done()
            if line and (now := (line, written and " ".join(reply.said).endswith(line))) != shown:
                shown = now
                await self.broadcast({"type": "assistant.saying", "text": line, **({"last": True} if now[1] else {})})
            left = self.hub.voice_left() if written and self.hub.voice_frames > sent else None
            if (left is not None and left <= _ENDING
                    and 2 * len(reply.heard(self.hub.voice_frames)) >= len(" ".join(reply.said))):
                break
            await asyncio.sleep(.04)
        if reply is self._reply:  # nobody cut it off
            await self.broadcast({"type": "assistant.spoken", "in_ms": left * 40})

    async def _speak_up(self, text: str, tone: str) -> None:
        """What the mind says of its own accord, a hello or a thought, once the line before it is over."""
        delivery = DraftTone()
        if not tone:
            await self._classify_draft("", "", delivery, reply=text)
        until = time.monotonic() + 8
        while self._is_assistant_playing() and time.monotonic() < until:
            await asyncio.sleep(.05)
        await self._speak_proactive_text(text, tone=tone or delivery.freeze(), requested=not tone, over=True)

    async def _speak_proactive_text(self, text: str, *, tone: str = "", requested: bool = False, followup: bool = False, over: bool = False) -> bool:
        if self._staging is not None:
            await asyncio.wait({self._staging})
        if self._is_user_speaking() and not over or self._turn_lock.locked():
            return False
        cancel_ev = asyncio.Event()
        self._cancel_event = cancel_ev
        async with self._turn_lock:
            if self._is_user_speaking() and not over or cancel_ev.is_set():
                return False
            self._reply = None
            entity = await self._resolve_entity()
            http = await self._session()
            plan = self.embodiment.plan_segment(
                text, explicit_tone="" if requested else tone, knee_tone=tone if requested else "",
                directed=requested,
                reply_role=("reply" if followup else "result") if requested and self._direction_enabled(entity) else "",
            )
            plan = self._finalize_speech_plan(plan, entity=entity)
            if not plan.text:
                return False
            self._speaking_live = True
            reply = self._begin_reply("", aside=True)
            prefill = requested and hasattr(self.hub, "begin_speech_prefill") and self.hub.begin_speech_prefill()
            try:
                async with http.post(
                    f"{self.engine_url}/v1/live/speak",
                    json=plan.to_speak_payload(entity, queue=False),
                    timeout=aiohttp.ClientTimeout(total=30.0),
                ) as sr:
                    if requested and (sr.status != 200 or cancel_ev.is_set()):
                        return False
                    if sr.status == 200:
                        reply.said.append(text.strip())
                        self.embodiment.clear_delivery()
                        self._note_drama_spoken(entity, plan)
                        if requested:
                            voice_key, cache_hit = self._voice_receipt(sr)
                        if requested and hasattr(self.hub, "trim_idle_for_speech_onset"):
                            self.hub.trim_idle_for_speech_onset()
                if cancel_ev.is_set():
                    return False
                if requested:
                    await self.broadcast({
                        "type": "assistant.speak_segment", "text": plan.text, "source": "call_pause" if followup else "call_job",
                        "direction_source": plan.source, "voice_register": plan.voice_register,
                        "voice_key": voice_key, "prefix_cache_hit": cache_hit,
                        "continue_conversation": plan.continue_conversation,
                    })
                if policy(self.adapter).get("retainTranscript", True):
                    self.history.append({"role": "assistant", "content": plan.text})
                    self._trim_history()
                await self.broadcast({"type": "assistant.proactive", "text": text if followup else plan.text})
                self._consider_pause()
                return True
            finally:
                if prefill:
                    self.hub.end_speech_prefill()
                self._speaking_live = False

    async def _on_background_task_finished(self, _task: BackgroundTask) -> None:
        """When a background tool finishes, speak results once the channel is quiet."""
        self._schedule_pending_delivery()

    def _schedule_pending_delivery(self) -> None:
        if policy(self.adapter) or not self.tool_manager.pending_deliveries():
            return
        if self._is_user_speaking() or self._turn_lock.locked() or (self._turn_task and not self._turn_task.done()):
            # Channel busy or user speaking: defer without interrupting and re-check once quiet
            # so a finished tool result is never stranded after a silent pause or backchannel.
            if self._pending_delivery_timer is None or self._pending_delivery_timer.done():
                async def _recheck() -> None:
                    await asyncio.sleep(0.35)
                    self._schedule_pending_delivery()

                self._pending_delivery_timer = self._track_aux(_recheck())
            return
        cancel_ev = asyncio.Event()
        self._cancel_event = cancel_ev
        self._turn_task = asyncio.create_task(
            self._deliver_pending_tool_results(cancel_event=cancel_ev),
            name="sparklive-tool-delivery",
        )

    async def _deliver_pending_tool_results(self, *, cancel_event: asyncio.Event) -> dict[str, Any]:
        async with self._turn_lock:
            if cancel_event.is_set() or self._is_user_speaking():
                return {"ok": True, "deferred": True}
            pending = self.tool_manager.pending_deliveries()
            if not pending:
                return {"ok": True, "skipped": "no_pending_tasks"}

            summary_lines = []
            for t in pending:
                if t.status == "completed":
                    summary_lines.append(f"- {t.task_id} ({t.name}): COMPLETED -> {t.result_text}")
                else:
                    summary_lines.append(f"- {t.task_id} ({t.name}): FAILED -> {t.error}")
            trigger_prompt = (
                "The following background task(s) just finished. Briefly and naturally report the "
                "outcome to the user in 1-2 spoken sentences (no markdown or raw JSON):\n"
                + "\n".join(summary_lines)
            )
            entity = await self._resolve_entity()
            await self._sync_mind(entity)
            if policy(self.adapter).get("preview") == "draft":
                return {"ok": True, "skipped": "turn_only"}
            http = await self._session()
            splitter = self._sentence_splitter()
            full_reply_parts: list[str] = []
            seg_idx = 0
            said: SpeechSegmentPlan | None = None
            spoken_any = False
            # If the avatar is still finishing a previous sentence, queue seamlessly instead of cutting off!
            queue_first_seg = self._is_assistant_playing()
            compact = "; ".join(f"{t.name}={t.result_text if t.status == 'completed' else t.error}" for t in pending)
            reply = self._begin_reply(f"[Background result: {compact}]")

            async def _speak(seg_text: str) -> None:
                nonlocal seg_idx, said, spoken_any
                if cancel_event.is_set() or not seg_text.strip():
                    return
                plan = self.embodiment.plan_segment(
                    seg_text, previous=said, reply_role="result" if self._direction_enabled(entity) else ""
                )
                said = plan
                plan = self._finalize_speech_plan(plan, entity=entity)
                if not plan.text:
                    return
                self._speaking_live = True
                spoken_any = True
                async with http.post(
                    f"{self.engine_url}/v1/live/speak",
                    json=plan.to_speak_payload(entity, queue=(seg_idx > 0 or queue_first_seg)),
                    timeout=aiohttp.ClientTimeout(total=30.0),
                ) as sr:
                    if sr.status == 200:
                        reply.said.append(seg_text.strip())
                        self.embodiment.clear_delivery()
                        self._note_drama_spoken(entity, plan)
                await self.broadcast(
                    {
                        "type": "assistant.speak_segment",
                        "index": seg_idx,
                        "text": plan.text,
                        "voice_register": plan.voice_register,
                        "source": "background_tool_delivery",
                    }
                )
                seg_idx += 1

            try:
                identity = str(self.config.get("identity") or "") if self.adapter is self.agent_ws else ""
                bg_ctx, _ = self.tool_manager.format_context_block(include_pending_results=False)
                sys_hint, ctx_kw = self._split_prompt_context(
                    identity=identity, social_note="", bg_ctx=bg_ctx
                )
                extra_kw = self._adapter_stream_kwargs(
                    extra_headers={"x-lloom-request-class": "foreground", "x-sparklive-bank": "0"},
                    **ctx_kw,
                )
                async for ev in self.adapter.stream_turn(
                    trigger_prompt,
                    system_hint=sys_hint,
                    history=self.history,
                    cancel_event=cancel_event,
                    **extra_kw,
                ):
                    if cancel_event.is_set():
                        break
                    if ev.kind == "text_delta" and ev.text:
                        full_reply_parts.append(ev.text)
                        await self.broadcast({"type": "assistant.text_delta", "text": ev.text})
                        for seg in splitter.push(ev.text):
                            await _speak(seg)
                    elif ev.kind == "turn_end":
                        break
                if not cancel_event.is_set():
                    for seg in splitter.flush():
                        await _speak(seg)
            except asyncio.CancelledError:
                return {"ok": True, "cancelled": True}
            finally:
                self._speaking_live = False

            reply_text = "".join(full_reply_parts).strip()
            if spoken_any or (reply_text and not cancel_event.is_set()):
                self.tool_manager.mark_delivered([t.task_id for t in pending])
            if reply_text and not cancel_event.is_set():
                self.history.append({"role": "user", "content": reply.user_text})
                self.history.append({"role": "assistant", "content": reply_text})
                reply.kept = True
                self._trim_history()
                await self.broadcast(
                    {
                        "type": "assistant.turn_end",
                        "text": reply_text,
                        "segments": seg_idx,
                        "source": "background_tool_delivery",
                        "task_ids": [t.task_id for t in pending],
                    }
                )
                self._fire_kv_warm()
            return {"ok": True, "delivered_tasks": [t.task_id for t in pending], "reply_text": reply_text}

    def _drop_pause(self) -> None:
        if self._pause_task is not None and not self._pause_task.done():
            self._pause_task.cancel()
        self._pause_task = None

    def _consider_pause(self, failed: str = "", *, after: float | None = None, began: bool = False) -> None:
        # Only on a live call, never from an HTTP prompt. A mind with moments of its own gets the lull itself,
        # as often as there is one, and may do with it what it likes.
        # Asked for, it is a word: about a gesture that would not work, or to pass the time while the avatar works.
        ws, adapter, owner, job = self._call_owner, self.adapter, self._turn_task, self._call_job_id
        word = ((failed or after is not None) and self._feature("callPause") and self._direct_delivery()
                and hasattr(adapter, "pause_request"))
        after = float(self._manner.get("pause", 2.5)) if after is None else after
        if ws is None or ws.closed or after <= 0 or not (word or self._feature("callMoments")):
            return
        if self._room_note and not word:
            # In multi-participant calls, peers drive the conversation; don't fire unprompted
            # 2.5s lull monologues while another avatar is thinking or answering.
            return
        if began:  # somebody has called, and whoever picks up says hello
            after = self._lulls = 0
        if not word:
            after = max(after, min(LULL_LONGEST, after * 2 ** min(self._lulls, 9)))
        epoch = self._barge_epoch

        def valid():
            return (ws is self._call_owner and not ws.closed and self.adapter is adapter
                    and self._turn_task is owner and epoch == self._barge_epoch and job == self._call_job_id
                    and not self._answers and not self._is_user_speaking()
                    and self._spec_draft is None)

        def playing():
            return (self._is_assistant_playing() or getattr(self.hub, "_last_broadcast_was_speaking", False)
                    or any(f.is_speaking for f in getattr(self.hub, "frame_q", ())))

        def in_view():  # the call opens before its picture and sound are through to them
            return getattr(self.hub, "has_live_frame", True) and getattr(self.hub, "has_active_viewers", lambda: True)()

        async def once():
            attempted = False
            try:
                # speaking_hint can drop while the remaining audio is queued, and a reply that was ready ahead
                # ends its turn before any of it is heard: the quiet comes after its voice.
                while True:
                    while playing() or self._turn_lock.locked() or began and not in_view():
                        if not valid():
                            return
                        await asyncio.sleep(.05)
                    if not self._lulls or self._reply and self._reply.said:
                        self._lull_from = time.monotonic()
                    await asyncio.sleep(.8 if failed else max(.8, after))
                    if self._staging is not None:
                        await asyncio.wait({self._staging})
                    if not valid():
                        return
                    if not playing() and not self._turn_lock.locked():
                        break
                if not word:
                    self._pause_task, self._lulls = None, self._lulls + 1
                    self._launch_turn(lull=round(time.monotonic() - self._lull_from, 1), attach_camera=self._camera_active)
                    return
                attempted = True
                started_at = time.monotonic()
                decision = await adapter.pause_request("pause", failed=failed)
                line, token = decision.get("line"), decision.get("id")
                elapsed = (time.monotonic() - started_at) * 1000
                print(f"[call] pause proposal={int(bool(line and token))} elapsed={elapsed:.0f}ms", flush=True)
                if not line or not token or not valid() or playing():
                    return
                delivery = DraftTone(prior=self.embodiment.recent_delivery(await self._resolve_entity(), line))
                await self._classify_draft("", "", delivery, reply=line)
                if not valid() or playing() or self._turn_lock.locked():
                    return

                async def deliver():
                    if ws is not self._call_owner or ws.closed or self._is_user_speaking() or playing():
                        return
                    try:
                        if await self._speak_proactive_text(line, requested=True, followup=True, tone=delivery.freeze()):
                            if failed:
                                self._learned = {}
                            receipt = await adapter.pause_request("pause_spoken", token)
                            # Accepted speech extended the session prefix.
                            if receipt.get("ok") and ws is self._call_owner and self.adapter is adapter:
                                self._fire_kv_warm()
                    except (aiohttp.ClientError, TimeoutError, ConnectionError, RuntimeError):
                        return

                self._turn_task = self._track_aux(deliver())
                attempted = False
            except (TimeoutError, ConnectionError, RuntimeError, ValueError):
                pass
            finally:
                if attempted and self.adapter is adapter and ws is self._call_owner and not ws.closed:
                    try:
                        await adapter.pause_request("discard_pause")
                    except (TimeoutError, ConnectionError, RuntimeError):
                        pass

        self._drop_pause()
        self._pause_task = self._track_aux(once())

    async def _on_playback_drained(self, user_text: str, delivery_hint: str, score: bool, reply: str = "") -> None:
        # The model usually finishes long before the renderer. Glitter rejects
        # background work while speech is active. Abandon stale turns on barge-in.
        self._said = reply or self._said
        epoch, owner = self._barge_epoch, self._turn_task
        for _ in range(600):
            if epoch != self._barge_epoch or owner is not self._turn_task or self._is_user_speaking():
                return
            if not self._is_assistant_playing():
                break
            await asyncio.sleep(0.05)
        else:
            return
        # A gesture somebody asked for has the stage to itself: no nod with it, and no afterthought to cut it off.
        free = owner is None or owner is not self._gestured
        if reply and free and self._call_owner is not None and not self._call_job_id and self._moves_itself():
            self._track_aux(self._idle_hands(self._call_owner, f"Caller: {user_text[-130:]}\nJust said: {reply[-110:]}"))
        if score:
            await self._ask_sparkscore_voice_tone(user_text, delivery_hint)

    async def _read_ahead(self) -> bool:
        """Have the mind read all that the next turn starts with, so that only the caller's words are left."""
        if not (self.config.get("enable_kv_warm", True) and getattr(self.adapter, "supports_warm", False)):
            return False
        return await self.adapter.warm_prefix(
            system_hint=str(self.config.get("identity") or "") if self.adapter is self.agent_ws else "",
            history=list(self.history),
            tools=self._tools() or None,
            kv_bank=0,
            profile=self._call_profile,
            scene=self._scene_words(),
            canvas=self._canvas_up(),
        )

    def _stop_reading_ahead(self) -> None:
        if self._reading_ahead is not None:
            self._reading_ahead.cancel()

    def _fire_kv_warm(self) -> None:
        """The engine does it once the voice of the last reply is made, long before that has been heard."""
        self._stop_reading_ahead()
        if not any(name for _, name in self._learning):  # what somebody waits to see goes first
            self._reading_ahead = self._track_aux(self._read_ahead())

    def _fresh_camera_b64(self, max_age_s: float = 15.0) -> str | None:
        if not self._camera_active or not self._latest_cam_b64:
            return None
        if (time.time() - self._latest_cam_at) > max_age_s:
            return None
        return self._latest_cam_b64

    def clear_camera(self) -> None:
        was_active = self._camera_active or bool(self._latest_cam_b64)
        self._camera_active = False
        self._latest_cam_b64 = ""
        self._latest_cam_at = 0.0
        self._camera_source = ""
        self.embodiment.last_vision = None
        if was_active:
            print("[call] camera stopped", flush=True)

    async def ingest_camera_frame(
        self, jpeg_b64: str, *, motion_score: float = 0.0, source: str = ""
    ) -> None:
        clean = jpeg_b64.split(",", 1)[1] if jpeg_b64.startswith("data:") and "," in jpeg_b64 else jpeg_b64
        if not clean or len(clean) > 1_500_000:
            return
        now = time.time()
        if not self._camera_active:
            print(f"[call] camera active (frame={len(clean)} b64 bytes)", flush=True)
        self._camera_active = True
        self._latest_cam_b64 = clean
        self._latest_cam_at = now
        if source:
            self._camera_source = " ".join(str(source).split())[:220]
        if not self.config.get("enable_vision_perception", True):
            return
        min_gap = 2.5 if motion_score >= 0.045 else 3.5
        if self._vision_in_flight or (now - self._last_vision_scored_at) < min_gap:
            return
        asyncio.create_task(self._score_vision_opportunistic(clean))

    async def _score_vision_opportunistic(self, jpeg_b64: str) -> None:
        self._vision_in_flight = True
        try:
            http = await self._session()
            payload = {
                # Use `background` priority (not `opportunistic` try-lock): Glitter STILL bails immediately
                # with 503 `fg_busy` whenever speech or FG LLM is active/waiting AND yields between ViT and
                # question passes to Hard-RT ATD/STT, while waiting cleanly ~100-250 ms for passive idle
                # FlashHead chunks instead of silently dropping 1/3+ of camera frames!
                "priority": "background",
                "images": [f"data:image/jpeg;base64,{jpeg_b64}"],
                "state": "Live webcam frame from a video call. Classify presence, facial expression, attention, and whether someone is flashing a hand gesture or showing an item to the camera.",
                "questions": {
                    "people_count": {
                        "type": "choice",
                        "instructions": "How many people are visible?",
                        "criteria": {"none": "No person visible", "one": "One person visible", "two_or_more": "Two or more"},
                    },
                    "emotion": {
                        "type": "choice",
                        "instructions": "Visible facial expression and mood?",
                        "criteria": VISION_EMOTION_CRITERIA,
                    },
                    "attention": {
                        "type": "choice",
                        "instructions": "Where is attention?",
                        "criteria": VISION_ATTENTION_CRITERIA,
                    },
                    "notable": {
                        "type": "choice",
                        "instructions": "Is someone actively flashing a hand gesture or holding an object up to show the camera right now?",
                        "criteria": VISION_NOTABLE_CRITERIA,
                    },
                    "energy": ENERGY_QUESTION,
                },
                "remember": False,
            }
            async with http.post(
                f"{self.engine_url}/v1/systemone", json=payload, timeout=aiohttp.ClientTimeout(total=2.5)
            ) as r:
                if r.status != 200:
                    if r.status != 503:
                        err_txt = (await r.text())[:160]
                        print(f"[call] vision systemone http={r.status}: {err_txt}", flush=True)
                    return
                data = await r.json()
            ans = data.get("answers") or {}
            present = (ans.get("people_count") or {}).get("choice", "none") != "none"
            emo = (ans.get("emotion") or {}).get("choice", "relaxed") if present else "none"
            emo_conf = float((ans.get("emotion") or {}).get("confidence") or 0.0)
            attn = (ans.get("attention") or {}).get("choice", "engaged_here") if present else "absent"
            notable_ans = ans.get("notable") or {}
            notable_probs = notable_ans.get("probabilities") or {}
            notable_prob = float(notable_probs.get("notable") or (notable_ans.get("confidence") if notable_ans.get("choice") == "notable" else 0.0) or 0.0)
            is_notable = present and notable_ans.get("choice") == "notable" and notable_prob >= 0.85
            was_notable = self._last_vision_notable
            self._last_vision_notable = is_notable
            self._last_vision_scored_at = time.time()
            percept = {
                "person_present": present,
                "emotion": emo,
                "emotion_confidence": emo_conf,
                "attention": attn,
                "notable": is_notable,
                "notable_confidence": round(notable_prob, 3),
                "observed_at": self._last_vision_scored_at,
            }
            mirror_mood = self.embodiment.record_vision(percept)
            await self.broadcast({"type": "vision.percept", "percept": percept})
            self._tell_engine_energy(
                self.embodiment.observe_energy(ans.get("energy"), level=None if present else ENERGY_WHEN_ALONE)
            )
            speaking = self._is_assistant_playing()
            busy_turn = bool(self._turn_task and not self._turn_task.done()) or self._turn_lock.locked()
            if (
                is_notable
                and not was_notable
                and self._call_owner is not None
                and not speaking
                and not busy_turn
                and (self._last_vision_scored_at - self._last_vision_event_at) >= 18.0
            ):
                self._last_vision_event_at = self._last_vision_scored_at
                print(
                    f"[call] vision_event entity={self.config.get('entity')} notable={notable_prob:.3f}",
                    flush=True,
                )
                await self.broadcast({"type": "vision.event", "notable": round(notable_prob, 3)})
                self._launch_turn(
                    text="(just made a clear gesture or showed something on camera)",
                    attach_camera=True,
                    speaker=self._caller_name if self._room_info else "",
                )
                return
            if mirror_mood and not speaking and not busy_turn:
                await http.post(
                    f"{self.engine_url}/v1/live/direct",
                    json={"mood": {"name": mirror_mood, "intensity": 0.72, "sticky": False}, "source": "vision-mirror"},
                    timeout=aiohttp.ClientTimeout(total=1.5),
                )
                await self.broadcast({"type": "vision.mirror", "human_emotion": emo, "avatar_mood": mirror_mood})
        except Exception as exc:
            print(f"[call] vision systemone err: {exc}", flush=True)
        finally:
            self._vision_in_flight = False

    def _tell_engine_energy(self, energy: float | None) -> None:
        if energy is None:
            return

        async def post() -> None:
            try:
                http = await self._session()
                await http.post(
                    f"{self.engine_url}/v1/live/direct",
                    json={"energy": round(energy, 3), "source": "sparkscore"},
                    timeout=aiohttp.ClientTimeout(total=1.5),
                )
            except Exception:
                pass

        task = asyncio.create_task(post())
        self._energy_posts.add(task)
        task.add_done_callback(self._energy_posts.discard)

    async def _ask_sparkscore_voice_tone(self, user_text: str, delivery_hint: str) -> str:
        if not self.config.get("enable_sparkscore_tone", True):
            return ""
        try:
            http = await self._session()
            line = (
                f"The person just said ({delivery_hint}): {user_text[:600]}"
                if delivery_hint
                else f"The person just said: {user_text[:600]}"
            )
            payload = {
                "priority": "opportunistic",
                "state": line,
                "questions": {
                    "voiceTone": {
                        "type": "choice",
                        "instructions": "Best natural vocal delivery tone for the spoken reply? Match the social/emotional warmth or curiosity; use neutral only for flat commands.",
                        "criteria": VOICE_TONE_CRITERIA,
                    },
                    "energy": ENERGY_QUESTION,
                },
                "remember": False,
            }
            async with http.post(
                f"{self.engine_url}/v1/systemone", json=payload, timeout=aiohttp.ClientTimeout(total=0.55)
            ) as r:
                if r.status != 200:
                    return ""
                data = await r.json()
            self._tell_engine_energy(self.embodiment.observe_energy((data.get("answers") or {}).get("energy")))
            vt = (data.get("answers") or {}).get("voiceTone") or {}
            choice = str(vt.get("choice") or "")
            conf = float(vt.get("confidence") or 0.0)
            if choice and choice != "neutral" and conf >= 0.38:
                return choice
        except Exception:
            pass
        return ""

    def _launch_turn(
        self,
        *,
        text: str = "",
        audio_wav: bytes | None = None,
        attach_camera: bool = False,
        speculative_draft: SpeculativeDraft | None = None,
        lull: float = 0.0,
        speaker: str = "",
    ) -> asyncio.Task[Any]:
        self._drop_pause()
        self._stop_reading_ahead()
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        self._reply = self._over = None
        cancel_ev = asyncio.Event()
        self._cancel_event = cancel_ev
        task = asyncio.create_task(
            self.run_turn(
                text=text,
                audio_wav=audio_wav,
                attach_camera=attach_camera,
                cancel_event=cancel_ev,
                speculative_draft=speculative_draft,
                lull=lull,
                speaker=speaker,
            )
        )
        self._turn_task = task
        if self._feature("callMoments"):
            task.add_done_callback(lambda _: task is self._turn_task and self._consider_pause())
        return task

    async def run_turn(
        self,
        *,
        text: str = "",
        audio_wav: bytes | None = None,
        attach_camera: bool = False,
        cancel_event: asyncio.Event | None = None,
        speculative_draft: SpeculativeDraft | None = None,
        lull: float = 0.0,
        speaker: str = "",
    ) -> dict[str, Any]:
        cancel_ev = cancel_event or asyncio.Event()
        async with self._turn_lock:
            t0 = time.monotonic()
            turn_barge_epoch = self._barge_epoch
            t_stt_ms: float | None = None
            t_llm_ttft_ms: float | None = None
            t_first_seg_ms: float | None = None
            t_first_speak_ack_ms: float | None = None
            speculative_headstart_ms: float = 0.0
            staged_tts_hit: bool = False
            staged_pcm_ms: float = 0.0
            staged_frames = 0
            http = await self._session()
            prosody_obs = None
            user_text = text.strip()
            speculative_hit = False
            included_pending_ids: list[str] = []
            told: dict[str, Any] = {}
            moved = False
            tone_task: asyncio.Task[str] | None = None
            delivery_hint = ""
            social_note = ""
            mirror_reg = ""

            if speculative_draft is not None:
                # Link foreground cancel_ev to the promoted speculative draft so barge-in stops it
                if speculative_draft.check is not None:
                    await asyncio.wait({speculative_draft.check})
                speculative_draft = speculative_draft.successor or speculative_draft
                await speculative_draft.ready_evt.wait()
                if speculative_draft.stt_error:
                    await self.broadcast({"type": "call.error", "error": f"STT failed: {speculative_draft.stt_error[:160]}"})
                    return {"ok": False, "error": speculative_draft.stt_error}
                user_text = speculative_draft.user_text
                if speculative_draft.prosody_raw is not None:
                    prosody_obs = self.embodiment.prosody.observe(
                        speculative_draft.prosody_raw, text=user_text, update_baseline=True
                    )
                else:
                    prosody_obs = speculative_draft.prosody_obs
                delivery_hint = speculative_draft.delivery_hint
                social_note = speculative_draft.social_note
                mirror_reg = speculative_draft.mirror_reg
                tone_task = speculative_draft.tone_task
                included_pending_ids = list(speculative_draft.included_pending_ids)
                told = speculative_draft.told
                speculative_hit = True
                speculative_headstart_ms = round(max(0.0, (t0 - speculative_draft.started_at) * 1000.0), 1)
                if speculative_draft.stt_done_at > 0.0:
                    t_stt_ms = round((speculative_draft.stt_done_at - speculative_draft.started_at) * 1000.0, 1)
            elif audio_wav and not user_text:
                try:
                    t_stt0 = time.monotonic()
                    stt = await self._transcribe(audio_wav, 15.0)
                    t_stt_ms = round((time.monotonic() - t_stt0) * 1000.0, 1)
                    raw_stt = str(stt.get("text") or "")
                    if (
                        self._room_note
                        and raw_stt
                        and (time.monotonic() - self._last_peer_at) < 5.0
                        and self._is_self_echo(raw_stt, self._last_peer_text)
                    ):
                        raw_stt = ""
                    user_text = await self._by_name(raw_stt)
                    if isinstance(stt.get("prosody"), dict):
                        prosody_obs = self.embodiment.prosody.observe(stt["prosody"], text=user_text, update_baseline=True)
                except Exception as exc:
                    await self.broadcast({"type": "call.error", "error": f"STT error: {exc}"})
                    return {"ok": False, "error": str(exc)}

            if not (user_text or lull) or cancel_ev.is_set():
                if speculative_draft is not None:
                    self._drop_draft(speculative_draft)
                return {"ok": True, "skipped": "empty_or_cancelled"}

            entity = await self._resolve_entity()
            await self._sync_mind(entity)

            caller_wav = audio_wav or (speculative_draft.audio_wav if speculative_draft is not None else None)
            hear_task: asyncio.Task[bool] | None = None
            # Only pre-condition on caller audio when no staged utterance is ready and not sharing
            # the GPU with a multi-participant call partner (duet/room mode), avoiding RT audio stalls.
            can_hear_turn = (
                bool(caller_wav)
                and not lull
                and not self._says_when
                and not self._room_note
                and self._voice_consistency_mode(entity) == "conversational"
                and not (speculative_draft is not None and speculative_draft.stage.id)
            )
            if can_hear_turn:
                hear_task = asyncio.create_task(self._hear_caller_turn(entity, user_text, caller_wav))

            if not speculative_hit:
                delivery_hint = self.embodiment.format_delivery_hint(prosody_obs)
                social_note = self.embodiment.format_bot_context_note(prosody_obs)
                mirror_reg = self.embodiment.mirror_register_bias(prosody_obs)
                if self._runtime_classifier() in (None, "sparkscore-d3") and self._should_run_sparkscore_before_llm():
                    tone_task = asyncio.create_task(self._ask_sparkscore_voice_tone(user_text, delivery_hint))

            if not lull:
                turn_speaker = (
                    speaker
                    or (speculative_draft.speaker if speculative_draft is not None else "")
                    or (self._told_speaker if self._told is not None else (self._caller_name if self._room_note else ""))
                )
                if turn_speaker and turn_speaker != self._caller_name and user_text:
                    self._last_peer_sig = (letters(user_text), time.monotonic())
                    self._last_peer_text = user_text
                    self._last_peer_at = time.monotonic()
                await self.broadcast(
                    {
                        "type": "user.transcript",
                        "text": user_text,
                        "speaker": turn_speaker or None,
                        "delivery_hint": delivery_hint,
                        "prosody": prosody_obs.metrics if prosody_obs else None,
                        "speculative_hit": speculative_hit,
                    }
                )
            else:
                turn_speaker = ""

            snap_b64 = self._fresh_camera_b64() if attach_camera else None
            canvas_img_note = ""
            if self._pending_canvas_image_id:
                c_b64, c_note = await self._pending_canvas_image()
                if c_b64:
                    snap_b64 = c_b64
                    canvas_img_note = c_note
                    self._pending_canvas_image_id = ""

            reply = self._begin_reply(user_text)
            splitter = self._sentence_splitter(entity)
            full_reply_parts: list[str] = []
            spawned_tasks: list[BackgroundTask] = []
            spoken_regs: list[str] = []
            seg_idx = 0
            said: SpeechSegmentPlan | None = None
            knee_tone = ""
            explicit_tone = ""
            delivery = speculative_draft.delivery if speculative_draft is not None else None
            role = "reply" if self._direction_enabled(entity) else ""
            # One snapshot for both the private stage and its commit, even at the expiry boundary.
            same_avatar = speculative_draft is None or speculative_draft.entity == entity
            recent = ""
            if role and same_avatar:
                recent = (speculative_draft.recent_tone if speculative_draft else
                          self.embodiment.recent_delivery(entity, user_text))
            if delivery is None and (self._runtime_classifier() == "qwen4-bank2" or self._can_direct_draft(entity)):
                delivery = DraftTone(prior=recent)
            after_opening = False
            next_direction = ""
            arriving: asyncio.Task[Any] | None = None

            async def _speak_segment(seg_text: str, *, tone_override: str = "") -> None:
                nonlocal seg_idx, knee_tone, said, t_first_seg_ms, t_first_speak_ack_ms
                nonlocal staged_tts_hit, staged_pcm_ms, staged_frames
                nonlocal role, after_opening, next_direction, recent, arriving, delivery
                if arriving is not None:  # its story is told over it, and painting it is quick while nobody talks
                    await asyncio.wait({arriving}, timeout=SCENE_ARRIVES)
                    arriving = None
                if (seg_idx == 0 and self._asked_to_see is not None
                        and not (speculative_draft and speculative_draft.stage.commit)):  # it follows a line begun before it
                    await asyncio.wait({self._asked_to_see})
                if cancel_ev.is_set() or self._barge_epoch != turn_barge_epoch or not seg_text.strip():
                    return
                if seg_idx == 0 and t_first_seg_ms is None:
                    t_first_seg_ms = round((time.monotonic() - t0) * 1000.0, 1)
                if (seg_idx == 0 and speculative_draft is not None and not speculative_draft.stage.id
                        and self._begins_the_same(speculative_draft, seg_text, tone_override, role)):
                    delivery = speculative_draft.delivery
                if seg_idx == 0 and delivery is not None:
                    # Reuse the exact decision that produced the staged audio.
                    # A late classifier must never invalidate a ready utterance.
                    await self._read_reply(user_text, delivery_hint, delivery, seg_text)
                    knee_tone = delivery.freeze()
                    recent = delivery.prior if same_avatar else ""
                elif seg_idx == 0 and not knee_tone and tone_task is not None:
                    try:
                        wait_s = 0 if self._runtime_classifier() else (0.06 if speculative_hit else 0.14)
                        knee_tone = await asyncio.wait_for(tone_task, timeout=wait_s)
                    except Exception:
                        knee_tone = ""
                staged = speculative_draft.stage.direction if speculative_draft and seg_idx == 0 else None
                if staged and same_avatar and staged[0] == (seg_text, tone_override, role):
                    # Reuse the exact first decision and reapply current pack policy below.
                    plan = staged[1]
                else:
                    plan = self.embodiment.plan_segment(
                        seg_text,
                        explicit_tone=tone_override,
                        knee_tone="" if after_opening else knee_tone,
                        directed=delivery is not None,
                        reply_role=role,
                        recent_tone=recent,
                        caller_text=user_text,
                        mirror_register=None if after_opening else mirror_reg,
                        previous=None if after_opening else said,
                    )
                if seg_idx == 0 and hear_task is not None and not hear_task.done():
                    # Only wait for hear_turn if this turn will actually use warm conv_cache_.
                    provisional = self._finalize_speech_plan(plan, entity=entity)
                    if provisional.voice_register == "warm":
                        try:
                            await asyncio.wait_for(asyncio.shield(hear_task), timeout=0.65)
                        except Exception:
                            pass
                said = plan
                plan = self._finalize_speech_plan(plan, entity=entity)
                if not plan.text:
                    return
                conversational = role == "reply"
                if role:
                    # A completed tool result is a new thought. Do not make
                    # it inherit the preamble's register or the caller's tone.
                    if seg_idx == 0 or after_opening:
                        chosen = plan.holds[0] if plan.holds else plan.voice_register
                        level = {"playful": .76, "sarcastic": .6, "excited": .94, "angry": .9, "soft": .18, "upset": .3, "curious": .64}.get(chosen, .5)
                        self._tell_engine_energy(self.embodiment.observe_energy(None, level=level))
                    after_opening = role not in ("reply", "result")
                    role = "result" if after_opening else "reply"
                payload = plan.to_speak_payload(entity, queue=(seg_idx > 0))
                cache_hit = None
                voice_key = ""
                accepted = False
                self._speaking_live = True
                if seg_idx == 0 and self.hub is not None and hasattr(self.hub, "begin_speech_prefill"):
                    self.hub.begin_speech_prefill()
                try:
                    committed_staged = False
                    matching_stage = (
                        seg_idx == 0
                        and speculative_draft is not None
                        and same_avatar
                        and speculative_draft.stage.id
                        and plan.text == speculative_draft.stage.text
                        and plan.voice_register == speculative_draft.stage.register
                        and (speculative_draft.stage.payload is None
                             or speculative_draft.stage.payload == plan.to_speak_payload(entity, queue=False))
                    )
                    if matching_stage and not speculative_draft.stage.ack.is_set():
                        # Only an exact match can finish the prefill already underway.
                        # Bound it from launch, never add a fresh timeout at confirmation.
                        remaining = speculative_draft.stage.started_at + 0.230 - time.monotonic()
                        try:
                            await asyncio.wait_for(speculative_draft.stage.ack.wait(), timeout=max(0., remaining))
                        except asyncio.TimeoutError:
                            speculative_draft.stage.outcome = "stage_timeout"
                        if cancel_ev.is_set() or self._barge_epoch != turn_barge_epoch:
                            return
                    if matching_stage and speculative_draft.stage.outcome == "ready":
                        try:
                            speculative_draft.stage.commit = speculative_draft.stage.commit or self._track_aux(
                                self._commit_stage(speculative_draft, plan.mood))
                            cdata = await asyncio.shield(speculative_draft.stage.commit)
                            if cdata["committed"]:
                                speculative_draft.stage.outcome = "committed"
                                committed_staged = True
                                accepted = True
                                staged_tts_hit = True
                                cache_hit = cdata.get("prefix_cache_hit")
                                voice_key = cdata.get("voice_key", "")
                                staged_frames = int(cdata.get("staged_frames") or 0)
                                staged_pcm_ms = round(float(cdata.get("staged_pcm_ms") or 0.0), 1)
                                self._note_drama_spoken(entity, plan)
                                if t_first_speak_ack_ms is None:
                                    t_first_speak_ack_ms = round((time.monotonic() - t0) * 1000.0, 1)
                                if hasattr(self.hub, "release_voice"):
                                    self.hub.release_voice()
                        except Exception:
                            if policy(self.adapter).get("disconnect") == "detach":
                                # The device may already be playing. Never replay on a lost ACK.
                                speculative_draft.stage.outcome = "commit_unknown"
                                self._track_aux(self._tell_stage("cancel", speculative_draft.stage.id))
                                if hasattr(self.hub, "release_voice"):
                                    self.hub.release_voice()
                                return
                            committed_staged = False
                        if not committed_staged:
                            speculative_draft.stage.outcome = "commit_failed"

                    if not committed_staged:
                        if seg_idx == 0 and speculative_draft and speculative_draft.stage.id:
                            if speculative_draft.stage.outcome in ("ready", "in_flight"):
                                speculative_draft.stage.outcome = "plan_changed"
                            if speculative_draft.stage.task and not speculative_draft.stage.task.done():
                                speculative_draft.stage.task.cancel()
                            if speculative_draft.stage.commit is not None:
                                await self._take_back(speculative_draft.stage.commit)
                            else:
                                await self._tell_stage("cancel", speculative_draft.stage.id)
                        if cancel_ev.is_set() or self._barge_epoch != turn_barge_epoch:
                            return
                        hub_had_audio = self.hub is not None and bool(
                            getattr(self.hub, "speaking_hint", False)
                            or getattr(self.hub, "_last_broadcast_was_speaking", False)
                            or any(getattr(f, "is_speaking", False) for f in getattr(self.hub, "frame_q", ()))
                        )
                        if seg_idx == 0 and hub_had_audio and hasattr(self.hub, "silence_audio_queues"):
                            # Abort any still-playing old line on Glitter BEFORE bumping the hub's
                            # barge_gen so an in-flight `next_chunk` never receives and drops the
                            # new turn's Chunk 0 (first word).
                            await self._silence_engine()
                            self.hub.silence_audio_queues()
                        async with http.post(
                            f"{self.engine_url}/v1/live/speak",
                            json=payload,
                            timeout=aiohttp.ClientTimeout(total=30.0),
                        ) as sr:
                            if seg_idx == 0 and t_first_speak_ack_ms is None:
                                t_first_speak_ack_ms = round((time.monotonic() - t0) * 1000.0, 1)
                            if sr.status == 200 and not cancel_ev.is_set() and self._barge_epoch == turn_barge_epoch:
                                accepted = True
                                self._note_drama_spoken(entity, plan)
                                if role:
                                    voice_key, cache_hit = self._voice_receipt(sr)
                                begins = getattr(self.hub, "expect_speech" if seg_idx else "trim_idle_for_speech_onset", None)
                                if begins:
                                    begins()
                finally:
                    if seg_idx == 0 and self.hub is not None and hasattr(self.hub, "end_speech_prefill"):
                        self.hub.end_speech_prefill()
                # Only a fresh, accepted conversational delivery can seed another turn.
                # A held segment belongs to the same thought, so it never renews a carry.
                if accepted and plan.source not in ("held-register", "held-cue"):
                    next_direction = plan.holds[0] if conversational and plan.holds else ""
                spoken_regs.append(
                    f"{plan.voice_register}({explicit_tone or knee_tone})"
                    if (explicit_tone or knee_tone) and (explicit_tone or knee_tone) != plan.voice_register
                    else plan.voice_register
                )
                reply.said.append(seg_text.strip())
                await self.broadcast(
                    {
                        "type": "assistant.speak_segment",
                        "index": seg_idx,
                        "text": plan.text,
                        "voice_register": plan.voice_register,
                        "source": plan.source,
                        **({"delivery": delivery.trace()} if delivery is not None and seg_idx == 0 else {}),
                        "staged_tts_hit": staged_tts_hit if seg_idx == 0 else False,
                        **({"continue_conversation": plan.continue_conversation,
                            "prefix_cache_hit": cache_hit, "voice_key": voice_key} if role else {}),
                    }
                )
                seg_idx += 1

            async def _iter_events():
                nonlocal included_pending_ids, told
                begun = False
                while speculative_draft is not None:
                    if cancel_ev.is_set():
                        speculative_draft.cancel_event.set()
                        return
                    ev = await speculative_draft.queue.get()
                    if ev is None:
                        return
                    if ev.kind == "error" and not begun:
                        break  # asked again below, so that no request is lost with its draft
                    begun = True
                    yield ev
                identity = str(self.config.get("identity") or "") if self.adapter is self.agent_ws else ""
                bg_ctx, included_pending_ids = self.tool_manager.format_context_block(
                    include_pending_results=True
                )
                told = self._learned
                tools = self._tools()
                sys_hint, ctx_kw = self._split_prompt_context(
                    identity=identity, social_note=social_note, bg_ctx=bg_ctx, image_note=canvas_img_note, speaker=turn_speaker
                )
                extra_kw = self._adapter_stream_kwargs(
                    tools=tools,
                    extra_headers={"x-lloom-request-class": "foreground", "x-sparklive-bank": "0"},
                    **ctx_kw,
                )
                if policy(self.adapter).get("callerNotes"):
                    extra_kw["profile"] = self._call_profile
                if lull:
                    extra_kw["lull"] = lull
                prompt_text = self._diarize_prompt(user_text, turn_speaker) if not lull else user_text
                async for ev in self.adapter.stream_turn(
                    prompt_text,
                    system_hint=sys_hint,
                    history=self.history,
                    snapshot_b64=snap_b64,
                    cancel_event=cancel_ev,
                    **extra_kw,
                ):
                    yield ev

            listened_meta: dict[str, Any] | None = None
            try:
                async for ev in _iter_events():
                    if cancel_ev.is_set():
                        if speculative_draft is not None:
                            speculative_draft.cancel_event.set()
                        break
                    if ev.kind == "listen":
                        listened_meta = dict(ev.meta or {"action": "listen"})
                        break
                    if t_llm_ttft_ms is None and ev.kind in ("text_delta", "tool_call"):
                        t_llm_ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    if ev.kind == "text_delta" and ev.text:
                        full_reply_parts.append(ev.text)
                        if role and ev.meta.get("opening"):
                            role = ev.meta["opening"]
                        if ev.tone and not (delivery and self._direct_delivery() and delivery.write(ev.tone)):
                            explicit_tone = ev.tone
                        await self.broadcast({"type": "assistant.text_delta", "text": ev.text})
                        for seg in splitter.push(ev.text):
                            await _speak_segment(seg, tone_override=explicit_tone)
                    elif ev.kind == "tool_call" and ev.tool_calls:
                        # Flush any spoken acknowledgment buffered before the tool call immediately
                        for seg in splitter.flush():
                            await _speak_segment(seg, tone_override=explicit_tone)
                        for tc in ev.tool_calls:
                            if tc.get("name") == "canvas":
                                self._track_aux(self._mind_canvas(parse_tool_arguments(tc.get("arguments"))))
                                continue
                            if (tc.get("name") == "gesture" and self._moves is not None) or (
                                    tc.get("name") == "dream" and self._dreams):
                                asked = parse_tool_arguments(tc.get("arguments"))
                                # A dream drifts in under words. A gesture is made sooner without a voice.
                                line = str(asked.get("comment") or "").strip()[:140] if tc["name"] == "dream" else ""
                                if line and not full_reply_parts:
                                    full_reply_parts.append(line)
                                    await self.broadcast({"type": "assistant.text_delta", "text": line})
                                    for seg in [*splitter.push(line), *splitter.flush()]:
                                        await _speak_segment(seg, tone_override=explicit_tone)
                                moved = moved or tc["name"] == "gesture"
                                reply.did.append(tc)
                                act, what = (self.perform, "name") if tc["name"] == "gesture" else (self.dream, "show")
                                self._track_aux(act(entity, str(asked.get(what) or "")[:40], str(asked.get("description") or "")[:600]))
                                continue
                            task = await self.tool_manager.spawn(
                                str(tc.get("id") or ""),
                                str(tc.get("name") or ""),
                                tc.get("arguments") or {},
                                origin_user_text=user_text,
                            )
                            spawned_tasks.append(task)
                    elif ev.kind == "speech_complete" and (policy(self.adapter).get("preview") == "draft" or policy(self.adapter).get("disconnect") == "detach"):
                        # The user has committed this turn. A short prepared
                        # opening can play while the model finishes arguments.
                        for seg in splitter.flush():
                            await _speak_segment(seg, tone_override=explicit_tone)
                    elif ev.kind == "call_tool":
                        await self.broadcast({"type": "call.tool", "tool": ev.meta})
                    elif ev.kind == "forget":
                        self._track_aux(self.forget(entity, ev.gesture))
                    elif ev.kind == "direct":
                        if ev.mood:
                            await http.post(f"{self.engine_url}/v1/live/direct", json={"source": "bot", "mood": ev.mood})
                        if ev.gesture:
                            moved = True
                            self._track_aux(self.perform(entity, ev.gesture, ev.text))
                        if ev.scene:
                            for seg in splitter.flush():
                                await _speak_segment(seg, tone_override=explicit_tone)
                            coming = self._track_aux(self.dream(entity, ev.scene, ev.text))
                            arriving = coming if ev.scene == "scene" else None
                    elif ev.kind == "overlay" and ev.image_b64:
                        with contextlib.suppress(ValueError):
                            await self._film({"kind": "image", "data": ev.image_b64, "title": ev.caption})
                    elif ev.kind == "clear_overlay":
                        await self._film(None)
                    elif ev.kind == "error":
                        error = ev.error
                        if "Chat LLM Sparkle not loaded" in error:
                            error = (
                                "This box runs no language model, so this avatar has nothing to think with. "
                                "Open the Mind panel and choose a provider, or install the single-box profile."
                            )
                        await self.broadcast({"type": "call.error", "error": error})
                        return {"ok": False, "error": error}
                    elif ev.kind == "turn_end":
                        break

                if not cancel_ev.is_set() and listened_meta is None:
                    for seg in splitter.flush():
                        await _speak_segment(seg, tone_override=explicit_tone)
            except asyncio.CancelledError:
                if speculative_draft is not None:
                    speculative_draft.cancel_event.set()
                    for stage in (speculative_draft.stage, speculative_draft.before):
                        self._drop_stage(stage)
                    if speculative_draft.task and not speculative_draft.task.done():
                        speculative_draft.task.cancel()
                return {"ok": True, "cancelled": True}
            finally:
                self._speaking_live = False
                if speculative_draft is not None:
                    self._drop_stage(speculative_draft.before)  # nothing was said that began like it
                    if speculative_draft.stage.commit and speculative_draft.stage.outcome == "ready":
                        self._drop_stage(speculative_draft.stage)  # nor what was begun ahead of its turn
                if tone_task is not None and not tone_task.done():
                    tone_task.cancel()

            if listened_meta is not None and not cancel_ev.is_set():
                await self.broadcast(
                    {
                        "type": "assistant.listening",
                        "speaker": turn_speaker or None,
                        "participation": listened_meta,
                    }
                )
                print(
                    f"[call] entity={entity} action=listen reason={listened_meta.get('reason', 'model')} "
                    f"conf={listened_meta.get('confidence', 0):.2f} speaker={turn_speaker or 'caller'}",
                    flush=True,
                )
                self._fire_kv_warm()
                return {
                    "ok": True,
                    "action": "listen",
                    "user_text": user_text,
                    "reply_text": "",
                    "segments": 0,
                    "participation": listened_meta,
                }

            reply_text = "".join(full_reply_parts).strip()

            def draft_ms(at):
                return round((at - speculative_draft.started_at) * 1000, 1) if at else None

            draft_timing = {} if not speculative_draft else {
                "draft_token_ms": draft_ms(speculative_draft.first_token_at),
                "draft_phrase_ms": draft_ms(speculative_draft.first_segment_at),
                "stage_waiting_for": speculative_draft.missing_at_commit or None,
                "tone_status": delivery.status if delivery else None,
                "tone_backend": delivery.backend if delivery else None,
                "tone_ms": delivery.elapsed_ms if delivery else None,
                "directed": self._direction_enabled(entity),
            }
            stage_lead_ms = (
                round((t0 - speculative_draft.stage.started_at) * 1000, 1)
                if speculative_draft and speculative_draft.stage.started_at else None
            )
            if not cancel_ev.is_set():
                if included_pending_ids:
                    self.tool_manager.mark_delivered(included_pending_ids)
                if self._learned is told and told.get("learned") is not None:
                    self._times_told += 1
                    keep = 5 if told.get("working") else (3 if told.get("unasked") else 1)
                    if self._times_told >= keep:  # "where did you get that?" comes a turn or two later
                        self._learned, self._times_told = {}, 0
                if reply_text or moved:
                    # Lite owns a private, erasable working set for the duration of this call.
                    if policy(self.adapter).get("retainTranscript", True):
                        self.history += [*([{"role": "user", "content": user_text}] if user_text else ()), reply.answer(reply_text)]
                        self._trim_history()
                        reply.kept = True
                    if role and seg_idx and self._barge_epoch == turn_barge_epoch:
                        self.embodiment.remember_delivery(entity, next_direction)
                        if next_direction == "sarcastic":
                            self._track_aux(self._relax_smug_mood(turn_barge_epoch))
                    timing_payload = {
                        "stt_ms": t_stt_ms,
                        "llm_ttft_ms": t_llm_ttft_ms,
                        "first_segment_ms": t_first_seg_ms,
                        "first_speak_ack_ms": t_first_speak_ack_ms,
                        "speculative_headstart_ms": speculative_headstart_ms,
                        "stage_outcome": speculative_draft.stage.outcome if speculative_draft else "no_draft",
                        "stage_lead_ms": stage_lead_ms,
                        **draft_timing,
                        "stt_engine_ms": speculative_draft.stt_engine_ms if speculative_draft else None,
                        "staged_tts_hit": staged_tts_hit,
                        "staged_pcm_ms": staged_pcm_ms,
                        "staged_frames": staged_frames,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
                    }
                    await self.broadcast(
                        {
                            "type": "assistant.turn_end",
                            "text": reply_text,
                            "segments": seg_idx,
                            "speculative_hit": speculative_hit,
                            "spawned_tasks": [t.public_dict() for t in spawned_tasks],
                            "timing": timing_payload,
                            "elapsed_ms": timing_payload["elapsed_ms"],
                        }
                    )
                    regs_s = ",".join(spoken_regs) if spoken_regs else "none"
                    print(
                        f"[call] entity={entity} mode={self._voice_consistency_mode(entity)} "
                        f"segs={seg_idx} regs={regs_s} spec={int(speculative_hit)} staged={int(staged_tts_hit)} "
                        f"stt={t_stt_ms}ms ttft={t_llm_ttft_ms}ms ack={t_first_speak_ack_ms}ms "
                        + ("" if not policy(self.adapter).get("retainTranscript", True) else f"user={user_text[:80]!r} reply={reply_text[:100]!r}"),
                        flush=True,
                    )
                score = not lull and self._should_run_sparkscore_post_turn() and tone_task is None
                if reply_text or moved:
                    self._fire_kv_warm()
                if score or reply_text or moved:
                    self._track_aux(self._on_playback_drained(user_text, delivery_hint, score, reply_text))

            timing_out = {
                "stt_ms": t_stt_ms,
                "llm_ttft_ms": t_llm_ttft_ms,
                "first_segment_ms": t_first_seg_ms,
                "first_speak_ack_ms": t_first_speak_ack_ms,
                "speculative_headstart_ms": speculative_headstart_ms,
                "stage_outcome": speculative_draft.stage.outcome if speculative_draft else "no_draft",
                "stage_lead_ms": stage_lead_ms,
                **draft_timing,
                "stt_engine_ms": speculative_draft.stt_engine_ms if speculative_draft else None,
                "staged_tts_hit": staged_tts_hit,
                "staged_pcm_ms": staged_pcm_ms,
                "staged_frames": staged_frames,
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
            }
            result: dict[str, Any] = {
                "ok": True,
                "user_text": user_text,
                "reply_text": reply_text,
                "segments": seg_idx,
                "voice_tone": knee_tone or None,
                "delivery_hint": delivery_hint,
                "speculative_hit": speculative_hit,
                "staged_tts_hit": staged_tts_hit,
                "staged_pcm_ms": staged_pcm_ms,
                "staged_frames": staged_frames,
                "spawned_tasks": [t.public_dict() for t in spawned_tasks],
                "timing": timing_out,
                "elapsed_ms": timing_out["elapsed_ms"],
            }

        # Outside `_turn_lock`: if any background tool completed while this turn was running,
        # schedule quiet-channel delivery right away!
        if not cancel_ev.is_set() and self.tool_manager.pending_deliveries():
            self._schedule_pending_delivery()
        return result


VOICE_BRIDGE_KEY: Any = (
    web.AppKey("voice_bridge", VoiceCallBridge) if hasattr(web, "AppKey") else "voice_bridge"
)


def mount_bridge_routes(
    app: web.Application,
    *,
    engine_url: str,
    hub: Any = None,
    initial_config: dict[str, Any] | None = None,
) -> VoiceCallBridge:
    bridge = VoiceCallBridge(engine_url, hub=hub, initial_config=initial_config)
    app[VOICE_BRIDGE_KEY] = bridge

    async def _on_cleanup(_app: web.Application) -> None:
        await bridge.close()

    app.on_cleanup.append(_on_cleanup)

    async def get_config(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "config": bridge.public_config()})

    async def post_config(req: web.Request) -> web.Response:
        try:
            patch = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        if not isinstance(patch, dict):
            return web.json_response({"ok": False, "error": "config must be an object"}, status=400)
        local_only = sorted(k for k in ("binary", "cwd", "extra_args", "api_key_env") if k in patch)
        if local_only:
            return web.json_response(
                {"ok": False, "error": f"{', '.join(local_only)} cannot be set over the network"}, status=400
            )
        try:
            updated = await bridge.update_config(patch)
            return web.json_response({"ok": True, "config": updated})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def post_turn(req: web.Request) -> web.Response:
        if bridge._call_owner is not None:
            raise web.HTTPConflict(text="A private call is in progress")
        if bridge.minds and (bridge.minds.registry.bound or os.environ.get("SPARKLIVE_LITE_CMD")):
            # A standalone HTTP turn owns a single ephemeral ACP session. Only
            # a live socket may carry context, callbacks or grants across turns.
            if bridge._http_active or bridge.call_clients or bridge._turn_lock.locked():
                raise web.HTTPConflict(text="Another call is in progress")
            bridge._http_active = True
            try:
                return await http_turn(req)
            finally:
                try:
                    if bridge.config.get("_registration"):
                        await bridge.adapter.close()
                        bridge.forget_call()
                        bridge.embodiment.reset()
                        bridge._reset_drama_voice_history()
                        bridge._session_warmed = False
                finally:
                    bridge._http_active = False
        return await http_turn(req)

    async def http_turn(req):
        ctype = (req.content_type or "").lower()
        if "audio/" in ctype:
            raw = await req.read()
            res = await bridge.run_turn(audio_wav=raw)
            return web.json_response(res, status=200 if res.get("ok") else 500)
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        res = await bridge.run_turn(
            text=str(body.get("text") or ""),
            attach_camera=bool(body.get("attach_camera", False)),
        )
        return web.json_response(res, status=200 if res.get("ok") else 500)

    async def get_tasks(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "tasks": [t.public_dict() for t in bridge.tool_manager.list_tasks()],
                "tools": [t["function"]["name"] for t in bridge.tool_manager.openai_tools()],
            }
        )

    async def post_cancel_task(req: web.Request) -> web.Response:
        tid = req.match_info["task_id"]
        if tid == "all":
            n = await bridge.tool_manager.cancel_all(reason="http_cancel")
            return web.json_response({"ok": True, "cancelled_count": n})
        ok = await bridge.tool_manager.cancel(tid, reason="http_cancel")
        return web.json_response({"ok": ok, "task_id": tid}, status=200 if ok else 404)

    async def post_reset_turn(_req: web.Request) -> web.Response:
        bridge._cancel_speculative_draft(reason="manual_reset")
        bridge.vad.reset()
        bridge.fast_vad.reset()
        http = await bridge._session()
        await bridge.atd.reset_remote(http)
        return web.json_response({"ok": True})

    async def post_warm(_req: web.Request) -> web.Response:
        res = await bridge.warm_call_session()
        return web.json_response(res)

    async def ws_call(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=8 * 1024 * 1024)
        ws.call_protocol = req.query.get("call_protocol") == "1"
        ws.canvas = req.query.get("canvas") == "1"
        still_on = req.get(PRIVATE_CALL)
        caller = Caller(req.query.get("entity"), lambda line: ws.send_str('{"type":"call.mind","frame":' + line + "}")) if still_on else None
        if bridge.minds is not None:
            try:
                if not (bridge.call_clients or bridge._call_owner):
                    bridge.forget_call()  # now, and not when the last one hung up: its answer may still have been under way
                    if bridge._manner_found:
                        bridge._mind_sig = bridge._mind_sig and bridge._mind_sig[:1]
                await bridge._sync_mind(await bridge._resolve_entity(), caller)
            except (ValueError, OSError) as exc:
                raise web.HTTPConflict(text="Runtime binding unavailable") from exc
        capabilities = policy(bridge.adapter)
        exclusive = bool(capabilities.get("exclusive") or bridge.config.get("_registration"))
        if bridge._http_active or bridge._call_owner is not None or (exclusive and bridge.call_clients):
            raise web.HTTPConflict(text="This runtime supports one call at a time")
        if exclusive:
            bridge._call_owner = ws
            bridge._recent_reactions.clear()
            bridge._surprise_at = time.monotonic() + bridge._surprise_gap() / 4  # not as soon as somebody says hello
            bridge._shown.clear()
            bridge._lately.clear()
        try:
            if bridge.config.get("_registration") and not caller:
                await bridge.adapter._ready()
                capabilities = policy(bridge.adapter)
                bridge._set_draft_window()
            await ws.prepare(req)
        except BaseException:
            if exclusive:
                bridge._call_owner = None
            raise
        bridge.call_clients.add(ws)
        allow_profile = capabilities.get("callerNotes", False)
        async def authorize() -> bool:
            if capabilities.get("sessionTools") and local_session_owner(req) and os.environ.get("LITE_TOOLS") == "1":
                return await bridge.adapter.authorize(lambda job: bridge._track_aux(bridge._call_job(ws, job)))
            return False

        adapter = bridge.adapter
        async def warm():
            if caller:
                await adapter._ready()  # it answers over this very socket
                bridge._set_draft_window()
            bridge._consider_pause(began=True)
            if not bridge._session_warmed:
                await bridge.warm_call_session()

        async def watch():
            while not ws.closed:
                await asyncio.sleep(1)
                if not still_on():
                    await ws.close(code=1008)

        watching = bridge._track_aux(watch()) if caller else None

        async def forward(job):
            if not ws.closed and bridge.adapter is adapter and ws in bridge.call_clients:
                await bridge._tell_job(ws, job)

        try:
            if capabilities and not capabilities.get("sessionTools"):
                adapter.on_job = lambda job: bridge._track_aux(forward(job))
            tools_enabled = await authorize()
            bridge._track_aux(warm())
            await ws.send_json(wire_event(ws, {"type": "bridge.hello", "config": bridge.public_config(),
                                             "captions": hasattr(bridge.hub, "voice_frames_due"),
                                             "callerNotes": allow_profile, "sessionTools": tools_enabled,
                                             "localReview": local_call_review(req, adapter)}))
            for up in bridge._canvas.again() if ws.canvas else ():
                await ws.send_json({"type": "call.canvas", "canvas": up})
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    await bridge.ingest_mic_pcm16k(bytes(msg.data), owner=ws)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    mtype = incoming_event(str(data.get("type") or ""))
                    if mtype == "call.profile" and allow_profile:
                        key = data.get("key")
                        if isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key):
                            bridge._call_profile = key
                            bridge._fire_kv_warm()  # what is known about them
                        allow_profile = False
                    elif tools_enabled and mtype in ("call.cancel", "call.upload", "call.displayed"):
                        op = mtype.split(".")[1] if mtype != "call.cancel" else "cancel_job"
                        result = await bridge.adapter.control_job(op, data)
                        await ws.send_json(wire_event(ws, {"type": "call.receipt", "op": op, **result}))
                    elif mtype == "call.mind" and caller:
                        caller.heard(data.get("frame"))
                    elif mtype == "caller.turn" and bridge._call_owner is ws:
                        bridge._caller_turn(data)
                    elif mtype == "call.room" and bridge._call_owner is ws:
                        bridge._set_call_room(data)
                    elif mtype == "call.canvas":
                        await bridge._canvas_heard(data.get("canvas"))
                    elif mtype == "call.canvas.sync" and (bridge._call_owner is ws or ws.canvas):
                        await bridge.sync_canvas(
                            data.get("canvas"),
                            author=str(data.get("author") or ""),
                            exclude_ws=ws,
                            replay=bool(data.get("replay")),
                        )
                    elif mtype == "user.text":
                        allow_profile = False
                        bridge._launch_turn(
                            text=str(data.get("text") or ""),
                            attach_camera=bool(
                                data["attach_camera"] if "attach_camera" in data else bridge._camera_active
                            ),
                            speaker=str(data.get("speaker") or ""),
                        )
                    elif mtype == "user.audio_wav" and data.get("wav_b64"):
                        allow_profile = False
                        wav_bytes = base64.b64decode(str(data["wav_b64"]))
                        bridge._launch_turn(
                            audio_wav=wav_bytes,
                            attach_camera=bool(
                                data["attach_camera"] if "attach_camera" in data else bridge._camera_active
                            ),
                        )
                    elif mtype == "user.dream":  # from the page. The mind has a tool for it
                        bridge._track_aux(bridge.dream(
                            await bridge._resolve_entity(), str(data.get("show") or ""), str(data.get("text") or "")[:600]))
                    elif mtype == "user.barge_in":
                        await bridge.barge_in(reason="client_barge_in")
                    elif mtype == "tool.cancel" and data.get("task_id"):
                        tid = str(data["task_id"])
                        if tid == "all":
                            await bridge.tool_manager.cancel_all(reason="ws_cancel")
                        else:
                            await bridge.tool_manager.cancel(tid, reason="ws_cancel")
                    elif mtype == "camera.frame" and data.get("jpeg_b64"):
                        await bridge.ingest_camera_frame(
                            str(data["jpeg_b64"]),
                            motion_score=float(data.get("motion_score", 0.0) or 0.0),
                            source=str(data.get("source") or ""),
                        )
                    elif mtype == "camera.stop":
                        bridge.clear_camera()
                    elif mtype == "bridge.clear_history":
                        if exclusive:
                            await bridge.barge_in(reason="history_clear")
                            bridge._call_job_id = ""
                            bridge._answers.clear()
                            await bridge.adapter.close()
                            tools_enabled = await authorize()
                        bridge.forget_call()
                        await bridge.canvas({"op": "hide"})
                        bridge.embodiment.reset()
                        bridge._reset_drama_voice_history()
                        await ws.send_json({"type": "bridge.history_cleared"})
        finally:
            if watching:
                watching.cancel()
            bridge.call_clients.discard(ws)
            if not bridge.call_clients:
                bridge._track_aux(bridge.leave_scene())
                bridge._track_aux(bridge.canvas({"op": "hide"}))
                guard = getattr(bridge.hub, "echo_guard", None)
                if guard is not None:
                    guard.reset()
                if capabilities and not exclusive:
                    adapter.on_job = None
                    await adapter.close()
                bridge.embodiment.clear_delivery()
                bridge.clear_camera()
            if exclusive:
                bridge._call_job_id = ""
                bridge._answers.clear()
                bridge._call_profile = None
                try:
                    await bridge.barge_in(reason="call_closed")
                    adapter.on_job = None
                    await adapter.close()
                    bridge.forget_call()
                    await bridge.canvas({"op": "hide"})  # what a job still put there after the page had gone
                    bridge.embodiment.reset()
                    bridge._reset_drama_voice_history()
                    bridge._session_warmed = False
                    bridge.vad.reset()
                    bridge.fast_vad.reset()
                    bridge.atd.reset_local()
                finally:
                    if caller:
                        bridge._mind_sig = None
                    bridge._call_owner = None
        return ws

    async def live_canvas(req: web.Request) -> web.Response:
        try:
            if req.method == "POST":
                await bridge.canvas(await req.json())
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, **bridge._canvas.state()})

    async def ws_agent(req: web.Request) -> web.WebSocketResponse:
        expected_tok = os.environ.get("SPARKLIVE_AGENT_TOKEN", "").strip()
        if expected_tok:
            got = req.query.get("token") or (req.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            if got != expected_tok:
                return web.Response(status=401, text="Unauthorized agent token")
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=16 * 1024 * 1024)
        await ws.prepare(req)
        info = {"name": req.query.get("name") or "custom-agent", "connected_at": time.time()}
        bridge.agent_ws.attach(ws, info)
        await bridge.broadcast({"type": "bridge.agent_connected", "agent": info})
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    bridge.agent_ws.handle_incoming(data)
        finally:
            bridge.agent_ws.detach(ws)
            await bridge.broadcast({"type": "bridge.agent_disconnected"})
        return ws

    app.router.add_get("/v1/bridge/config", get_config)
    app.router.add_post("/v1/bridge/config", post_config)
    app.router.add_post("/v1/bridge/turn", post_turn)
    app.router.add_get("/v1/bridge/tasks", get_tasks)
    app.router.add_post("/v1/bridge/tasks/{task_id}/cancel", post_cancel_task)
    app.router.add_post("/v1/bridge/turn/reset", post_reset_turn)
    app.router.add_post("/v1/bridge/warm", post_warm)
    app.router.add_get("/v1/live/canvas", live_canvas)
    app.router.add_post("/v1/live/canvas", live_canvas)
    app.router.add_get("/ws/call", ws_call)
    app.router.add_get("/ws/agent", ws_agent)
    return bridge
