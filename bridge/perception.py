# SPDX-License-Identifier: Apache-2.0
"""Camera, microphone and native Glitter evidence. No I/O on the media loop."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import secrets
import time

from .conference import Conference
from .embodiment import HumanProsodyTracker, VISION_ATTENTION_CRITERIA, VISION_EMOTION_CRITERIA

EMOTIONS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")


@dataclass(frozen=True)
class Cue:
    source: str
    kind: str
    value: str
    score: float
    at: float
    # Private evidence, excluded from the wire format.
    vector: object = field(default=None, repr=False, compare=False)

    def fresh(self, now):
        return 0 <= now - self.at <= (15 if self.source == "vision" else 4)


class Delivery(str):
    """String-compatible hint for old adapters with optional structured evidence for ACP."""
    def __new__(cls, text, cues, now):
        obj = super().__new__(cls, text)
        obj.observations = {"version": 1, "cues": [
            dict(source=c.source, kind=c.kind, value=c.value, age_ms=int(1000 * (now - c.at)),
                 score=round(c.score, 4)) for c in cues
        ]}
        return obj


def native(data, stamp, pooled=None):
    """Interpret only finite, versioned model output. Margins are not probabilities."""
    if not isinstance(data, dict) or data.get("version") != 1:
        return ()
    def number(v):
        return type(v) in (int, float) and -10000 <= v <= 10000
    cues = []
    raised = data.get("raised")
    if number(raised) and .95 <= raised <= 1:
        cues.append(Cue("audio", "intensity", "raised", raised, stamp))
    for key, threshold in (("laugh", 1.988), ("sigh", 2.365)):
        score = data.get(key)
        if number(score) and score >= threshold:
            cues.append(Cue("audio", "event", key, score, stamp))
        elif key == "sigh" and number(score) and score >= 1.434:
            cues.append(Cue("audio", "event", "possible sigh or exhale", score, stamp))
    logits = data.get("affect_logits")
    if isinstance(logits, list) and len(logits) == len(EMOTIONS) and all(map(number, logits)):
        if pooled and -.12 <= stamp - pooled[0] <= .2:
            logits = [(a + float(b)) / 1.7 for a, b in zip(logits, pooled[1])]
        if len(logits) == len(EMOTIONS) and all(map(number, logits)):
            peak = max(logits)
            score = 1 / sum(math.exp(v - peak) for v in logits)
            label = EMOTIONS[logits.index(peak)]
            if score >= .50 and label != "neutral":
                cues.append(Cue("audio", "affect", label, score, stamp))
    return tuple(cues)


class Perception:
    def __init__(self):
        self.enabled = os.getenv("SPARKLIVE_PERCEPTION") == "1"
        self.root = os.getenv("SPARKLIVE_PERCEPTION_DIR") if self.enabled else None
        self.shared = os.getenv("SPARKLIVE_SHARED_CALL") == "1"
        self.gallery = os.getenv("SPARKLIVE_VOICE_GALLERY") if self.shared else None
        self.identify = self.root and self.shared and (self.gallery or os.getenv("SPARKLIVE_ANONYMOUS_VOICES") == "1")
        self.rolling = self.enabled and os.getenv("SPARKLIVE_VOCAL_EVENTS") == "1"
        self.event_job = None
        self.verifier = self.listener = None
        self.voice_job = self.stream_job = None
        self.legacy_identify = self.identify
        self.people_root = os.getenv("SPARKLIVE_PEOPLE_DIR") or "/opt/sparklive/people"
        self.acoustic_config = None
        # Resolve packaged CPU assets once, never on a microphone callback.
        self.packaged_events = (os.getenv("SPARKLIVE_PERCEPTION") != "0" and
                                (Path(self.people_root) / "laugh.onnx").is_file())
        self.face_job = self.face = None
        self.generation = self.serial = 0
        self.reset()

    def clear_audio(self):
        self.serial += 1
        self.tail = bytearray()
        self.events = ()
        self.pool = None
        self.last = 0.
        self.voiced = 0.
        self.recent = bytearray()
        self.prefetched = None
        self.first_voice = self.completed_voice = None
        self.mixed = False
        self.candidate_id = None
        self.next_event = self.next_voice = 0.

    def reset(self):
        self.generation += 1
        self.people = self.binding = None
        if self.acoustic_config is not None:
            self.enabled, self.root = self.acoustic_config
            self.acoustic_config = None
        self.identify = self.legacy_identify
        self.next_face = 0.
        self.clear_audio()
        self.vision = ()
        self.profiles = {}
        self.anonymous = {}
        self.seats = {}
        self.room = Conference(os.getenv("SPARKLIVE_CONFERENCE", "auto"))
        self.previewed = None
        self.turn = 0
        self.repaired_at = -math.inf

    async def connect(self, binding, state):
        if not binding or os.getenv("SPARKLIVE_PEOPLE") == "0" or self.legacy_identify:
            return
        from .people import People
        generation = self.generation
        try:
            book = await People.open(state, binding)
        except Exception as exc:
            logging.getLogger(__name__).warning("People unavailable (%s)", type(exc).__name__)
            return
        if generation == self.generation:
            self.people, self.binding, self.identify = book, binding, True
            if self.packaged_events and not self.root:
                self.acoustic_config = self.enabled, self.root
                self.enabled, self.root = True, self.people_root
                if self.listener is None:
                    self._submit("stream_job", self._run, b"", self.serial)
            if self.voice_job is False:
                self.voice_job = None
            if self.face_job is False:
                self.face_job = None
            if self.verifier is None:
                self._submit("voice_job", self._verify, None)

    def _look(self, jpeg):
        if self.face is None:
            from .face import Face
            self.face = Face(self.people_root)
        return self.face.read(jpeg)

    def camera(self, jpeg):
        book, now = self.people, time.monotonic()
        if not book or now < self.next_face:
            return
        epoch = book.camera_epoch
        job = self._submit("face_job", self._look, jpeg)
        if job is None:
            return
        self.next_face = now + .45

        def observed(f):
            if (book is self.people and epoch == book.camera_epoch
                    and not f.cancelled() and not f.exception()):
                book.see(f.result(), now)
        job.add_done_callback(observed)

    def begin(self):
        self.turn += 1
        self.first_voice = self.completed_voice = None
        self.mixed = False
        self.candidate_id = None
        self.prefetched = None
        self.next_voice = 0.
        # Preserve the onset that made VAD open. A quiet inhalation may lead
        # the first voiced frame by several hundred milliseconds.
        del self.recent[:-12800]

    @property
    def key(self):
        return self.generation, self.turn

    def see(self, answers, at):
        def make(key, allowed):
            item = answers.get(key)
            if isinstance(item, dict):
                label = item.get("choice")
                score = item.get("confidence")
                if (isinstance(label, str) and label in allowed and type(score) in (int, float)
                        and .8 <= score <= 1):
                    return Cue("vision", key, label, score, at)
        presence = make("people_count", {"none", "one", "two_or_more"})
        cues = [presence]
        if presence and presence.value == "one":
            cues.extend((make("emotion", VISION_EMOTION_CRITERIA), make("attention", VISION_ATTENTION_CRITERIA)))
        self.vision = tuple(c for c in cues if c)

    def _run(self, chunk, serial):
        if self.listener is None:
            from .acoustic_context import Listener
            self.listener = Listener(self.root)
        return self.listener.run(chunk, serial)

    def _verify(self, wav, raw=False):
        if self.verifier is None:
            from .acoustic_context import Verifier
            self.verifier = Verifier(self.root if self.legacy_identify else self.people_root, self.gallery,
                                     conversation=not self.legacy_identify)
        return self.verifier.read(wav, raw) if wav else None

    def _submit(self, lane, fn, *args):
        current = getattr(self, lane)
        if current is False or (current and not current.done()):
            return None
        job = asyncio.get_running_loop().run_in_executor(None, fn, *args)
        setattr(self, lane, job)
        def observe(f):
            if not f.cancelled() and f.exception() and getattr(self, lane) is f:
                setattr(self, lane, False)
                logging.getLogger(__name__).warning("Disabling %s (%s)", lane, type(f.exception()).__name__)
        job.add_done_callback(observe)
        return job

    def warm(self):
        if self.root and self.listener is None:
            self._submit("stream_job", self._run, b"", self.serial)
        if self.identify and self.verifier is None:
            self._submit("voice_job", self._verify, None)

    def listen(self, pcm, playing, *, schedule=None, speech=False):
        if playing:
            if self.last or self.events or self.pool:
                self.clear_audio()
            return
        if not pcm or len(pcm) % 2 or not (self.root or self.rolling or self.people):
            return
        now = time.monotonic()
        if now - self.last > .5 or len(self.tail) > 12800:
            self.clear_audio()
        self.last = now
        if max(map(abs, memoryview(pcm).cast("h")[::4]), default=0) >= 150:
            self.voiced = now
        if now - self.voiced > .48:
            if self.tail or self.pool or self.voiced:
                self.tail.clear()
                self.serial += 1
                self.voiced, self.pool = 0., None
                self.recent.clear()
            return
        # One pending window each. Voice matching starts while the speaker is
        # still talking, so it has no deadline on the reply path.
        if self.identify or self.rolling:
            self.recent.extend(pcm[-128000:])
            del self.recent[:-128000]
            if (self.identify and speech and now >= self.next_voice and len(self.recent) >= 32000
                    and now - self.voiced < .2):
                handle = self._submit("voice_job", self._verify, bytes(self.recent if self.people else self.recent[-80000:]), True)
                if handle is not None:
                    self.prefetched = self.key, now, handle
                    if self.people:
                        handle.add_done_callback(lambda f, key=self.key: self._sample_voice(f, key, now))
                    self.next_voice = now + .42
            if (self.rolling and schedule and now >= self.next_event and len(self.recent) >= 16000
                    and (not self.event_job or self.event_job.done())):
                self.next_event = now + .25
                self.event_job = schedule(bytes(self.recent[-64000:]), self.serial, now)
        if not self.root or self.stream_job is False:
            return
        self.tail.extend(pcm[-12800:])
        if len(self.tail) < 1280:
            return
        n = len(self.tail) // 320 * 320
        serial = self.serial
        job = self._submit("stream_job", self._run, bytes(self.tail[:n]), serial)
        if job is None:
            return
        del self.tail[:n]

        def publish(f):
            if f.cancelled() or f.exception() or serial != self.serial:
                return
            laugh, logits = f.result()
            if logits is not None:
                self.pool = now, logits
            if laugh >= .9787:
                self.event(Cue("audio", "event", "laugh", laugh, now))
        job.add_done_callback(publish)

    def _sample_voice(self, future, key, stamp):
        if (self.key != key or not self.people or future.cancelled() or future.exception()
                or future.result() is None):
            return
        voice = future.result()
        self.completed_voice = key, stamp, future
        if self.first_voice is None:
            self.first_voice = voice
        elif float(self.first_voice @ voice) < .38:
            self.mixed = True

    def event(self, cue):
        # A delayed rolling observation cannot replace a more recent sound.
        if not self.events or cue.at >= self.events[-1].at:
            self.events = (cue,)

    def start(self, wav):
        if self.identify:
            if self.prefetched:
                key, stamp, job = self.prefetched
                if key == self.key and time.monotonic() - stamp < .65:
                    return job
            return self._submit("voice_job", self._verify, wav)

    def speaker(self, v, stamp):
        refs = self.verifier.refs if self.gallery else self.anonymous
        ranked = sorted(((float(v @ ref), name) for name, ref in refs.items()), reverse=True)
        if ranked:
            score, name = ranked[0]
            if score >= .78 and (len(ranked) == 1 or score - ranked[1][0] >= .15):
                return Cue("audio", "speaker", name, score, stamp)
            if score > .45:
                return None
        if not self.gallery and len(refs) < 8:
            return Cue("audio", "speaker", f"Voice{len(refs)+1}", 0., stamp, vector=v)

    def finish(self, key, job, data, stamp, text=""):
        if self.people and key == self.key:
            cues = native(data, stamp, self.pool) if self.enabled else ()
            book = self.people
            sight = book.snapshot(stamp)
            if sight and sight[1] == book.last_pair:
                sight = None
            if any(c.kind == "people_count" and c.value == "two_or_more" and c.fresh(stamp) for c in self.vision):
                sight = None
            if job and not job.done() and self.completed_voice:
                old_key, at, completed = self.completed_voice
                if key == old_key and 0 <= stamp - at < .55:
                    job = completed
            voice = (job.result() if job and job.done() and not job.cancelled() and not job.exception() else None)
            if self.mixed or (voice is not None and self.first_voice is not None
                              and float(self.first_voice @ voice) < .38):
                voice = job = None
            self.candidate_id = self.candidate_id or secrets.token_hex(16)
            match = book.encounter(voice, sight, text, self.candidate_id) if voice is not None else None
            # If STT won the race, a later embedding can teach the next turn.
            # A cancelled draft never attaches a learning callback.
            evidence = (book, book.camera_epoch, match, job, sight, text)
            tag = match.public().get("id", "") if match else ""
            return cues + (Cue("audio", "person", tag, 0., stamp, evidence),)
        if key != self.key or not self.enabled:
            return ()
        cues = native(data, stamp, self.pool)
        if job and job.done() and not job.cancelled() and not job.exception() and job.result() is not None:
            who = self.speaker(job.result(), stamp)
            if who:
                cues += (who,)
        return cues

    def missed_speech(self, prosody, cues):
        """Acknowledge a substantial untranscribed burst just once in group calls."""
        now = time.monotonic()
        if not (self.enabled and self.shared and isinstance(prosody, dict)) or now - self.repaired_at < 10:
            return False
        if any(c.kind == "event" and c.fresh(now) for c in (*self.events, *cues)):
            return False
        for key, minimum in (("active_secs", .9), ("voicing_pct", 50), ("speech_ratio", .45)):
            v = prosody.get(key)
            if type(v) not in (int, float) or not math.isfinite(v) or v < minimum:
                return False
        self.repaired_at = now
        return True

    def caller(self, cues):
        """Call-local seat for a committed turn. Keep notebook keys off the wire."""
        from .people import introduction
        for cue in cues:
            if cue.kind != "person":
                continue
            book, epoch, match, _, _, text = cue.vector
            if not match or not book or book is not self.people or epoch != book.camera_epoch:
                break
            public = match.public()
            key = public.get("id")
            if not key or public["via"] == "face":
                break
            if key not in self.seats and len(self.seats) >= 128:
                break
            return dict(caller=self.seats.setdefault(key, len(self.seats)+1),
                        introduced=introduction(text), name=public["name"], via=public["via"])
        return {"via": "uncertain"}

    def preview(self):
        """A tentative highlight only. No learning, no naming, no new seats."""
        sample = self.completed_voice
        if not sample or self.previewed is sample or not self.people:
            return
        self.previewed = sample
        key, stamp, future = sample
        if key != self.key or time.monotonic() - stamp > .6:
            return
        match = None if self.mixed else self.people.encounter(voice=future.result())
        public = match.public() if match else {}
        seat = self.seats.get(public.get("id"))
        if seat and public.get("score", 0.) >= .63:
            return dict(caller=seat, via="voice")
        return {"via": "uncertain"}

    def commit(self, cues):
        for c in cues:
            if c.kind == "person" and self.people is not None:
                self._learn(*c.vector)
            if c.kind == "speaker" and c.vector is not None:
                self.anonymous.setdefault(c.value, c.vector)
        self.clear_audio()

    def _learn(self, book, epoch, match, job, sight, text):
        if not text or book is not self.people or epoch != book.camera_epoch:
            return
        if sight:
            book.last_pair = sight[1]
        if match:
            book.commit(match)
        elif job:
            def later(f):
                if (book is self.people and epoch == book.camera_epoch and not f.cancelled()
                        and not f.exception() and f.result() is not None):
                    book.commit(book.encounter(f.result(), sight, text))
            job.add_done_callback(later)

    def tracker(self, fallback, cues):
        if not self.identify:
            return fallback
        name = next((c.value for c in cues if c.kind in ("speaker", "person")), "")
        return self.profiles.setdefault(name, HumanProsodyTracker())

    def describe(self, note, cues, now=None):
        if not self.enabled and not self.people:
            return note
        now = time.monotonic() if now is None else now
        person = None
        if self.people:
            candidate = next((c for c in cues if c.kind == "person"), None)
            if candidate:
                book, epoch, match, *_ = candidate.vector
                if book is self.people and epoch == book.camera_epoch and candidate.fresh(now):
                    person = match.public() if match else {"via": "uncertain"}
            else:
                match = self.people.encounter(sight=self.people.snapshot(now))
                if match:
                    person = match.public()
        cues = tuple(c for c in cues if c.kind != "person")
        if not self.enabled:
            cues = ()
        current = {(c.kind, c.value): c for c in (*self.vision, *self.events, *cues) if self.enabled and c.fresh(now)}
        events = [c for c in current.values() if c.kind == "event"]
        if len(events) > 1:
            # Avoid attributing incompatible simultaneous sounds to one person.
            latest = max(c.at for c in events)
            events = [c for c in events if latest - c.at < .4]
            current = {k: c for k, c in current.items() if c.kind != "event"}
            if len(events) == 1 or all("sigh" in c.value for c in events):
                c = max(events, key=lambda e: e.score)
                current[(c.kind, c.value)] = c
        descriptions = []
        for c in current.values():
            if c.kind == "attention" and c.value in ("looking_away", "stepping_away"):
                descriptions.append("on camera, " + c.value.replace("_", " "))
            elif c.kind == "people_count" and c.value == "two_or_more":
                descriptions.append("multiple people visible, face may belong to someone else")
            elif c.kind == "speaker":
                descriptions.append("possible voice match " + c.value)
            elif c.kind == "intensity":
                descriptions.append("voice sounds raised")
            elif c.kind == "event":
                descriptions.append("recent " + c.value + " sound")
            elif c.kind == "affect":
                descriptions.append("weak vocal cue of " + c.value)
        hint = "Tentative cues: " + ", ".join(descriptions) + "." if descriptions else ""
        out = Delivery(" ".join(filter(None, (note, hint))), current.values(), now)
        if person:
            out.observations["person"] = person
            out.binding = self.binding
        return out
