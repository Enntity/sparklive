# SPDX-License-Identifier: Apache-2.0
"""Local, fallible familiarity. A track is never a principal or a caller capability."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import tempfile
import time

import numpy as np

from .acoustic_context import unit

# Serialize atomic snapshots and the next call's load, including rapid reconnects.
_DISK = ThreadPoolExecutor(1, thread_name_prefix="people")
LIMIT = 128
TTL = 180 * 86400
NAME = r"[^\W\d_]+(?:[-'’][^\W\d_]+)?"
INTRO = re.compile(
    rf"^(?:(?:hey|hi|hello)(?:,? {NAME})?[,!. ]+|(?:um|uh|and|actually|no|sorry)[,!. ]+)?"
    rf"(?P<form>my name is|my name's|call me|i'm|i am|it's|this is) "
    rf"(?P<name>{NAME})(?: again| here)?(?=[.,!]| and |$)", re.I)
# Narrow self-reports only. Never take a name from the assistant, an address,
# an arbitrary mention, a profile owner or a third person's introduction.
NON_NAMES = set("fine good great happy sad tired ready sorry back here okay ok just right wrong "
                "excited late done hungry coming listening calling sick confused serious curious "
                "busy home alone sure bored afraid grateful now me not awesome cool terrible "
                "wonderful amazing perfect angry joking kidding better".split())


def introduction(text):
    text = " ".join(text[:240].replace("’", "'").split())
    m = INTRO.match(text)
    if not m:
        return ""
    name = m["name"]
    if not 2 <= len(name) <= 32 or not all(ch.isalpha() or ch in "-'" for ch in name) or name.casefold() in NON_NAMES:
        return ""
    if m["form"].lower() in ("i'm", "i am", "it's", "this is") and not name[0].isupper():
        return ""
    return name


def vector(v, size):
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float32)
    if a.shape != (size,):
        raise ValueError("incompatible vector")
    return unit(a)


@dataclass(frozen=True)
class Track:
    id: str
    seen: int
    count: int = 0
    name: str = ""
    voice: object = field(default=None, repr=False)
    face: object = field(default=None, repr=False)
    # Pending pair is never used to recognize a face on its own.
    pending: object = field(default=None, repr=False)


@dataclass(frozen=True)
class Encounter:
    track: Track
    via: str
    returning: bool
    score: float
    name: str = ""
    conflict: bool = False
    # Ambiguous observations stay in this call. Never expose a tentative
    # reference as an identity or write it to the persisted gallery.
    provisional: object = field(default=None, repr=False)

    def public(self):
        # Internal clustering can continue while personal recall stays
        # closed. Do not expose even the stable notebook key on weak audio.
        if self.conflict or (self.returning and self.via == "voice" and self.score < .60):
            return {"via": "uncertain"}
        return dict(id=self.track.id, via=self.via, familiar=self.returning,
                    name=self.name, score=round(min(1., self.score), 4))


def scope_for(binding):
    # Passing Lite credentials rotate on every gateway restart. Its avatar
    # persists. Full and Lite never share a namespace, even for the same slug.
    owner = getattr(binding, "subject", "") if binding.kept else ""
    key = json.dumps([binding.kind, binding.pack, owner])
    return hashlib.sha256(key.encode()).hexdigest()


def _read(path):
    if not path.exists():
        return {}
    if (path.is_symlink() or path.parent.is_symlink() or path.parent.stat().st_mode & 0o077
            or path.stat().st_mode & 0o077 or path.stat().st_size > 4_000_000):
        raise ValueError("invalid people file")
    data = json.loads(path.read_bytes())
    if data["version"] != 1 or len(data["tracks"]) > LIMIT:
        raise ValueError("incompatible people file")
    tracks = {}
    for row in data["tracks"]:
        if not re.fullmatch("[a-f0-9]{32}", row["id"]) or (row["name"] and
                (len(row["name"]) > 32 or not re.fullmatch(NAME, row["name"]))):
            raise ValueError("invalid track")
        if row["seen"] < time.time() - TTL:
            continue
        for key, size in (("voice", 192), ("face", 128), ("pending", 128)):
            row[key] = vector(row[key], size)
        t = Track(**row)
        if (type(t.count) is not int or t.count < 1 or type(t.seen) is not int or
                (t.voice is None and (t.name or t.face is None or t.pending is not None))):
            raise ValueError("invalid profile")
        tracks[t.id] = t
    if len(tracks) != len(data["tracks"]):
        _write(path, tuple(tracks.values()))
    return tracks


def _write(path, tracks):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.is_symlink() or path.parent.stat().st_mode & 0o077:
        raise PermissionError("unsafe people directory")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "tracks"
        with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(dict(version=1, tracks=[asdict(t) for t in tracks]), out,
                      default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":"))
            out.flush()
            os.fsync(out.fileno())
        os.replace(target, path)


def _saved(f):
    if not f.cancelled() and f.exception():
        logging.getLogger(__name__).warning("Cannot save local familiarity (%s)", type(f.exception()).__name__)


class People:
    def __init__(self, tracks=None, path=None):
        self.tracks = tracks or {}
        self.path = path
        self.last_save = None
        self.provisional = {}
        self.clear_camera()

    @classmethod
    async def open(cls, state, binding):
        # Recognition follows the same lifetime as the mind. Lite and
        # transient bindings never load a previous conversation's gallery.
        if binding.kind != "full" or not binding.kept:
            return cls()
        path = Path(state) / "people" / (scope_for(binding) + ".json")
        tracks = await asyncio.wrap_future(_DISK.submit(_read, path))
        return cls(tracks, path)

    def forget(self, track_id):
        self.provisional.pop(track_id, None)
        if self.tracks.pop(track_id, None) is not None:
            self._save()
            return True
        return False

    def _save(self):
        if self.path:
            if self.last_save:
                self.last_save.cancel()  # coalesce snapshots not yet running
            self.last_save = _DISK.submit(_write, self.path, tuple(self.tracks.values()))
            self.last_save.add_done_callback(_saved)

    def clear_camera(self):
        self.face_run = 0
        self.last_pair = None
        self.sighting = None
        self.stable = None
        self.camera_epoch = getattr(self, "camera_epoch", 0) + 1

    def see(self, face, stamp):
        prev, recent = self.sighting, self.stable
        self.stable = None
        self.sighting = (face, stamp) if face is not None else None
        # A turn of the head can disagree with the immediately preceding
        # angle. Check the stable track as well, but never bridge a gap.
        if face is None or not prev or not .15 <= stamp - prev[1] <= 2.5:
            self.face_run = 0
            return
        similarity = float(face @ prev[0])
        if similarity >= .62 or (recent and similarity >= .50 and float(face @ recent[0]) >= .64):
            self.stable = unit(face + (recent or prev)[0]), stamp
            self.face_run += 1
            if self.face_run == 3:
                # A silent visitor can become familiar too. Only learn from
                # sustained solo presence. No name or voice is inferred here.
                ref, score, tie = self._best("face", self.stable[0])
                if score < .37 and len(self.tracks) < LIMIT:
                    ref = Track(secrets.token_hex(16), int(time.time()), count=2, face=self.stable[0])
                    self.tracks[ref.id] = ref
                    self._save()
                elif score >= .65 and not tie and ref.voice is None:
                    self.tracks[ref.id] = replace(ref, seen=int(time.time()), count=ref.count+1,
                                                  face=unit(ref.face * 4 + self.stable[0]))
                    self._save()
        else:
            self.face_run = 0

    def snapshot(self, stamp):
        if self.stable and 0 <= stamp - self.stable[1] <= 1.8:
            return self.stable
        return None

    def _best(self, attr, v):
        ranked = sorted(((float(v @ ref), t.id) for t in self.tracks.values()
                         if (ref := getattr(t, attr)) is not None), reverse=True)
        if not ranked:
            return None, 0., False
        score, key = ranked[0]
        return self.tracks[key], score, len(ranked) > 1 and score - ranked[1][0] < .13

    def encounter(self, voice=None, sight=None, text="", candidate_id=None):
        """Pure preview. No enrollment, adaptation or naming until the turn commits."""
        face = sight[0] if sight else None
        v, vs, vt = self._best("voice", voice) if voice is not None else (None, 0., False)
        f, fs, ft = self._best("face", face) if face is not None else (None, 0., False)
        now = int(time.time())
        fresh = Track(candidate_id or secrets.token_hex(16), now)
        unsure = Encounter(fresh, "uncertain", False, 0., conflict=True)
        if voice is None:
            return self._result(f, "face", fs) if f and fs >= .60 and not ft else None
        if (vt and vs >= .45) or (ft and fs >= .40):
            return unsure
        paired = f is not None and f.voice is not None and fs >= .55
        unlinked = f is not None and f.voice is None and fs >= .60
        # Corroboration must be a previously bound face, never just a
        # visible participant in the room.
        if paired and (f is not v or vs < .48):
            return unsure
        if v and v.face is not None and face is not None and vs >= .48 and not paired:
            return unsure
        name = introduction(text)
        # Only previously bound faces may corroborate a weaker voice.
        repeat = vs >= .55 or (paired and vs >= .48)
        if not repeat and vs >= .45:
            if face is not None or v.face is not None or name or v.count >= 3 or "forget" in text.casefold():
                return unsure
            prior = self.provisional.get(v.id)
            if prior and time.monotonic() - prior[0] < 60 and .50 <= float(prior[1] @ voice) < .999:
                # Update only after two independent committed turns agree
                # with each other and the seed. Withhold the name throughout.
                corroborated = unit(prior[1] + voice)
                return replace(unsure, provisional=(v, corroborated, True))
            return replace(unsure, provisional=(v, voice, False))
        t = v if repeat else fresh
        if (name and t.name and name.casefold() != t.name.casefold()) or (
                repeat and re.fullmatch(r"(?:please )?forget my (?:face and voice|voice and face)[.!]?",
                                        text.strip(), flags=re.I)):
            # A contradictory introduction can revoke a label. Never transfer
            # an existing person's history to the newly supplied name.
            return replace(unsure, track=replace(t, name=""))
        adapted = t.voice if repeat else voice
        if repeat and vs >= .55:
            adapted = unit(voice + min(5, t.count) * t.voice)
        update = replace(t, seen=now, count=t.count + 1, name=t.name or name, voice=adapted)
        if face is not None and (fs < .37 or paired or unlinked):
            if paired:
                update = replace(update, face=unit(4 * t.face + face))
            elif not any(other.id != t.id and other.pending is not None and
                         float(face @ other.pending) >= .55 for other in self.tracks.values()):
                if repeat and t.pending is not None and float(face @ t.pending) >= .62:
                    update = replace(update, face=unit(t.pending + face), pending=None)
                else:
                    update = replace(update, pending=face)
        return self._result(update, "both" if paired else "voice", max(vs, 0.) if repeat else 0.)

    def _result(self, track, via, score):
        unique = not any(t.id != track.id and t.name.casefold() == track.name.casefold()
                         for t in self.tracks.values())
        return Encounter(track, via, track.count >= 2, score,
                         track.name if unique and track.count >= 2 else "")

    def commit(self, event):
        if event is None or event.via == "face":
            return
        t = event.track
        if event.conflict:
            if event.provisional:
                ref, obs, confirmed = event.provisional
                if self.tracks.get(ref.id) is not ref:
                    return
                if confirmed:
                    self.provisional.pop(ref.id, None)
                    self.tracks[ref.id] = replace(ref, voice=unit(ref.voice + 2 * obs),
                                                  count=ref.count+2, seen=int(time.time()))
                    self._save()
                else:
                    self.provisional[ref.id] = time.monotonic(), obs
                return
            if t.id not in self.tracks:
                return
            # A self-correction withdraws the disputed link, including the
            # old track identifier. Notes in the runtime remain untouched.
            self.forget(t.id)
            return
        else:
            if t.face is not None:
                # Remove only the unlabelled sighting now accounted for by
                # two voice encounters. Never combine two named records.
                other, score, tie = self._best("face", t.face)
                if other and other.voice is None and score >= .60 and not tie:
                    del self.tracks[other.id]
            if len(self.tracks) >= LIMIT and t.id not in self.tracks:
                victim = min(self.tracks.values(), key=lambda p: (p.count > 1, p.seen))
                self.provisional.pop(victim.id, None)
                del self.tracks[victim.id]
            self.provisional.pop(t.id, None)
            self.tracks[t.id] = t
        self._save()
