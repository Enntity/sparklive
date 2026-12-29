# SPDX-License-Identifier: Apache-2.0
"""Private provisioning and ACP admission. No keys are part of an editable mind."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import aiohttp

CONTRACT = json.loads(Path(__file__).with_name("call-contract.json").read_text())
HELLO = CONTRACT["hello"]
PRIVATE_CALL = "sparklive_private_call"  # on a request that came in by the private door: whether it may go on


def _check(value):
    if not value:
        raise ValueError("Runtime binding mismatch or unavailable")


def _bytes(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def _write_once(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(_bytes(value))
        out.flush()
        os.fsync(out.fileno())


def _read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd) as src:
        s = os.fstat(fd)
        _check(stat.S_ISREG(s.st_mode) and not s.st_mode & 0o077 and s.st_size < 8192)
        return json.load(src)


@dataclass(frozen=True)
class Binding:
    kind: str
    subject: str
    pack: str
    path: Path
    key: bytes = field(repr=False)
    route: str = ""
    digest: str = ""
    kept: bool = True  # in the ledger, and its avatar pinned with it

    def route_check(self, mode, url, command):
        _check(mode == "runtime" and (not url or url.startswith("wss://")))
        _check(bool(url or command))
        _check(hmac.compare_digest(self.route, route_digest(url, command)))

    def proof(self, role, nonce, issued):
        msg = [CONTRACT["version"], role, self.kind, self.subject, self.pack, nonce, issued]
        return hmac.digest(self.key, _bytes(msg), "sha256").hex()

    def offer(self):
        nonce, issued = secrets.token_hex(32), int(time.time() * 1000)
        return dict(version=CONTRACT["version"], kind=self.kind, subject=self.subject, pack=self.pack,
                    nonce=nonce, issued=issued, proof=self.proof("bridge", nonce, issued))

    def verify(self, offer, meta):
        hello = meta.get(HELLO)
        _check(isinstance(hello, dict) and meta.get("enntity/entityId") == self.subject)
        for k in ("version", "kind", "subject", "pack", "nonce"):
            _check(hello.get(k) == offer[k])
        _check(hmac.compare_digest(self.proof("runtime", offer["nonce"], offer["issued"]),
                                   str(hello.get("proof", ""))))
        _keeps(hello, CONTRACT["policy"]["session" if self.kind == "lite" else "persistent"])


def _keeps(hello, policy):
    _check(hello.get("preview") in (policy["preview"], "none"))
    for k in ("exclusive", "callerNotes", "sessionTools", "disconnect", "retainTranscript"):
        _check(hello.get(k) == policy[k])


class Caller:
    """The avatar's own Runtime, reached through the app of whoever is calling it: the app is signed in
    there, and the avatar answered its call. The door they came in by knows the app and the avatar, so this
    stands in for a Binding with no key, and for the socket to the Runtime as well."""

    kind, kept = "full", True

    def __init__(self, pack, tell):
        self.pack, self._tell, self.closed = pack, tell, True

    def route_check(self, *_):
        pass

    def offer(self):
        return {"version": CONTRACT["version"]}

    def verify(self, offer, meta):
        hello = meta.get(HELLO)
        _check(isinstance(hello, dict) and hello.get("version") == offer["version"])
        _keeps(hello, CONTRACT["policy"]["persistent"])

    def join(self):
        self._frames, self.closed = asyncio.Queue(), False
        return self

    def heard(self, frame):
        if not self.closed and isinstance(frame, dict):
            self._frames.put_nowait(json.dumps(frame))

    async def send_str(self, line):
        await self._tell(line)

    async def close(self):
        self.closed = True
        self._frames.put_nowait(None)

    async def __aiter__(self):
        while (line := await self._frames.get()) is not None:
            yield SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=line)


def route_digest(url, command):
    return hashlib.sha256(_bytes(["url", url] if url else ["stdio", list(command)])).hexdigest()


class Registry:
    """An independent, write-once installation ledger. Keep it across pack removal and restore."""
    def __init__(self, state):
        self.root = Path(os.environ.get("SPARKLIVE_RUNTIME_BINDINGS") or Path(state) / "runtime-identities")
        self.bound = {}
        self._passing = {}
        if os.environ.get("SPARKLIVE_RUNTIME_BINDINGS"):
            _check(self.root.is_dir())
        for pin in self.root.glob("*.pin"):
            self._load(pin.stem)
        for credential in self.root.glob("*.json"):
            _check(credential.stem in self.bound)

    def _load(self, pack):
        _check(re.fullmatch(r"[a-z0-9_-]{1,40}", pack))
        path = self.root / (pack + ".json")
        value = _read(path)
        pin = _read(path.with_suffix(".pin"))
        _check(hashlib.sha256(_bytes(value)).hexdigest() == pin["digest"])
        _check(value["version"] == CONTRACT["version"] and value["pack"] == pack)
        _check(value["kind"] in ("full", "lite") and re.fullmatch(r"[A-Za-z0-9_.@-]{1,128}", value["subject"]))
        _check(not any(b.subject == value["subject"] and b.pack != pack for b in self.bound.values()))
        _check(re.fullmatch("[a-f0-9]{64}", value["key"]))
        self.bound[pack] = Binding(value["kind"], value["subject"], pack, path.resolve(),
                                   bytes.fromhex(value["key"]), pin["route"], pin.get("packSha256", ""))

    def check_packs(self, root):
        from gateway.pack_sync import compute_pack_digest
        for slug, binding in self.bound.items():
            candidates = [root / slug, root / (slug + "-avatar")]
            found = [folder for folder in candidates if folder.exists() or folder.is_symlink()]
            if binding.digest or found:
                _check(len(found) == 1)
                folder = found[0]
                _check(folder.is_dir() and not folder.is_symlink())
                _check(not any(p.is_symlink() for p in folder.rglob("*")))
                if self._mark(slug).exists():  # stopped while a gesture was joining or leaving
                    self._repin(slug, folder)
                else:
                    self.approved(slug, folder)

    def _mark(self, pack):
        return self.root / f"{pack}.changing"

    def approved(self, pack, folder):
        from gateway.pack_sync import compute_pack_digest
        _check(self.bound[pack].digest and compute_pack_digest(folder)[0] == self.bound[pack].digest)

    def _repin(self, pack, folder):
        from gateway.pack_sync import compute_pack_digest
        path = self.root / f"{pack}.pin"
        tmp = path.with_name(f".{pack}.{secrets.token_hex(4)}")
        _write_once(tmp, {**_read(path), "packSha256": compute_pack_digest(folder)[0]})
        os.replace(tmp, path)
        self._load(pack)
        self._mark(pack).unlink(missing_ok=True)

    @contextlib.contextmanager
    def changing(self, pack, folder):
        """Around a gesture joining or leaving an avatar's pack: the pack must be the approved one
        before it, and what is left is the approved one after it."""
        binding = self.bound.get(pack)
        if binding is None or not binding.digest:
            yield
            return
        self.approved(pack, folder)
        self._mark(pack).touch(mode=0o600)
        try:
            yield
        finally:
            self._repin(pack, folder)

    def enroll(self, pack, kind, subject, command=(), url="", digest=""):
        _check(not digest or re.fullmatch(r"[0-9a-f]{64}", digest))
        _check(kind in ("full", "lite") and re.fullmatch(r"[a-z0-9_-]{1,40}", pack))
        _check(re.fullmatch(r"[A-Za-z0-9_.@-]{1,128}", subject))
        _check(bool(url) != bool(command) and (not url or (kind == "full" and url.startswith("wss://"))))
        _check(pack not in self.bound and not any(b.subject == subject for b in self.bound.values()))
        value = dict(version=1, kind=kind, subject=subject, pack=pack, key=secrets.token_hex(32))
        path = self.root / (pack + ".json")
        _write_once(path.with_suffix(".pin"), dict(digest=hashlib.sha256(_bytes(value)).hexdigest(),
                                                   route=route_digest(url, command), packSha256=digest))
        _write_once(path, value)
        self._load(pack)


    def passing(self, pack, command):
        """A credential for an avatar nobody registered, good until this gateway stops. A runtime that lives
        for one call has no identity to keep, so the avatar stays free to be changed and deleted."""
        _check(pack not in self.bound and re.fullmatch(r"[a-z0-9_-]{1,40}", pack))
        route = route_digest("", command)
        found = self._passing.get(pack)
        if found is None or found.route != route:
            if not self._passing:
                self._folder = tempfile.TemporaryDirectory(prefix="sparklive-calls-")
            subject = "session-" + secrets.token_hex(12)
            value = dict(version=1, kind="lite", subject=subject, pack=pack, key=secrets.token_hex(32))
            path = Path(self._folder.name) / (subject + ".json")
            _write_once(path, value)
            found = self._passing[pack] = Binding("lite", subject, pack, path, bytes.fromhex(value["key"]), route, kept=False)
        return found


def policy(adapter):
    """Normalize legacy adapters here, outside media scheduling."""
    value = getattr(adapter, "policy", None)
    if isinstance(value, dict):
        return value
    if getattr(adapter, "is_lite", False) is True:
        return CONTRACT["policy"]["session"]
    if getattr(adapter, "name", "") == "enntity-runtime":
        return CONTRACT["policy"]["persistent"]
    return {}


def wire_event(ws, payload):
    if getattr(ws, "call_protocol", False):
        return payload
    event = payload.get("type", "")
    if event in ("call.job", "call.tool", "call.receipt"):
        return {**payload, "type": event.replace("call.", "lite.")}
    if event == "bridge.hello":
        return {**payload, "lite": payload["callerNotes"], "lite_tools": payload["sessionTools"]}
    return payload


def incoming_event(event):
    if event in ("lite.profile", "lite.upload", "lite.displayed", "lite.cancel"):
        return event.replace("lite.", "call.")
    return event


def delivery_override():
    return "SPARKLIVE_LITE_DELIVERY" in os.environ


def register_override():
    return "SPARKLIVE_LITE_REGISTERS" in os.environ


if __name__ == "__main__":
    import shlex
    parser = argparse.ArgumentParser(description="Provision a new runtime identity on a trusted host")
    for key in ("state", "pack", "kind", "subject"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--url", default="")
    parser.add_argument("--command", default="")
    parser.add_argument("--pack-sha256", default="")
    args = parser.parse_args()
    Registry(args.state).enroll(args.pack, args.kind, args.subject, shlex.split(args.command), args.url, args.pack_sha256)
