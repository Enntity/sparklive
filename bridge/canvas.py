# SPDX-License-Identifier: Apache-2.0
"""The surface beside an entity's picture, which the entity controls. docs/CANVAS.md is the standard."""
from __future__ import annotations

import binascii
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

CONTRACT = json.loads(Path(__file__).with_name("canvas-contract.json").read_text())
KINDS, LIMITS = CONTRACT["kinds"], CONTRACT["limits"]
CONTENT = ("text", "url", "data", "mime")
FIELDS = {"op", "id", "kind", "title", "links", "place", "seconds", "append", *CONTENT}


def _need(ok: Any, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _address(url: str) -> str:
    """The host of an address that is safe to open, or nothing."""
    try:
        parts = urlsplit(url if len(url) <= 2000 else "")
        return parts.hostname or "" if parts.scheme == "https" and parts.username is None and parts.port is None else ""
    except ValueError:
        return ""


class Canvas:
    """What is up. `take` is a command from the entity, `heard` what the caller's page says about it."""

    def __init__(self, hosts=(), clock=time.monotonic):
        self.hosts, self._clock = set(hosts), clock  # `hosts`: where files may be loaded from
        self.clear()

    def clear(self) -> None:
        self.items: dict[str, dict[str, Any]] = {}
        self.picture: dict[str, Any] | None = None  # what is in the entity's own video
        self.place = CONTRACT["places"][0]
        self.failed: dict[str, Any] = {}  # the last thing that did not go up, and why
        self._states: dict[str, str] = {}
        self._ends: dict[str, float] = {}  # when an item goes by itself

    def _sweep(self) -> None:
        for name in [name for name, at in self._ends.items() if at <= self._clock()]:
            self._drop(name)

    def take(self, command: Any) -> dict[str, Any] | None:
        """Do what a command says, or refuse all of it. Returns the whole item that is up now, if one is."""
        self._sweep()
        _need(isinstance(command, dict) and command.get("op") in CONTRACT["ops"], "op has to be show or hide")
        name = command.get("id")
        _need(name is None or isinstance(name, str) and re.fullmatch(r"[a-z0-9-]{1,40}", name), "id: a-z, 0-9 and -, up to 40")
        if command["op"] == "hide":
            _need(set(command) <= {"op", "id"}, "hide takes only an id")
            return self.clear() if name is None else self._drop(name)
        _need(name, "it needs an id")
        _need(set(command) <= FIELDS, "unknown: " + ", ".join(sorted(map(str, set(command) - FIELDS))))
        was = self.items.get(name) or (self.picture if self.picture and self.picture["id"] == name else {})
        item = self._item({**was, "id": name}, command)
        place = command.get("place")
        _need(place is None or place in CONTRACT["places"], "place: " + ", ".join(CONTRACT["places"]))
        filmed = place == "video" or place is None and self.picture is was
        _need(not filmed or item["kind"] in ("image", "video"), "only an image or a video goes into the video")
        if filmed:
            self._drop(name)
            self.picture = item
        else:
            if self.picture is was:
                self.picture = None
            self.items.pop(name, None)
            self.items[name] = item  # the last one is in front
            if len(self.items) > LIMITS["items"]:
                self._drop(next(iter(self.items)))
            self.place = place or self.place
        self._states[name] = "video" if filmed else "sent"
        self.failed = {}
        if "seconds" in command:
            self._ends[name] = self._clock() + command["seconds"]
        return item

    def _item(self, item: dict[str, Any], command: dict[str, Any]) -> dict[str, Any]:
        kind = command.get("kind", item.get("kind"))
        _need(isinstance(kind, str) and kind in KINDS, "kind: " + ", ".join(KINDS))
        if kind != item.get("kind"):
            item = {k: v for k, v in item.items() if k not in CONTENT}
        given = {k: command[k] for k in ("title", "links", "seconds", *CONTENT) if k in command}
        takes, may = KINDS[kind]["takes"], KINDS[kind].get("may", [])
        _need(sum(k in given for k in takes) <= 1, "one content at a time")
        _need(all(k in takes or k in may or k == "mime" and "data" in given for k in CONTENT if k in given),
              f"{kind} takes " + " or ".join([*takes, *may]))
        for key in ("title", "text", "url", "data"):
            _need(isinstance(given.get(key, ""), str), f"{key} has to be text")
        if (more := command.get("append")) is not None:
            _need(more in (True, False) and isinstance(more, bool), "append is true or false")
            if more:
                _need("text" in given and "text" in item, "there is no text to add to")
                given["text"] = item["text"] + given["text"]
        if any(k in given for k in takes):
            item = {k: v for k, v in item.items() if k not in (*takes, "data", "mime")}
        if not more and any(k in given for k in CONTENT):  # what is new does not come from where the old did
            item = {k: v for k, v in item.items() if k != "links"}
        item = {"id": item["id"], "kind": kind, **{k: v for k, v in item.items() if k not in ("id", "kind")}, **given}
        _need(any(item.get(k) for k in takes), f"{kind} needs " + " or ".join(takes))
        _need(len(item.get("title", "")) <= LIMITS["title"] and len(item.get("text", "")) <= LIMITS["text"], "too long")
        links = item.get("links", [])
        _need(isinstance(links, list) and len(links) <= LIMITS["links"] and all(
            isinstance(x, dict) and set(x) == {"title", "url"} and isinstance(x["title"], str) and isinstance(x["url"], str)
            and len(x["title"]) <= LIMITS["title"] and _address(x["url"]) for x in links),
            f"links: up to {LIMITS['links']} of a title and an https url")
        seconds = item.get("seconds")
        _need(seconds is None or isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
              and 1 <= seconds <= LIMITS["seconds"], f"seconds: 1 to {LIMITS['seconds']}")
        if "url" in given:
            host = _address(given["url"])
            _need(host, "url has to be an https address")
            _need(kind == "link" or host in self.hosts, "files are not loaded from there: send data")
        if "data" in given:
            _need(given.get("mime") in KINDS[kind]["mimes"], "mime: " + ", ".join(KINDS[kind]["mimes"]))
            try:
                size = len(binascii.a2b_base64(given["data"], strict_mode=True))
            except ValueError:
                raise ValueError("data has to be base64") from None
            _need(size <= LIMITS["bytes"], "too large")
        return item

    def _drop(self, name: str) -> None:
        self._states.pop(name, None)
        self._ends.pop(name, None)
        if self.picture and self.picture["id"] == name:
            self.picture = None
        if self.items.pop(name, None) and not self.items:
            self.place = CONTRACT["places"][0]

    def heard(self, event: Any) -> dict[str, Any] | None:
        """What a page says became of an item, in a form the entity can be told, or nothing if it is not about one."""
        self._sweep()
        if not isinstance(event, dict) or event.get("state") not in CONTRACT["states"]:
            return None
        name, state = event.get("id"), event["state"]
        if not isinstance(name, str) or name not in self.items:
            return None
        if state == "shown":
            self._states[name] = state
        else:
            self._drop(name)
        reason = event.get("reason")
        told = {"id": name, "state": state, **({"reason": reason[:LIMITS["reason"]]} if isinstance(reason, str) and reason else {})}
        if state == "failed":
            self.failed = told
        return told

    def again(self) -> list[dict[str, Any]]:
        """The commands that bring a page up to date that has just come."""
        self._sweep()
        left = {name: {"seconds": max(1, round(at - self._clock()))} for name, at in self._ends.items()}
        return [{"op": "show", **item, "place": self.place, **left.get(item["id"], {})} for item in self.items.values()]

    def state(self) -> dict[str, Any]:
        self._sweep()
        up = [*self.items.values(), *([self.picture] if self.picture else [])]
        return {"place": self.place, **({"failed": self.failed} if self.failed else {}), "items": [
            {**{k: item[k] for k in ("id", "kind", "title") if k in item}, "state": self._states[item["id"]]} for item in up]}


def offer() -> dict[str, Any]:
    """What a client that draws the canvas tells a mind about it."""
    return {"version": CONTRACT["version"], "kinds": list(KINDS), "places": CONTRACT["places"]}


def result_of(job: dict[str, Any]) -> dict[str, Any] | None:
    """What a job of Runtime Lite made or read, as a command."""
    links = [{"title": (str(x.get("title") or "") or _address(x["url"]))[:LIMITS["title"]], "url": x["url"]}
             for x in job.get("sources") or () if _address(str(x.get("url") or ""))][:LIMITS["links"]]
    about = next((str(x["about"]) for x in job.get("sources") or () if x.get("about")), "")
    show = {"op": "show", "id": "result", "title": "", "links": links}
    for made in job.get("artifacts") or ():
        kind = next((k for k in ("image", "video", "pdf") if made["mime"] in KINDS[k]["mimes"]), "text")
        if kind == "text":
            show.update(title=made["name"][:LIMITS["title"]],
                        text=binascii.a2b_base64(made["b64"]).decode("utf-8", "replace")[:LIMITS["text"]] or " ")
        else:
            show.update(data=made["b64"], mime=made["mime"])
        show["kind"] = "link" if kind == "image" and about and links else kind
        break
    if "kind" not in show and not links:
        return None
    if show.setdefault("kind", "link") == "link":
        first, *more = links
        show.update(first, text=about[:LIMITS["text"]], links=more)
    return show
