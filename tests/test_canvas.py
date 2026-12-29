# SPDX-License-Identifier: Apache-2.0
"""What an entity can put on its canvas, and what comes of it. docs/CANVAS.md is the standard."""
import asyncio
import base64
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image

from bridge.adapters import BotAdapter
from bridge.call_session import mount_bridge_routes
from bridge.canvas import CONTRACT, Canvas, result_of

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests" / "canvas-cases.json").read_text())


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda case: case["name"])
def test_every_case_of_the_standard(case):
    canvas = Canvas(CASES["hosts"])
    for before in case.get("up", []):
        canvas.take(before)
    if not case["ok"]:
        was = canvas.state()
        with pytest.raises(ValueError):
            canvas.take(case["command"])
        assert canvas.state() == was  # refused as a whole
        return
    canvas.take(case["command"])
    assert list(canvas.items.values()) == case["items"]
    assert canvas.place == case["place"]
    assert (canvas.picture or {}).get("id") == case["picture"]


def test_what_does_not_fit_is_refused():
    canvas, limits = Canvas(), CONTRACT["limits"]
    show = {"op": "show", "id": "a", "kind": "text", "text": "x" * limits["text"]}
    canvas.take(show)
    with pytest.raises(ValueError, match="too long"):
        canvas.take({"op": "show", "id": "a", "append": True, "text": "y"})
    assert len(canvas.items["a"]["text"]) == limits["text"]
    with pytest.raises(ValueError, match="too large"):
        canvas.take({"op": "show", "id": "b", "kind": "image", "mime": "image/png", "data": "AAAA" * (limits["bytes"] // 3 + 1)})
    for command in ("show", None, [], {"op": "show", "id": True}):
        with pytest.raises(ValueError):
            canvas.take(command)


def test_a_page_that_comes_later_gets_what_is_up():
    canvas = Canvas()
    canvas.take({"op": "show", "id": "a", "kind": "text", "text": "one", "seconds": 20})
    canvas.take({"op": "show", "id": "b", "kind": "text", "text": "two", "place": "full"})
    canvas.take({"op": "show", "id": "map", "kind": "image", "data": "aGk=", "mime": "image/png", "place": "video"})
    later = Canvas()
    for command in canvas.again():
        later.take(command)
    assert (list(later.items), later.place) == (["a", "b"], "full")
    assert later.picture is None  # it is in the video that page sees


def test_what_the_caller_closed_is_gone_and_she_can_tell_what_they_see():
    canvas = Canvas()
    canvas.take({"op": "show", "id": "a", "kind": "text", "text": "one", "title": "First"})
    canvas.take({"op": "show", "id": "b", "kind": "text", "text": "two"})
    assert canvas.heard({"id": "a", "state": "shown"}) == {"id": "a", "state": "shown"}
    assert canvas.state() == {"place": "beside", "items": [
        {"id": "a", "kind": "text", "title": "First", "state": "shown"}, {"id": "b", "kind": "text", "state": "sent"}]}
    assert canvas.heard({"id": "b", "state": "failed", "reason": "r" * 999})["reason"] == "r" * CONTRACT["limits"]["reason"]
    assert list(canvas.items) == ["a"]
    canvas.heard({"id": "a", "state": "closed"})
    assert not canvas.items
    # A page can be late, or not be ours.
    for state in ({"id": "a", "state": "closed"}, {"id": "a", "state": "gone"}, {"id": 5, "state": "shown"}, None, "x"):
        assert canvas.heard(state) is None


def test_what_is_up_for_a_while_ends_by_itself():
    now = [100.0]
    canvas = Canvas(clock=lambda: now[0])
    canvas.take({"op": "show", "id": "a", "kind": "text", "text": "one", "seconds": 20, "place": "full"})
    now[0] += 15
    canvas.take({"op": "show", "id": "a", "title": "still the same 20 seconds"})
    assert canvas.again()[0]["seconds"] == 5
    now[0] += 5
    assert canvas.state() == {"place": "beside", "items": []}
    canvas.take({"op": "show", "id": "a", "kind": "text", "text": "two"})
    now[0] += 999
    assert canvas.items


def test_another_page_is_not_shown_with_the_old_ones_picture():
    canvas, card = Canvas(), {"op": "show", "id": "p", "kind": "link", "url": "https://a.example.org/"}
    canvas.take({**card, "data": "aGk=", "mime": "image/png", "text": "about it"})
    canvas.take({"op": "show", "id": "p", "url": "https://b.example.org/"})
    assert canvas.items["p"] == {"id": "p", "kind": "link", "text": "about it", "url": "https://b.example.org/"}


def test_what_a_job_made_becomes_something_to_show():
    page = {"url": "https://a.example.org/x", "title": "A page"}
    png, csv = {"name": "chart.png", "mime": "image/png", "b64": "aGk="}, {"name": "data.csv", "mime": "text/csv", "b64": "YSxi"}
    for job, kind, has in (
        ({"artifacts": [png, csv], "sources": [page]}, "image", {"data": "aGk=", "links": [page]}),
        ({"artifacts": [csv]}, "text", {"title": "data.csv", "text": "a,b"}),
        ({"artifacts": [png], "sources": [{**page, "about": "All about it"}]}, "link",
         {"title": "A page", "text": "All about it", "data": "aGk=", "url": page["url"], "links": []}),
        ({"sources": [page, {"url": "https://b.example.org/"}]}, "link",
         {"url": page["url"], "links": [{"title": "b.example.org", "url": "https://b.example.org/"}]}),
        ({"artifacts": [{"name": "empty.txt", "mime": "text/plain", "b64": ""}]}, "text", {"title": "empty.txt"}),
    ):
        canvas = Canvas()
        item = canvas.take(result_of(job))
        assert (item["id"], item["kind"]) == ("result", kind)
        assert {k: item[k] for k in has} == has
    for job in ({}, {"artifacts": []}, {"sources": [{"url": "javascript:alert(1)", "title": "x"}]}):
        assert result_of(job) is None


# ---- on a call ------------------------------------------------------------------------------------


class Hub:
    """Stands in for the gateway's: what is in the avatar's picture."""
    output_side, speaking_hint, telemetry = 64, False, {}

    def __init__(self):
        self.film = None

    def set_overlay(self, rgb, jpeg, **about):
        self.film = (rgb.shape, about)

    def set_video_overlay(self, frames, **about):
        self.film = (len(frames), about)

    def clear_overlay(self):
        self.film = None

    def overlay_status(self):
        return {"active": self.film is not None}


class Mind(BotAdapter):
    name = "mind"

    def __init__(self):
        self.told = []

    async def canvas_state(self, state):
        self.told.append(state)


def png():
    out = io.BytesIO()
    Image.new("RGB", (40, 20), "red").save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


class OnACall(AioHTTPTestCase):
    async def get_application(self):
        app = web.Application()
        self.bridge = mount_bridge_routes(app, engine_url="http://127.0.0.1:1", initial_config={"entity": "nova"}, hub=Hub())
        self.mind = self.bridge.adapter = Mind()
        self.bridge._listen_to_mind()
        return app

    async def page(self, query="?call_protocol=1&canvas=1"):
        ws = await self.client.ws_connect("/ws/call" + query)
        assert (await ws.receive_json())["type"] == "bridge.hello"
        return ws

    async def seen(self, ws):
        while (event := await asyncio.wait_for(ws.receive_json(), 2))["type"] != "call.canvas":
            pass
        return event["canvas"]

    async def until(self, true):
        for _ in range(100):
            if true():
                return
            await asyncio.sleep(.01)
        raise AssertionError("it never came to that")

    async def post(self, command):
        async with self.client.post("/v1/live/canvas", json=command) as r:
            return r.status, await r.json()

    async def test_what_she_shows_reaches_the_page_and_what_becomes_of_it_reaches_her(self):
        ws = await self.page()
        plan = {"op": "show", "id": "plan", "kind": "markdown", "text": "# Saturday"}
        self.mind.on_canvas(plan)
        self.assertEqual(await self.seen(ws), {**plan, "place": "beside"})
        self.mind.on_canvas({"op": "show", "id": "plan", "append": True, "text": "\n- Tea"})
        self.assertEqual(await self.seen(ws), {"op": "show", "id": "plan", "append": True, "text": "\n- Tea"})
        await ws.send_json({"type": "call.canvas", "canvas": {"id": "plan", "state": "shown"}})
        await self.until(lambda: self.mind.told)
        self.assertEqual(self.bridge._canvas_up()["items"], [{"id": "plan", "kind": "markdown", "state": "shown"}])
        late = await self.page()
        self.assertEqual((await self.seen(late))["text"], "# Saturday\n- Tea")
        await ws.send_json({"type": "call.canvas", "canvas": {"id": "plan", "state": "closed"}})
        self.assertEqual(await self.seen(late), {"op": "hide", "id": "plan"})
        await self.until(lambda: len(self.mind.told) == 2)
        self.assertEqual([t["state"] for t in self.mind.told], ["shown", "closed"])
        self.assertEqual(self.bridge._canvas_up(), {})

    async def test_she_hears_why_something_did_not_go_up(self):
        old = await self.page("?call_protocol=1")
        self.assertNotIn("canvas", [t["function"]["name"] for t in self.bridge._tools()])
        self.mind.on_canvas({"op": "show", "id": "plan", "kind": "text", "text": "x"})
        await self.until(lambda: self.mind.told)
        self.assertIn("no canvas", self.mind.told[0]["reason"])
        ws = await self.page()
        self.assertIn("canvas", [t["function"]["name"] for t in self.bridge._tools()])
        for command, why in (({"op": "show", "id": "plan"}, "kind"), ("what", "op"), ({"op": "show", "id": ["x"]}, "id"),
                             ({"op": "show", "id": "p", "kind": "image", "mime": "image/png", "data": "aGk=", "place": "video"}, "read")):
            self.mind.told.clear()
            self.mind.on_canvas(command)
            await self.until(lambda: self.mind.told)
            self.assertIn(why, self.mind.told[0]["reason"])
            self.assertIn(why, self.bridge._canvas_up()["failed"]["reason"])
        self.assertIsNone(self.bridge.hub.film)
        self.mind.on_canvas({"op": "show", "id": "plan", "kind": "text", "text": "x"})
        await self.until(lambda: self.bridge._canvas.items)
        self.assertNotIn("failed", self.bridge._canvas_up())
        await ws.close()
        await old.close()
        await self.until(lambda: not self.bridge._canvas.items)  # they hung up

    async def test_what_comes_after_they_hung_up_is_not_there_for_the_next_caller(self):
        late = {"op": "show", "id": "cat", "kind": "text", "text": "x"}
        done = asyncio.Event()

        async def still_drawing(**_):
            await asyncio.sleep(.05)
            await self.bridge.canvas(late)
            done.set()
        self.server.runner.server.handler_cancellation = False  # as in the gateway: a call that ends is put away in full
        with patch("bridge.call_session.policy", return_value={"exclusive": True}), patch.object(self.bridge, "barge_in", still_drawing):
            ws = await self.page()
            await ws.close()
            await asyncio.wait_for(done.wait(), 2)
            await self.until(lambda: self.bridge._call_owner is None)
        self.assertFalse(self.bridge._canvas.items)

    async def test_her_own_picture_is_another_place_for_it(self):
        ws, hub = await self.page(), self.bridge.hub
        picture = {"op": "show", "id": "lake", "kind": "image", "mime": "image/png", "data": png(), "title": "A lake"}
        self.assertEqual((await self.post(picture))[0], 200)
        self.assertEqual((await self.seen(ws))["data"], picture["data"])
        await self.post({"op": "show", "id": "lake", "place": "video"})
        self.assertEqual(await self.seen(ws), {"op": "hide", "id": "lake"})
        self.assertEqual((hub.film[0], hub.film[1]["caption"]), ((64, 64, 3), "A lake"))
        status, up = await self.post({"op": "show", "id": "lake", "place": "full"})
        self.assertEqual((status, up["place"], up["items"][0]["state"]), (200, "full", "sent"))
        self.assertEqual((await self.seen(ws))["data"], picture["data"])  # it is new to the page again
        self.assertIsNone(hub.film)
        await self.post({"op": "show", "id": "lake", "place": "video"})
        hub.film = "a dream"
        hub.overlay_status = lambda: {"active": False}
        await self.post({"op": "hide"})
        self.assertEqual(hub.film, "a dream")  # what came in its place is not hers to clear
        self.assertEqual((await self.post({"op": "show"}))[0], 400)
        async with self.client.post("/v1/live/canvas", data="{") as r:
            self.assertEqual(r.status, 400)

    async def test_what_a_job_made_is_on_the_canvas_of_a_page_that_has_one(self):
        ws, old = await self.page(), await self.page("?call_protocol=1")
        new, before = [next(c for c in self.bridge.call_clients if c.canvas is has) for has in (True, False)]
        job = {"id": "a", "stage": "display", "name": "generate_image", "artifacts": [{"name": "image.png", "mime": "image/png", "b64": png()}]}
        receipts = []
        async def control(op, data):
            receipts.append((op, data))
            return {"ok": True}
        self.mind.control_job = control
        await self.bridge._tell_job(new, job)
        await self.bridge._tell_job(before, job)
        self.assertEqual((await self.seen(ws))["id"], "result")
        event = await ws.receive_json()
        self.assertEqual((event["type"], "artifacts" in event["job"]), ("call.job", False))
        event = await old.receive_json()
        while event["type"] != "call.job":
            event = await old.receive_json()
        self.assertEqual(event["job"], job)
        await ws.send_json({"type": "call.canvas", "canvas": {"id": "result", "state": "shown"}})
        await self.until(lambda: receipts)
        self.assertEqual(receipts, [("displayed", {"id": "a"})])
        # What it read stays up when its answer comes, and the next job takes its place.
        page = {"url": "https://a.example.org/x", "title": "A page"}
        await self.bridge._tell_job(new, {"id": "b", "stage": "display", "sources": [page], "artifacts": []})
        self.assertEqual((await self.seen(ws))["url"], page["url"])
        await self.bridge._tell_job(new, {"id": "b", "stage": "done", "sources": [page, page]})
        self.assertEqual(self.bridge._canvas.items["result"].get("links"), [])
        await self.bridge._tell_job(new, {"id": "c", "stage": "display", "artifacts": []})
        self.assertFalse(self.bridge._canvas.items)
