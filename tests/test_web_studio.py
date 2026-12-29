# SPDX-License-Identifier: Apache-2.0
"""The web studio is one static page; this keeps it honest about the gateway it talks to."""

import asyncio
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
import unittest.mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from aiohttp import web  # noqa: E402
from aiohttp.test_utils import AioHTTPTestCase, TestServer  # noqa: E402

from gateway.webrtc_gateway import create_app  # noqa: E402
from bridge.call_session import VOICE_BRIDGE_KEY  # noqa: E402
from studio.api import AVATAR_RESTORE_KEY, AVATARS_GONE_KEY  # noqa: E402

PAGE = (REPO / "web" / "index.html").read_text(encoding="utf-8")
SDK = (REPO / "sdk" / "web" / "spark-live.js").read_text(encoding="utf-8")
_PATH = re.compile(r"""["'`](?:\$\{this\.url\})?(/(?:v1|ws|health|offer|sdk)[A-Za-z0-9_/.\-]*)""")


def _served(app, path: str) -> bool:
    for resource in app.router.resources():
        info = resource.get_info()
        if info.get("path") == path:
            return True
        if "pattern" in info and info["pattern"].fullmatch(path):
            return True
        if "prefix" in info and path.startswith(info["prefix"] + "/"):
            return (Path(info["directory"]) / path[len(info["prefix"]) + 1:]).is_file()
    return False


class WebStudioContract(unittest.TestCase):
    def test_every_endpoint_the_page_and_its_sdk_call_is_served_by_the_gateway(self):
        state = tempfile.TemporaryDirectory()  # the gateway makes its folders where it is told to keep state
        self.addCleanup(state.cleanup)
        here = {f"SPARKLIVE_{k}_DIR": f"{state.name}/{k.lower()}" for k in ("STATE", "PACKS", "BANKS")}
        with unittest.mock.patch.dict(os.environ, here):
            app = create_app("http://127.0.0.1:1", REPO / "web")
        named = set(_PATH.findall(PAGE)) | set(_PATH.findall(SDK))
        self.assertGreater(len(named), 15)
        # a path that ends in "/" is completed with an avatar slug at run time
        missing = sorted(p for p in named if not _served(app, p + "nova" if p.endswith("/") else p))
        self.assertEqual(missing, [])

    def test_page_loads_nothing_from_other_hosts(self):
        # One box, no internet needed: fonts, scripts and images all come from the gateway.
        self.assertEqual(re.findall(r"""(?:src|href)=["']https?://""", PAGE), [])
        self.assertNotIn("@import", PAGE)
        self.assertNotIn("url(http", PAGE)

    def test_page_never_keeps_a_key_in_the_browser(self):
        self.assertNotIn("localStorage", PAGE)
        self.assertNotIn("sessionStorage", PAGE)
        self.assertNotIn("document.cookie", PAGE)


class FirstRun(unittest.TestCase):
    """What a new install has to be told: an avatar needs a mind, and the microphone needs https."""

    def test_an_avatar_that_cannot_answer_opens_on_its_mind_not_on_a_call(self):
        self.assertIn("S.needs[b.dataset.call] ? openEdit(b.dataset.call) : startCall(b.dataset.call)", PAGE)
        self.assertIn("Needs a mind", PAGE)
        self.assertIn("nothing to think with yet", PAGE)
        self.assertIn("Paste your key: without one they cannot answer.", PAGE)

    def test_the_page_asks_who_is_here_before_it_asks_the_engine_who_it_knows(self):
        """Listing the avatars is what tells a newly started engine about them."""
        load = PAGE[PAGE.index("async function loadAll()"):PAGE.index("async function loadMinds()")]
        self.assertLess(load.index('j("/v1/studio/avatars")'), load.index("loadHealth()"))
        self.assertNotIn("Promise.all([loadHealth()", load)

    def test_a_mind_confirms_itself_with_no_button_to_press(self):
        form = PAGE[PAGE.index("function mindForm("):PAGE.index("async function saveMind(")]
        self.assertIn("if (direct) { loadModels(); check(); watchAgent(); }", form)  # asked for one word as soon as it can answer
        self.assertIn("Checking that it answers", form)
        self.assertIn('e.inputType === "insertFromPaste") keepKey()', form)  # a pasted key is kept: nothing to click
        self.assertNotIn("f-savekey", form)
        self.assertNotIn("Hear the first word", form)
        self.assertIn("This mind is not answering yet.", form)  # and a mind that failed its check is not called
        self.assertLess(form.index("await checking;"), form.index("This mind is not answering yet."))  # nor one still being checked
        self.assertIn('if (root.querySelector("button:active")) return void setTimeout(draw, 40);', form)  # a redraw never eats a click

    def test_an_agent_of_your_own_is_chosen_like_a_model_and_shows_when_it_attaches(self):
        form = PAGE[PAGE.index("function mindForm("):PAGE.index("async function saveMind(")]
        self.assertIn('["A model", false], ["An agent of your own", true]', form)  # one list, two kinds
        self.assertIn("./bin/sparklive attach --url ${ORIGIN}", form)  # the command to run, for this very box
        self.assertIn(" --no-auto-config ${p.attach}", form)  # which changes nothing for the other avatars
        self.assertIn('ORIGIN.startsWith("https:") ? " --insecure"', form)  # whose certificate is its own
        self.assertIn("This turns green by itself.", form)
        self.assertIn('S.agent = (await j("/v1/mind/providers").catch(() => ({}))).agent || S.agent;', form)  # watched, not asked for
        self.assertIn('if (p.attach) return attached(p) && S.scene !== "call";', form)  # asked one word once attached, never mid-call
        self.assertIn("is not attached yet. Run the command above", form)  # and not called before it is there
        self.assertIn("Agent not attached", PAGE)

    def test_captions_wait_for_the_voice_and_leave_the_mouth_free(self):
        self.assertIn('else if (ev.type === "assistant.saying") setCaption(spoken(ev.text), { fade: 7000 });', PAGE)
        for early in ("assistant.text_delta", "assistant.turn_end"):  # the words come seconds before the voice
            self.assertRegex(PAGE, rf'ev\.type === "{early}"[^)]*&& !inStep\)')
        self.assertIn("text.length > 110 ?", PAGE)
        self.assertIn('if (!speaking && document.body.classList.contains("speaking")) endCaption();', PAGE)  # and leave with it

    def test_nothing_covers_the_hands_while_the_caller_only_watches(self):
        stir = PAGE[PAGE.index("function stir() {"):PAGE.index("function drawDock() {")]
        for busy in ("!S.mic", '":is(.typing, .drawer)"', ":hover", ":focus-visible"):  # a muted caller always sees it
            self.assertIn(busy, stir)
        self.assertIn('body.replace("rest", "waking")', stir)  # the tap that brings the buttons back presses none
        self.assertIn("body:is(.rest, .waking) #dock { pointer-events: none; }", PAGE)
        self.assertIn("body.rest #dock { opacity: 0; }", PAGE)
        dock = PAGE[PAGE.index("function drawDock() {"):PAGE.index("function countFrames(")]
        self.assertIn("stir();", dock)
        self.assertNotIn("reach", PAGE[PAGE.index("#figure {"):PAGE.index("#figure img")])
        self.assertIn("radial-gradient(ellipse 50% 80% at 50% 62%, ", PAGE)  # one frame, wide enough for raised hands: one that opens for them is a spotlight

    def test_nothing_lies_over_a_call_that_does_not_have_to(self):
        header, call = PAGE.split("<header>", 1)[1].split("</header>", 1)[0], PAGE.split('id="call">', 1)[1].split("</section>", 1)[0]
        # How the call runs stands beside the name, plain, and leaves the corner to the canvas and what is being made.
        status = header.split('<div id="status"', 1)[1].split("</div>", 1)[0]
        for told in ("livePill", "dreaming", "job", "note"):  # one place for all of it, each beside the others
            self.assertIn(f'id="{told}"', status)
        self.assertNotRegex("".join(re.findall(r"#(?:status|livePill|dreaming|job|note)[^{]*\{[^}]*\}", PAGE)), "background|border|position")
        self.assertIn('S.scene === "call" ? "note" : "toast"', PAGE)
        self.assertIn("${S.fps} fps", PAGE)
        # That the words are kept is told, and can be refused, where the call's other facts are.
        self.assertNotIn("transcript", call.lower())
        engine = PAGE.split("function renderDrawer()", 1)[1].split("const motionShown", 1)[0]
        self.assertRegex(engine, r"reviews\.get\(S\.client\)[^`]*`[^`]*hang up[^`]*id=\"discardReview\"")

    def test_a_clip_played_or_made_by_hand_says_what_is_happening(self):
        motion = PAGE[PAGE.index("async function loadMotion("):PAGE.index("/* ---------- keys, boot ---------- */")]
        # play: by name, waiting for the engine to show it; the button pulses, then is lit while it plays
        self.assertIn('send("/v1/studio/motions/preview-live", { id, wait: true })', motion)
        self.assertIn('b.classList.toggle("busy", state === "asking"); b.classList.toggle("on", state === "playing");', motion)
        self.assertIn("plays when ${nameOf(S.slug)} stops speaking.", motion)
        # making: which clip, which take and why it is filmed again, and how long it has been
        self.assertIn('else if (ev.type === "clip_take") Object.assign(S.forge, { take: ev.take, of: ev.of, missed: ev.missed });', motion)
        self.assertIn("`take ${f.take} of up to ${f.of}`", motion)
        self.assertIn("`The last take never ${f.missed}, so it is filmed again.`", motion)
        self.assertIn("const clock = setInterval(drawForge, 1000);", motion)
        self.assertIn("a move that is new gets its row now", motion)
        # the end: ready, and shown on the avatar; or why not, with the words of the move kept to try again
        self.assertIn("could not be made`", motion)
        self.assertIn("S.move.name.trim() === asked.title && S.move.prompt.trim() === asked.prompt) S.move = { name:", motion)
        # a clip the studio films by itself after the call does not lock the buttons, a stream lost on
        # the way is not called a failed clip, and one avatar's result is not shown under another
        self.assertIn('const making = () => Boolean(S.forge) || clips().some((c) => c.status === "generating");', motion)
        self.assertIn("if (heard) lost = true; else failed.push(", motion)
        self.assertIn("if (S.slug !== slug) {", motion)
        self.assertIn("if (S.slug === slug) S.motion = r.ok ? r : null;", motion)
        self.assertIn('S.scene === "call") play(made[0].id);', motion)
        self.assertIn('value="${esc(S.move.name)}"', motion)
        # a making this page did not start is shown too, and watched to its end
        self.assertIn("else if (busy && !S.forge) watchMaking();", motion)
        self.assertIn(".making { position: sticky;", PAGE)  # the line stays in view wherever the list is scrolled

    def test_a_result_stays_on_screen_until_the_next_one_can_be_seen(self):
        canvas = (REPO / "sdk" / "web" / "canvas.js").read_text(encoding="utf-8")
        show = canvas[canvas.index("async _show("):canvas.index("_save(id) {")]
        self.assertLess(show.index("await tile.ready;"), show.index("this._free(one)"))
        self.assertNotIn("innerHTML", canvas)  # what an entity writes is never markup of the page

    def test_the_stage_says_whether_the_avatar_is_dreaming(self):
        self.assertIn('S.client.dream("scene", prompt);', PAGE)
        # with the picture: the engine is already in the next scene while the last one still plays
        self.assertIn('!["", "studio", "home"].includes(t.shown_scene ?? t.active_scene ?? "")', PAGE)
        self.assertRegex(PAGE, r"body\.live-dream #figure \{ --open: 1; \}")
        self.assertNotIn("canvas.clear", PAGE[PAGE.index("function setDream(state)"):PAGE.index('$("wake").onclick')])  # its avatar decides
        # in the header, where no shared result can cover it
        self.assertIn('id="wake"', PAGE[PAGE.index('<div id="status"'):PAGE.index('<div id="topRight">')])
        self.assertNotIn("/v1/live/world", PAGE)  # one way in, whoever asks
        self.assertLess(PAGE.index("function setDream(state)"), PAGE.index('$("wake").onclick'))

    def test_deleting_an_avatar_or_a_clip_is_asked_first(self):
        home = PAGE[PAGE.index("async function removeAvatar("):PAGE.index("async function goHome(")]
        self.assertIn("if (!(await sure(`Delete ${name}?`", home)
        self.assertIn('await j(`/v1/studio/avatars/${encodeURIComponent(slug)}`, { method: "DELETE" });', home)
        self.assertIn("if (!r.ok) return toast(r.error);", home)  # the mind stays when the avatar did
        self.assertLess(home.index("/v1/studio/avatars/"), home.index("/v1/mind/"))
        clip = PAGE[PAGE.index("async function removeClip("):PAGE.index('$("pane").addEventListener("input"')]
        self.assertIn("if (!(await sure(`Delete ${c.title}?`", clip)
        self.assertIn("/v1/studio/motions/${encodeURIComponent(slug)}/${encodeURIComponent(id)}", clip)
        # only what the studio may delete carries the button; the question starts on Keep and Escape answers it
        self.assertIn("S.avatars.find((a) => a.slug === slug)?.removable ?", PAGE)
        self.assertIn("${c.removable ? `<button class=\"icon bin\" data-bin=", PAGE)
        self.assertIn('$("sureNo").focus();', PAGE)
        self.assertIn('if (document.querySelector("dialog[open]")) return;', PAGE)

    def test_a_clip_is_made_again_from_words_the_user_may_rewrite(self):
        again = PAGE[PAGE.index("async function remake("):PAGE.index("async function removeClip(")]
        self.assertIn("const words = await direct(c);", again)
        self.assertIn("if (words === null) return;", again)  # called off: nothing is filmed
        self.assertIn("forge({ clips: [id], force: true, directions: { [id]: words } }, c.title);", again)
        self.assertIn("else if (b.dataset.forge) remake(b.dataset.forge);", PAGE)
        ask = PAGE[PAGE.index("function direct(c)"):PAGE.index('$("directYes").addEventListener')]
        self.assertIn("box.value = c.direction || std;", ask)
        self.assertIn('$("directStd").hidden = !std || box.value.trim() === std;', ask)

    def test_a_voice_is_recorded_only_where_a_recording_can_become_one(self):
        self.assertIn("S.canRecord = Boolean(a.can_record_voice);", PAGE)
        self.assertIn('${S.canRecord ? `<button class="chip" id="recGo"', PAGE)

    def test_a_voice_is_recorded_in_full_and_never_past_what_the_encoder_takes(self):
        """The voice codec works at 44.1 kHz: a recording made at 16 kHz had lost everything above
        8 kHz before it was cloned. And the encoder takes under 30 seconds, so the page stops first."""
        start = PAGE[PAGE.index("async function recordStart()"):PAGE.index("async function recordStop()")]
        self.assertIn("new AudioContext({ sampleRate: 44100 })", start)
        self.assertNotIn("16000", start)
        self.assertIn("if (heard >= REC_MAX_S * ctx.sampleRate) recordStop();", start)
        self.assertIn("const REC_MAX_S = 25;", PAGE)
        # the microphone is let go, once, even when the draft it was for is gone
        stop = PAGE[PAGE.index("async function recordStop()"):PAGE.index("/* ---------- mind ---------- */")]
        self.assertLess(stop.index("rec = null;"), stop.index("await ctx.close()"))
        self.assertLess(stop.index("getTracks().forEach((t) => t.stop())"), stop.index("if (!d) return;"))

    def test_a_long_model_list_is_searched_not_scrolled(self):
        form = PAGE[PAGE.index("function mindForm("):PAGE.index("async function saveMind(")]
        self.assertIn('data-model="${esc(id)}"', form)  # each match is a row to click
        self.assertIn("words.every((w) => id.toLowerCase().includes(w))", form)  # "gemini flash" finds google/gemini-…-flash
        self.assertNotIn("<select class=\"f-model\"", form)

    def test_a_page_without_the_microphone_says_where_to_talk(self):
        self.assertIn("S.health?.https_port", PAGE)
        self.assertIn("browsers allow the microphone only over https", PAGE)


class NativeClientStream(AioHTTPTestCase):
    """An app on the paired stream asks for an avatar by name, the same as the web page does."""

    async def get_application(self) -> web.Application:
        self.restored: list[str] = []
        self.on_stage = "default"
        self.health_takes, self.asked = 0.0, asyncio.Event()
        engine = web.Application()

        async def switch(req):  # an engine that restarted: it knows none of the avatars built here
            if (await req.json()).get("entity") == "bundled":
                self.on_stage = "bundled"
                return web.json_response({"ok": True, "entity": "bundled"})
            return web.json_response({"ok": False, "error": "unknown entity"}, status=404)

        async def health(_req):
            entity = self.on_stage
            self.asked.set()
            await asyncio.sleep(self.health_takes)
            return web.json_response({"ok": True, "entity": entity, "available_entities": ["bundled", "vale"]})

        engine.router.add_post("/v1/live/switch", switch)
        engine.router.add_get("/health", health)
        self.engine = TestServer(engine)
        await self.engine.start_server()
        self._state = tempfile.TemporaryDirectory()
        here = {f"SPARKLIVE_{k}_DIR": f"{self._state.name}/{k.lower()}" for k in ("STATE", "PACKS", "BANKS")}
        with unittest.mock.patch.dict(os.environ, here):
            app = create_app(str(self.engine.make_url("")).rstrip("/"), REPO / "web")

        def restore(slug: str) -> dict:  # as the studio does: registered with the engine and put on stage
            self.restored.append(slug)
            self.on_stage = slug
            return {"ok": True}

        app[AVATAR_RESTORE_KEY] = restore
        return app

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        await self.engine.close()
        self._state.cleanup()

    async def _until(self, want: list[str]) -> None:
        for _ in range(100):
            if self.restored == want:
                return
            await asyncio.sleep(0.02)
        self.assertEqual(self.restored, want)

    async def test_a_page_from_another_site_cannot_change_minds_or_avatars(self):
        """A browser that trusts this box's HTTPS would otherwise let any site it has open rewrite a mind."""
        mind = {"name": "Vale", "brain": {"provider": "ollama"}}
        elsewhere = {"Sec-Fetch-Site": "cross-site", "Origin": "https://elsewhere.example"}
        for method, path in (("PUT", "/v1/mind/vale"), ("POST", "/v1/mind/keys"), ("POST", "/v1/studio/avatars"),
                             ("DELETE", "/v1/studio/avatars/vale"), ("DELETE", "/v1/studio/motions/vale/nod"),
                             ("OPTIONS", "/v1/mind/vale")):  # fmt: skip
            r = await self.client.request(method, path, json=mind, headers=elsewhere)
            self.assertEqual(r.status, 403, f"{method} {path}")
        # over plain http a browser sends no Sec-Fetch-Site, only where the page came from
        for method, path in (("PUT", "/v1/mind/vale"), ("DELETE", "/v1/studio/avatars/vale"), ("OPTIONS", "/v1/mind/vale")):
            r = await self.client.request(method, path, json=mind, headers={"Origin": "http://elsewhere.example"})
            self.assertEqual(r.status, 403, f"{method} {path} over plain http")
        self.assertIsNone((await (await self.client.get("/v1/mind/vale")).json())["mind"])
        own = {"Origin": str(self.client.make_url("")).rstrip("/")}
        self.assertEqual((await self.client.put("/v1/mind/vale", json=mind, headers=own)).status, 200)
        self.assertEqual((await self.client.delete("/v1/mind/vale", headers=own)).status, 200)

        for headers in ({"Sec-Fetch-Site": "same-origin"}, {}):  # this box's own page; an app that is not a browser
            self.assertEqual((await self.client.put("/v1/mind/vale", json=mind, headers=headers)).status, 200)
        # A page elsewhere that embeds the SDK still places calls and reads what is here.
        self.assertEqual((await self.client.get("/v1/mind/vale", headers=elsewhere)).status, 200)
        self.assertNotEqual((await self.client.post("/v1/bridge/config", json={}, headers=elsewhere)).status, 403)

    async def test_a_page_never_runs_with_an_older_part_of_the_sdk(self):
        for part in ("spark-live.js", "canvas.js"):
            r = await self.client.get(f"/sdk/web/{part}")
            self.assertEqual((r.status, "no-store" in r.headers["Cache-Control"]), (200, True), part)

    async def test_a_deleted_avatar_is_not_offered_while_the_engine_still_holds_it(self):
        offered = lambda: self.client.get("/health")
        self.assertEqual((await (await offered()).json())["available_entities"], ["bundled", "vale"])
        self.app[AVATARS_GONE_KEY] = lambda: {"vale"}
        self.assertEqual((await (await offered()).json())["available_entities"], ["bundled"])

    async def test_an_avatar_a_restarted_engine_forgot_is_put_back(self):
        async with self.client.ws_connect("/ws/stream?paired=1&entity=vale") as ws:
            await self._until(["vale"])
            await ws.send_json({"type": "switch", "entity": "orin"})
            await self._until(["vale", "orin"])

    async def test_a_turn_right_after_a_switch_is_answered_by_the_new_avatar(self):
        """The bridge asks the gateway who is on stage; it must not hear the avatar that just left."""
        bridge = self.app[VOICE_BRIDGE_KEY]
        r = await self.client.post("/v1/live/switch", json={"entity": "bundled"})
        self.assertEqual(r.status, 200)
        self.assertEqual(await bridge._resolve_entity(), "bundled")
        await self.client.post("/v1/live/switch", json={"entity": "vale"})  # put back, then on stage
        self.assertEqual(await bridge._resolve_entity(), "vale")
        async with self.client.ws_connect("/ws/stream?paired=1&entity=bundled"):
            for _ in range(100):  # the stream opens, then switches
                if await bridge._resolve_entity() == "bundled":
                    break
                await asyncio.sleep(0.02)
            self.assertEqual(await bridge._resolve_entity(), "bundled")

    async def test_an_answer_from_before_a_switch_does_not_put_the_old_avatar_back(self):
        """The first call after a start would otherwise get a mind without tools, for as long as it lasts."""
        bridge = self.app[VOICE_BRIDGE_KEY]
        self.health_takes = 0.3
        self.asked.clear()
        await self.asked.wait()
        await self.client.post("/v1/live/switch", json={"entity": "bundled"})
        for _ in range(40):
            self.assertEqual(await bridge._resolve_entity(), "bundled")
            await asyncio.sleep(0.01)


if __name__ == "__main__":
    unittest.main()
