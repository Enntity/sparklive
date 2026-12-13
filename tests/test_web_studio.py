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
from studio.api import AVATAR_RESTORE_KEY  # noqa: E402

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


class NativeClientStream(AioHTTPTestCase):
    """An app on the paired stream asks for an avatar by name, the same as the web page does."""

    async def get_application(self) -> web.Application:
        self.restored: list[str] = []
        self.on_stage = "default"
        engine = web.Application()

        async def switch(req):  # an engine that restarted: it knows none of the avatars built here
            if (await req.json()).get("entity") == "bundled":
                self.on_stage = "bundled"
                return web.json_response({"ok": True, "entity": "bundled"})
            return web.json_response({"ok": False, "error": "unknown entity"}, status=404)

        async def health(_req):
            return web.json_response({"ok": True, "entity": self.on_stage})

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


if __name__ == "__main__":
    unittest.main()
