# SPDX-License-Identifier: Apache-2.0
"""A mind on this network may look things up: the web, and only the folders the owner shared."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from aiohttp import web
from aiohttp.test_utils import TestServer

from bridge.adapters import create_adapter_from_config
from bridge.lookup_tools import LookupTools
from bridge.tool_runner import BackgroundToolManager


def offered(manager: BackgroundToolManager) -> set[str]:
    return {t["function"]["name"] for t in manager.openai_tools()} - {"list_background_tasks", "cancel_background_task"}


class LookingThingsUp(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.searched: list[dict] = []

        async def search(req: web.Request) -> web.Response:
            self.searched.append(dict(req.query))
            return web.json_response({"results": [{"title": "Spark", "url": "https://x", "content": "a box"}]})

        app = web.Application()
        app.router.add_get("/search", search)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.shared = Path(tmp.name) / "shared"
        self.shared.mkdir()
        (self.shared / "notes.md").write_text("The crystallinity was 41 percent.\n", encoding="utf-8")
        (Path(tmp.name) / "secret.txt").write_text("crystallinity of the private batch\n", encoding="utf-8")
        self.tools = LookupTools(search_url=str(self.server.make_url("")), file_roots=[str(self.shared)])
        self.manager = BackgroundToolManager()

    def mind(self, base_url: str):
        return create_adapter_from_config({"kind": "openai", "base_url": base_url})

    async def run_tool(self, name: str, args: dict):
        task = await self.manager.spawn("c1", name, args)
        handle = self.manager._handles.get(task.task_id)
        if handle is not None:
            await handle
        return task

    async def test_a_model_on_this_network_is_offered_the_tools_and_a_cloud_model_none(self):
        for url in ("http://127.0.0.1:8000/v1", "http://localhost:11434/v1", "http://192.168.1.20:8000/v1"):
            self.tools.sync(self.manager, self.mind(url))
            self.assertEqual(offered(self.manager), {"web_search", "search_files", "read_file"}, url)
        for url in ("https://openrouter.ai/api/v1", "https://8.8.8.8/v1"):
            self.tools.sync(self.manager, self.mind(url))
            self.assertEqual(self.manager.openai_tools(), [], url)

    async def test_nothing_is_offered_until_it_is_set_up(self):
        LookupTools().sync(self.manager, self.mind("http://127.0.0.1:8000/v1"))
        self.assertEqual(self.manager.openai_tools(), [])

    async def test_the_web_is_searched_and_the_shared_folder_found_and_read(self):
        self.tools.sync(self.manager, self.mind("http://127.0.0.1:8000/v1"))
        web_hit = await self.run_tool("web_search", {"query": "DGX Spark"})
        self.assertEqual((web_hit.status, self.searched), ("completed", [{"q": "DGX Spark", "format": "json"}]))
        self.assertIn("a box", web_hit.result_text)

        found = await self.run_tool("search_files", {"text": "CRYSTALLINITY"})
        self.assertEqual(found.status, "completed")
        self.assertIn("notes.md:1:The crystallinity was 41 percent.", found.result_text)
        self.assertNotIn("private batch", found.result_text)

        read = await self.run_tool("read_file", {"path": "notes.md"})
        self.assertEqual((read.status, read.result_text), ("completed", "The crystallinity was 41 percent."))

    async def test_a_file_outside_the_shared_folders_is_never_read(self):
        self.tools.sync(self.manager, self.mind("http://127.0.0.1:8000/v1"))
        os.symlink(self.shared.parent / "secret.txt", self.shared / "link.txt")
        for path in ("../secret.txt", str(self.shared.parent / "secret.txt"), "link.txt"):
            task = await self.run_tool("read_file", {"path": path})
            self.assertEqual((task.status, task.error), ("failed", "that path is outside the shared folders"), path)


if __name__ == "__main__":
    unittest.main()
