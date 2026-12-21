# SPDX-License-Identifier: Apache-2.0
"""Lookup tools a mind on this network may call: web search and the owner's shared folders.

Each tool is registered with the call's `BackgroundToolManager` only when its setting is present, and only
while the mind is a model on this box or the local network, so the owner's files never reach a cloud provider:
  - `SPARKLIVE_SEARCH_URL`: a SearXNG endpoint (`<url>/search?q=…&format=json`) for `web_search`
  - `SPARKLIVE_FILE_ROOTS`: `:`-separated folders for `search_files` (ripgrep, else `grep -r`) and `read_file`
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import shutil
from typing import Any

import aiohttp

from .adapters import on_this_network
from .tool_runner import BackgroundToolManager

NAMES = ("web_search", "search_files", "read_file")
MAX_HITS = 20
READ_BYTES = 8192  # the manager keeps the first 1200 characters of a result: a spoken answer needs the gist


def _params(name: str, description: str) -> dict[str, Any]:
    return {"type": "object", "properties": {name: {"type": "string", "description": description}}, "required": [name]}


class LookupTools:
    def __init__(self, *, search_url: str = "", file_roots: list[str] | tuple[str, ...] = ()) -> None:
        self.search_url = search_url.strip().rstrip("/")
        self.file_roots = [Path(r).resolve() for r in file_roots if r.strip() and Path(r).is_dir()]

    @classmethod
    def from_env(cls) -> "LookupTools":
        return cls(search_url=os.environ.get("SPARKLIVE_SEARCH_URL", ""),
                   file_roots=os.environ.get("SPARKLIVE_FILE_ROOTS", "").split(":"))

    def sync(self, manager: BackgroundToolManager, adapter: Any) -> None:
        """Offer the tools to this mind, or withdraw them: called whenever the call's adapter changes."""
        for name in NAMES:
            manager.unregister(name)
        if not on_this_network(str(getattr(adapter, "base_url", "") or "")):
            return
        if self.search_url:
            manager.register("web_search", "Search the web for news, facts that change, or anything you are unsure of. "
                             "Returns titles, links and snippets.", _params("query", "What to look for"),
                             self._web_search, timeout_s=20.0)
        if self.file_roots:
            manager.register("search_files", "Find lines containing some text in the owner's shared folders. "
                             "Returns path:line:text.", _params("text", "Text to find, case-insensitive"),
                             self._search_files, timeout_s=15.0)
            manager.register("read_file", "Read the start of one file in the owner's shared folders, "
                             "such as a path search_files returned.", _params("path", "The file's path"),
                             self._read_file, background=False, timeout_s=5.0)

    async def _web_search(self, args: dict[str, Any]) -> Any:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("empty query")
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as http:
            async with http.get(f"{self.search_url}/search", params={"q": query, "format": "json"}) as resp:
                resp.raise_for_status()
                data = await resp.json(content_type=None)
        hits = [{"title": r.get("title"), "url": r.get("url"), "snippet": str(r.get("content") or "")[:200]}
                for r in (data.get("results") or [])[:5]]
        return hits or "no results"

    async def _search_files(self, args: dict[str, Any]) -> str:
        text = str(args.get("text") or "").strip()
        if not text:
            raise ValueError("empty text")
        rg = shutil.which("rg")
        cmd = ([rg, "-i", "-F", "-n", "--no-heading", "-m", "3", "--max-filesize", "2M", "--", text] if rg
               else ["grep", "-r", "-i", "-F", "-n", "-I", "-m", "3", "--", text])
        proc = await asyncio.create_subprocess_exec(*cmd, *map(str, self.file_roots),
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
        finally:
            if proc.returncode is None:  # timed out, or the caller cancelled the task
                proc.kill()
        lines = out.decode("utf-8", "replace").splitlines()[:MAX_HITS]
        return "\n".join(line[:240] for line in lines) or "no matches"

    def _read_file(self, args: dict[str, Any]) -> str:
        path = Path(str(args.get("path") or "")).expanduser()
        target = (path if path.is_absolute() else self.file_roots[0] / path).resolve()
        if not any(target.is_relative_to(root) for root in self.file_roots):  # resolve() has followed any symlink
            raise ValueError("that path is outside the shared folders")
        if not target.is_file():
            raise ValueError("no such file")
        with target.open("rb") as f:
            return f.read(READ_BYTES).decode("utf-8", "replace")
