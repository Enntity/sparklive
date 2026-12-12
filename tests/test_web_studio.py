# SPDX-License-Identifier: Apache-2.0
"""The web studio is one static page; this keeps it honest about the gateway it talks to."""

import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
import unittest.mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from gateway.webrtc_gateway import create_app  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
