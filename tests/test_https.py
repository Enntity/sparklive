# SPDX-License-Identifier: Apache-2.0
"""The gateway's HTTPS port: what lets a browser on another computer use the microphone."""

import asyncio
import os
from pathlib import Path
import socket
import ssl
import stat
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import aiohttp  # noqa: E402
from aiohttp import web  # noqa: E402

from gateway.webrtc_gateway import HTTPS_KEY, https_context, serve  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class HttpsPort(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tls = Path(tmp.name) / "tls"

    def test_a_certificate_is_made_once_and_its_key_is_private(self):
        https_context(self.tls)
        made = (self.tls / "cert.pem").read_bytes(), (self.tls / "key.pem").read_bytes()
        self.assertEqual(stat.S_IMODE((self.tls / "key.pem").stat().st_mode), 0o600)
        https_context(self.tls)  # the next start, or your own certificate put there: used as it is
        self.assertEqual(((self.tls / "cert.pem").read_bytes(), (self.tls / "key.pem").read_bytes()), made)

    def test_half_of_a_pair_is_left_alone(self):
        self.tls.mkdir()
        (self.tls / "key.pem").write_text("somebody's key")  # its certificate misnamed, or not copied yet
        with self.assertRaises(FileNotFoundError):
            https_context(self.tls)
        self.assertEqual((self.tls / "key.pem").read_text(), "somebody's key")

    async def app(self) -> web.Application:
        app = web.Application()
        app[HTTPS_KEY] = {"port": 0}

        async def hello(req: web.Request) -> web.Response:
            return web.json_response({"scheme": req.scheme, "https_port": req.app[HTTPS_KEY]["port"]})

        app.router.add_get("/", hello)
        return app

    async def serving(self, app: web.Application, port: int, https_port: int) -> None:
        """Start the gateway and wait until both ports take connections."""
        task = asyncio.create_task(serve(app, "127.0.0.1", port, https_port, self.tls))

        async def stop() -> None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.addAsyncCleanup(stop)
        for _ in range(100):
            try:
                for each in (port, https_port):
                    socket.create_connection(("127.0.0.1", each), timeout=0.2).close()
                return
            except OSError:
                await asyncio.sleep(0.02)
        self.fail("the gateway did not start")

    async def test_one_gateway_answers_plain_and_over_https(self):
        port, https_port = free_port(), free_port()
        await self.serving(await self.app(), port, https_port)
        trusting = ssl.create_default_context(cafile=str(self.tls / "cert.pem"))  # as a browser told to trust it
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{port}/") as r:  # this box, native apps and the CLI, as before
                self.assertEqual(await r.json(), {"scheme": "http", "https_port": https_port})
            async with http.get(f"https://localhost:{https_port}/", ssl=trusting) as r:
                self.assertEqual((await r.json())["scheme"], "https")

    async def test_a_gateway_that_cannot_offer_https_still_starts(self):
        port, taken = free_port(), socket.socket()
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        self.addCleanup(taken.close)
        await self.serving(await self.app(), port, taken.getsockname()[1])
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{port}/") as r:
                self.assertEqual((await r.json())["https_port"], 0)  # and the page is not sent to a dead address

    async def test_a_gateway_told_off_or_nonsense_for_its_https_port_still_starts(self):
        port = free_port()
        gateway = await asyncio.create_subprocess_exec(
            sys.executable, str(REPO / "gateway" / "webrtc_gateway.py"), "--host", "127.0.0.1", "--port", str(port),
            env={**os.environ, "SPARKLIVE_HTTPS_PORT": "off", "SPARKLIVE_STATE_DIR": str(self.tls.parent)},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )  # fmt: skip
        try:
            started = await asyncio.wait_for(gateway.stdout.readuntil(b"[gateway] http://"), timeout=30)
            self.assertNotIn(b"Traceback", started)
        finally:
            gateway.terminate()
            await gateway.wait()
        self.assertFalse(self.tls.exists())  # and no certificate was made for a port nobody asked for


if __name__ == "__main__":
    unittest.main()
