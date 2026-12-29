# SPDX-License-Identifier: Apache-2.0
"""Tests for the `sparklive` command: what `install` and `up` hand to Docker."""

import http.server
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock

REPO_ROOT = Path(__file__).resolve().parent.parent


def sparklive(*args: str, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "bin" / "sparklive"), *args],
        capture_output=True, text=True, check=check, env={**os.environ, **(env or {})},
    )  # fmt: skip


class SparkLiveCli(unittest.TestCase):
    def test_install_fetches_the_profiles_bundle_and_then_the_starter_avatars(self):
        packs, *avatars = [line for line in sparklive("install", "--profile", "compact", "--dry-run").stdout.splitlines()]
        self.assertTrue(packs.endswith(" install sparklive-compact"), packs)
        self.assertEqual(len(avatars), 2)
        for line in avatars:
            self.assertRegex(line, r" install-avatar hf:Enntity/SparkLive-Starter-(Vela|Mira)@[0-9a-f]{40}$")
        for line in (packs, *avatars):
            self.assertIn("run --rm --user ", line)  # what lands belongs to whoever ran it, not to root
            self.assertIn("docker-compose.yml", line)

    def test_install_can_leave_the_starter_avatars_out(self):
        self.assertEqual(len(sparklive("install", "--no-starter", "--dry-run").stdout.splitlines()), 1)

    def test_install_defaults_to_the_profile_that_up_starts(self):
        self.assertTrue(sparklive("install", "--dry-run").stdout.splitlines()[0].endswith(" install sparklive-presence"))
        self.assertIn("SPARKLIVE_BUNDLE=sparklive-presence.json", sparklive("up", "--dry-run").stdout)

    def test_every_profile_can_be_installed_and_started(self):
        listed = sparklive("profiles").stdout
        for profile in ("presence", "compact", "single-box", "rtx-96g", "rtx-64g", "rtx-32g", "avatar-only"):
            self.assertIn(f"bundle=sparklive-{profile}.json", listed)
            self.assertIn(f" install sparklive-{profile}", sparklive("install", "--profile", profile, "--dry-run").stdout)
            self.assertIn(f"SPARKLIVE_BUNDLE=sparklive-{profile}.json", sparklive("up", "--profile", profile, "--dry-run").stdout)

    def test_the_profile_that_fills_the_gpu_leaves_little_of_it_free(self):
        def up(profile, **env):
            return sparklive("up", "--profile", profile, "--dry-run", env={"SPARKLIVE_HEADROOM_GIB": "", **env}).stdout

        self.assertIn("SPARKLIVE_HEADROOM_GIB=0.5", up("rtx-96g"))
        self.assertIn("SPARKLIVE_HEADROOM_GIB=0.5", up("rtx-96g", SPARKLIVE_HEADROOM_GIB="4"))
        self.assertIn("SPARKLIVE_HEADROOM_GIB=2", up("rtx-96g", SPARKLIVE_HEADROOM_GIB="2"))
        self.assertNotIn("HEADROOM", up("presence"))

    def test_install_makes_the_folders_it_fills_so_they_are_not_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "bin" / "docker"  # stands in for docker: this test fetches nothing
            docker.parent.mkdir()
            docker.write_text("#!/bin/sh\nexit 0\n")
            docker.chmod(0o755)
            env = {"SPARKLIVE_PACKS_DIR": f"{tmp}/packs", "SPARKLIVE_STATE_DIR": f"{tmp}/state",
                   "SPARKLIVE_ASSETS_DIR": f"{tmp}/assets", "PATH": f"{docker.parent}:{os.environ['PATH']}"}
            self.assertEqual(sparklive("install", env=env).returncode, 0)
            for made in ("packs", "state/avatars", "assets"):
                self.assertTrue((Path(tmp) / made).is_dir(), made)

    def test_what_stops_an_install_is_said_in_a_line_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            no_docker = sparklive("install", env={"PATH": tmp}, check=False)
            self.assertEqual(no_docker.returncode, 1)
            self.assertIn("Docker", no_docker.stderr)
            self.assertNotIn("Traceback", no_docker.stderr)

            docker = Path(tmp) / "docker"
            docker.write_text("#!/bin/sh\nexit 0\n")
            docker.chmod(0o755)
            (Path(tmp) / "a-file").write_text("not a folder")
            env = {"SPARKLIVE_PACKS_DIR": f"{tmp}/a-file/packs", "PATH": f"{tmp}:{os.environ['PATH']}"}
            no_folder = sparklive("install", env=env, check=False)
            self.assertEqual(no_folder.returncode, 1)
            self.assertIn("SPARKLIVE_PACKS_DIR", no_folder.stderr)
            self.assertNotIn("Traceback", no_folder.stderr)

    def test_install_and_up_say_what_comes_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"  # stands in for docker: nothing is fetched or started
            docker.write_text("#!/bin/sh\nexit 0\n")
            docker.chmod(0o755)
            env = {"SPARKLIVE_PACKS_DIR": f"{tmp}/packs", "SPARKLIVE_STATE_DIR": f"{tmp}/state", "SPARKLIVE_PORT": "",
                   "SPARKLIVE_BOT_KIND": "", "SPARKLIVE_HTTPS_PORT": "",
                   "SPARKLIVE_ASSETS_DIR": f"{tmp}/assets", "PATH": f"{tmp}:{os.environ['PATH']}"}  # fmt: skip
            self.assertIn("./bin/sparklive up", sparklive("install", env=env).stdout)
            self.assertIn("./bin/sparklive up --profile compact", sparklive("install", "--profile", "compact", env=env).stdout)

            plain = sparklive("up", env={**env, "SPARKLIVE_HTTPS_PORT": ""}).stdout
            self.assertIn("http://localhost:8790", plain)
            self.assertNotIn("https://", plain)
            self.assertIn("SPARKLIVE_HTTPS_PORT=8443", plain)  # how to get the microphone from another computer
            self.assertNotIn("needs a mind", plain)  # the default `presence` profile runs Qwen4 locally
            self.assertIn("needs a mind", sparklive("up", "--profile", "compact", env=env).stdout)
            self.assertNotIn("needs a mind", sparklive("up", "--profile", "single-box", env=env).stdout)
            self.assertNotIn("needs a mind", sparklive("up", "--profile", "rtx-96g", env=env).stdout)
            self.assertNotIn("needs a mind", sparklive("up", "--profile", "rtx-64g", env=env).stdout)
            self.assertIn("needs a mind", sparklive("up", "--profile", "rtx-32g", env=env).stdout)
            self.assertNotIn("needs a mind", sparklive("up", "--bot-kind", "claude-code", env=env).stdout)  # it has one

            # Under Windows, what the GPU holds counts against a limit Windows sets. Linux is killed at it.
            self.assertNotIn("page file", sparklive("up", "--profile", "rtx-96g", env=env).stdout)
            windows = Path(tmp) / "powershell.exe"
            for limit_kb, warned in (("128450000\r\n", True), ("166195700\r\n", False), ("no answer", False)):
                windows.write_text(f"#!/bin/sh\nprintf '{limit_kb}'\n")
                windows.chmod(0o755)
                for command in ("install", "up"):
                    said = sparklive(command, "--profile", "rtx-96g", env=env).stdout
                    self.assertEqual("page file" in said, warned, (command, limit_kb))
                self.assertNotIn("page file", sparklive("up", "--profile", "compact", env=env).stdout)

    def test_up_gives_the_https_address_the_gateway_really_opened(self):
        """Not the one in the settings: another program may hold that port, and then there is none."""
        answers = {"ok": False, "state": "booting", "https_port": 8443}  # the engine is still loading its models

        class Gateway(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(answers).encode()
                self.send_response(503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        gateway = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        threading.Thread(target=gateway.serve_forever, daemon=True).start()
        self.addCleanup(gateway.server_close)
        self.addCleanup(gateway.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.write_text("#!/bin/sh\nexit 0\n")
            docker.chmod(0o755)
            env = {"SPARKLIVE_HTTPS_PORT": "8443", "SPARKLIVE_PORT": str(gateway.server_address[1]),
                   "PATH": f"{tmp}:{os.environ['PATH']}"}  # fmt: skip
            up = sparklive("up", env=env).stdout
            # an address another computer can use: a bare name often resolves nowhere but on the box itself
            self.assertRegex(up, r"From another computer\s+https://\S+:8443")
            self.assertNotIn("has not answered", up)

            answers["https_port"] = 0
            up = sparklive("up", env=env).stdout
            self.assertNotIn("https://", up)
            self.assertIn("HTTPS could not start on port 8443", up)

            gateway.shutdown()  # a gateway that has not answered yet: say what is set, and that it is not confirmed
            gateway.server_close()
            up = sparklive("up", env=env).stdout
            self.assertRegex(up, r"https://\S+:8443")
            self.assertIn("has not answered yet", up)

    def test_a_folder_setting_left_empty_means_the_default_as_it_does_to_compose(self):
        loader = importlib.machinery.SourceFileLoader("sparklive_cli", str(REPO_ROOT / "bin" / "sparklive"))
        cli = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(cli)
        home = Path(tempfile.gettempdir()).resolve()
        with unittest.mock.patch.dict(os.environ, {"SPARKLIVE_PACKS_DIR": ""}):
            self.assertEqual(cli._stack_dir("SPARKLIVE_PACKS_DIR", "./packs"), REPO_ROOT / "deploy" / "packs")
        with unittest.mock.patch.dict(os.environ, {"SPARKLIVE_PACKS_DIR": "~/packs", "HOME": str(home)}):
            self.assertEqual(cli._stack_dir("SPARKLIVE_PACKS_DIR", "./packs"), home / "packs")

    def test_compose_serves_the_presence_bundle_and_keeps_what_the_engine_films(self):
        compose = (REPO_ROOT / "deploy" / "docker-compose.yml").read_text()
        self.assertIn("/packs/${SPARKLIVE_BUNDLE:-sparklive-presence.json}", compose)
        self.assertIn("- --scene-cache\n      - /assets/scene_cache", compose)
        self.assertIn('entrypoint: ["glitter", "install", "--dir", "/packs"]', compose)
        self.assertIn('entrypoint: ["glitter", "install", "--dir", "/state/avatars"]', compose)
        self.assertEqual(compose.count('profiles: ["install"]'), 2)


if __name__ == "__main__":
    unittest.main()
