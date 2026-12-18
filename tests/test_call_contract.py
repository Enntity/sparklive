# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from bridge.call_contract import Registry, CONTRACT, HELLO
from bridge.minds import MindStore, adapter_config_for
from bridge.enntity_runtime import COMMAND_ENV
from gateway.pack_sync import compute_pack_digest


class RegisteredCalls(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.packs = self.root / "avatars"
        self.packs.mkdir()
        self.records = Registry(self.root)
        self.records.enroll("alpha", "lite", "session-1", ["node", "cli.js"])
        self.records.enroll("bravo", "full", "person-2", url="wss://runtime.invalid/acp")
        env = patch.dict(os.environ, {"SPARKLIVE_LITE_AVATAR": "alpha", "SPARKLIVE_LITE_CMD": "node cli.js",
                                      COMMAND_ENV: ""})
        env.start()
        self.addCleanup(env.stop)
        self.store = MindStore(self.root, avatars_root=self.packs)
        self.a = self.store.put("alpha", {"brain": {"mode": "runtime"}})
        self.b = self.store.put("bravo", {"brain": {"mode": "runtime", "runtime_url": "wss://runtime.invalid/acp"}})

    def test_pin_and_route_are_independent_of_editable_mind(self):
        for mind in (self.a, self.b):
            self.assertNotIn("key", self.store.public(mind["slug"]))
            self.assertEqual(adapter_config_for(mind, self.store)["_registration"].pack, mind["slug"])
            with self.assertRaises(web.HTTPConflict):
                self.store.delete(mind["slug"])
            with self.assertRaises(ValueError):
                self.store.put(mind["slug"], {"brain": {"mode": "runtime", "runtime_url": "wss://wrong.invalid"}})
            with self.assertRaises(ValueError):
                self.store.put(mind["slug"], {"brain": {"mode": "direct"}})
        with self.assertRaises(ValueError):
            self.records.enroll("different", "lite", "person-2", ["node"])
        with self.assertRaises(ValueError):
            self.records.enroll("alpha", "full", "person-3", ["full"])
        with patch.dict(os.environ, {"SPARKLIVE_LITE_CMD": ""}):
            with self.assertRaises(ValueError):
                adapter_config_for(self.a, self.store)
        with patch.dict(os.environ, {"SPARKLIVE_LITE_AVATAR": "bravo"}):
            with self.assertRaises(ValueError):
                adapter_config_for(self.b, self.store)
        self.store._minds["bravo"]["slug"] = "alpha"
        with self.assertRaises(ValueError):
            self.store.get("bravo")

    def test_missing_file_or_swapped_backup_is_not_a_new_character(self):
        path = self.records.bound["alpha"].path
        path.unlink()
        with self.assertRaises(OSError):
            MindStore(self.root)
        shutil.copy(self.records.bound["bravo"].path, path)
        with self.assertRaises(ValueError):
            MindStore(self.root)

    def test_pack_verification_on_restore(self):
        pack = self.packs / "third"
        pack.mkdir()
        source = pack / "voice_ref.json"
        source.write_text("approved")
        self.records.enroll("third", "full", "person-3", ["full"], digest=compute_pack_digest(pack)[0])
        MindStore(self.root, avatars_root=self.packs)
        source.write_text("unapproved")
        with self.assertRaises(ValueError):
            MindStore(self.root, avatars_root=self.packs)

    def test_authenticate_before_adopting_session_capabilities(self):
        for slug, policy in [("alpha", "session"), ("bravo", "persistent")]:
            record = self.records.bound[slug]
            offer = record.offer()
            response = {**offer, **CONTRACT["policy"][policy],
                        "proof": record.proof("runtime", offer["nonce"], offer["issued"])}
            def verify(challenge=offer, **overrides):
                record.verify(challenge, {HELLO: {**response, **overrides}, "enntity/entityId": record.subject})
            verify()
            with self.assertRaises(ValueError):
                verify(record.offer())
            for change in [dict(nonce=""), dict(proof=offer["proof"]), dict(version=2),
                           dict(retainTranscript=True), dict(sessionTools=policy != "session")]:
                with self.assertRaises(ValueError):
                    verify(**change)

    def test_public_contract_matches_pin(self):
        folder = Path(__file__).resolve().parents[1] / "bridge"
        pin = json.loads((folder / "core.lock.json").read_text())
        self.assertEqual(hashlib.sha256((folder / "call-contract.json").read_bytes()).hexdigest(),
                         pin["files"]["contract.json"])
