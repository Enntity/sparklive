# SPDX-License-Identifier: Apache-2.0
"""A finished pack becomes an avatar folder that can learn, and stays as it was itself."""
import json
import tempfile
import unittest
from pathlib import Path

from gateway.pack_sync import compute_pack_digest
from studio.builder import adopt_shipped_avatars, bank_takes_clips, list_studio_avatars
from studio.motions import MotionForgeManager
from tools.open_pack import open_pack


class OpenPack(unittest.TestCase):
    def test_a_finished_pack_can_learn_once_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack, avatars, banks = Path(tmp) / "nova", Path(tmp) / "avatars", Path(tmp) / "banks"
            (pack / "voice_registers").mkdir(parents=True)
            banks.mkdir()
            (pack / "portrait.png").write_bytes(b"png")
            (pack / "wander_bank.safetensors").write_bytes(b"bank")
            (pack / "wander_manifest.json").write_text(json.dumps({
                "display_name": "Nova", "pack_tier": "full", "chunked_bookends": True, "clips": [{"id": "nod", "one_shot": True}]}))
            (pack / "voice_ref.json").write_text(json.dumps({"transcript": "Hi.", "codes": [[1]]}))
            (pack / "voice_registers" / "soft.json").write_text(json.dumps({"transcript": "Oh.", "codes": [[2]]}))
            digest = compute_pack_digest(pack)[0]
            with self.assertRaises(ValueError):
                open_pack(pack, avatars, "0" * 64)
            self.assertFalse(avatars.exists())
            home = open_pack(pack, avatars, digest)
            self.assertEqual(home.name, "nova-avatar")
            self.assertEqual(compute_pack_digest(pack)[0], digest)
            adopt_shipped_avatars(avatars, banks)
            voice = json.loads((banks / "nova_voice_ref.json").read_text())
            self.assertEqual((voice["entity"], voice["registers"]["soft"]["codes"]), ("nova", [[2]]))
            self.assertTrue(bank_takes_clips(banks, "nova"))
            self.assertFalse(bank_takes_clips(banks, "nova", "nod"))  # what it came with stays
            self.assertTrue(MotionForgeManager("http://127.0.0.1:9", avatars, banks)._learns("nova"))
            self.assertEqual([a["name"] for a in list_studio_avatars(avatars, banks)], ["Nova"])
            with self.assertRaises(FileExistsError):
                open_pack(pack, avatars, digest)


if __name__ == "__main__":
    unittest.main()
