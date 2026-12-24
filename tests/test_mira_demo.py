# SPDX-License-Identifier: Apache-2.0
"""The demo launcher must work without loading inference libraries or modifying a user's studio."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

from deploy import mira_demo as demo


class Demo(unittest.TestCase):
    def test_scope_and_tools(self):
        with patch.dict(os.environ, dict(LITE_TOOLS='1', LITE_WEB_KEY_FILE='secret',
                                         OPENAI_API_KEY='secret', SPARKLIVE_LITE_REGISTERS='stale')):
            for tools in [False, True]:
                root = Path('/example path')
                env = demo.environment(root, tools, '/node path/node')
                self.assertEqual(shlex.split(env['SPARKLIVE_LITE_CMD']),
                                 ['/node path/node', str(demo.LITE / 'src/cli.js'), 'acp'])
                for key in ('LITE_TOOLS', 'LITE_IMAGES', 'LITE_WORKSPACE_IMAGE'):
                    self.assertEqual(key in env, tools)
                self.assertEqual(env['SPARKLIVE_ENABLE_WEBRTC'], '0')
                self.assertFalse([k for k in env if k.startswith('SPARKLIVE_VAD') or k == 'SPARKLIVE_LITE_DELIVERY'])
                self.assertEqual(env['SPARKLIVE_LITE_AVATAR'], 'mira')
                self.assertEqual(env['LITE_MEMORY'], str(root / 'state/lite/notes.sqlite'))
                self.assertTrue({'LITE_WEB_KEY_FILE', 'OPENAI_API_KEY', 'SPARKLIVE_LITE_REGISTERS'}.isdisjoint(env))

    def test_bundle_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bundle.json'
            demo.write_bundle(p, Path(tmp))
            spec = json.loads(p.read_text())
            expected = [demo.MODEL_LOCK[k]['folder'] for k in ('drama3', 'flashhead', 'parakeet', 'qwen4')]
            self.assertEqual([Path(f).name for f in spec['sparkles']], expected)
            self.assertEqual(spec['on_demand_sparkles'], [str(Path(tmp) / demo.MODEL_LOCK['qwen-image']['folder'])])
            for model in demo.MODEL_LOCK.values():
                self.assertRegex(model['source'], r'^hf:Enntity/[\w.-]+@[a-f0-9]{40}$')
                self.assertRegex(model['manifest_sha256'], r'^[a-f0-9]{64}$')

    def test_verify_wrong_bytes_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / 'example'
            p.write_bytes(b'good')
            manifest = root / 'sparkle.json'
            manifest.write_text(json.dumps(dict(files=dict(example=dict(
                bytes=4, sha256=hashlib.sha256(b'good').hexdigest())))))
            spec = dict(manifest_sha256=demo.digest(manifest))
            demo.check_pack(root, spec, full=True)
            p.write_bytes(b'bad!')
            with self.assertRaisesRegex(SystemExit, 'checksum'):
                demo.check_pack(root, spec, full=True)
            manifest.write_text('{}')
            with self.assertRaisesRegex(SystemExit, 'different model'):
                demo.check_pack(root, spec, full=False)

    @patch.dict(os.environ, SPARKLIVE_LITE_CMD='node cli.js acp', SPARKLIVE_LITE_AVATAR='mira')
    def test_repeated_setup_preserves_mira_and_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            avatar = data / 'state/avatars/mira-avatar'
            avatar.mkdir(parents=True)
            custom = avatar / 'personal.txt'
            custom.write_text('keep')
            shipped = data / 'shipped'
            shipped.mkdir()
            (shipped / 'personal.txt').write_text('keep')
            self.enterContext(patch.object(demo, 'MIRA', shipped))
            demo.init_state(data)
            notes = data / 'state/lite/notes.sqlite'
            notes.write_bytes(b'keep')
            demo.init_state(data)
            self.assertEqual(notes.read_bytes(), b'keep')
            self.assertEqual(custom.read_text(), 'keep')
            custom.write_text('changed')
            with self.assertRaises(ValueError):
                demo.init_state(data)
            self.assertEqual(notes.read_bytes(), b'keep')
            minds = json.loads((data / 'state/minds.json').read_text())
            self.assertEqual(minds['mira']['brain']['mode'], 'runtime')

    def test_starter_loaded_before_warm_and_ordinary_adapter_rejected(self):
        from unittest.mock import MagicMock
        def response(obj):
            r = MagicMock()
            r.__enter__.return_value.read.return_value = json.dumps(obj).encode()
            return r
        answers = [response({'ok': True}), response({'entity': 'mira', 'warmed_voice': True}),
                   response({'config': {'active_adapter': 'openai'}})]
        with patch('urllib.request.urlopen', side_effect=answers) as client:
            with self.assertRaisesRegex(SystemExit, 'Runtime Lite did not activate'):
                demo.activate(12345)
        self.assertEqual([a.args[0].selector for a in client.call_args_list],
                         ['/v1/live/switch', '/v1/bridge/warm', '/v1/bridge/config'])
