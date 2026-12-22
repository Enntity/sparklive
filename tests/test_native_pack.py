# SPDX-License-Identifier: Apache-2.0
"""Native clip imports work without PyTorch and preserve causal windows."""
import base64
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from studio.source_pack import clip_metadata
from tools.build_wander_bank import build_visual_bank, native_clip


class NativeClipImport(unittest.TestCase):
    def test_incremental_clip_uses_portrait_only_at_opening(self):
        frames = np.arange(24, dtype=np.uint8)
        data = bytes(128 * 5 * 16 * 16 * 2)
        result = dict(ok=True, latent_shape=[128, 5, 16, 16], latent_dtype="BF16",
                      latent_b64=base64.b64encode(data).decode())
        with (patch("tools.build_wander_bank.studio_home", return_value=97),
              patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(result).encode())) as request):
            native_clip("http://localhost:8791", frames, portrait="home.png")
        self.assertEqual(request.call_args.args[0].data, bytes([97, *range(1, 24)]))
        self.assertEqual(frames[0], 0)

    def test_overlap_and_channel_order_through_short_final_chunk(self):
        seen = []

        def send(req, timeout):
            self.assertEqual(req.full_url, "http://localhost:8791/v1/live/encode_clip")
            # One byte per frame is enough to observe the client window boundaries.
            batch = list(req.data)
            seen.append((batch[0], batch[-1]))
            count = (len(batch) + 23) // 24
            array = np.zeros((128, count * 5, 16, 16), dtype="<u2")
            for i in range(count):
                # The causal input starts nine frames before this chunk's first frame.
                array[:, i*5:(i+1)*5, 0, 0] = np.arange(128)[:, None] * 256 + batch[max(0, i*24-9)]
            return io.BytesIO(json.dumps(dict(ok=True, latent_shape=list(array.shape), latent_dtype="BF16",
                latent_b64=base64.b64encode(array.tobytes()).decode())).encode())

        with patch("urllib.request.urlopen", send):
            dtype, shape, raw = native_clip("http://localhost:8791/", np.arange(146, dtype=np.uint8))
        self.assertEqual(seen, [(0, 71), (48, 119), (96, 145)])
        self.assertEqual(dtype, "BF16")
        self.assertEqual(shape, [128, 35, 16, 16])
        out = np.frombuffer(raw, dtype="<u2").reshape(shape)
        for channel in [0, 1, 77, 127]:
            np.testing.assert_array_equal(out[channel, ::5, 0, 0], np.array([0, 15, 39, 63, 87, 111, 135]) + channel*256)

    def test_truncated_or_wrong_shape_fails_before_bank_write(self):
        for shape in [[128, 5, 16, 16], [1]]:
            reply = io.BytesIO(json.dumps(dict(ok=True,latent_shape=shape,latent_dtype="BF16",latent_b64="")).encode())
            with patch("urllib.request.urlopen", return_value=reply), self.assertRaisesRegex(ValueError, "Invalid clip"):
                native_clip("http://localhost:8791", np.arange(24, dtype=np.uint8))


class SpeechHome(unittest.TestCase):
    def compile(self, clips):
        videos = [(clip_metadata(c), c["id"]) for c in clips]
        # The first frame is the shared home. The middle is deliberately
        # unrelated, as with a tilted idle or a phone in front of the face.
        def decode(cid, *_):
            return np.array([[[[ord(cid)]]], [[[250]]], [[[ord(cid)]]]], dtype="u1"), .12

        with (patch("tools.build_wander_bank.decode_mp4_exact_25fps", side_effect=decode),
              patch("tools.build_wander_bank._encode_anchor",
                    side_effect=lambda _, rgb: ("BF16", [128, 5, 16, 16], rgb)) as encode,
              patch("tools.build_wander_bank.native_clip", return_value=("BF16", [128, 5, 16, 16], b"clip")) as native):
            tensors, meta = build_visual_bank("portrait", "", (0, 0, 1, 1), None, videos, glitter_url="local")
        self.encoded = [call.args[1].ravel().tolist() for call in native.call_args_list]
        return tensors, meta, encode.call_count

    def test_shared_home_is_not_an_idle_midpoint(self):
        tensors, meta, calls = self.compile([
            dict(id="a", mood="warm", bookended=True, isBaseIdle=True),
            dict(id="b", mood="curious", bookended=True),
            dict(id="c", mood="wave", bookended=True, oneShot=True),
        ])
        self.assertEqual(calls, 1)
        for mood in ("warm", "curious", "neutral"):
            self.assertEqual(tensors[f"anchor.{mood}"][2], b"a")
            self.assertEqual(tensors[f"color.{mood}"][2], b"a")
        self.assertNotIn("anchor.wave", tensors)
        self.assertEqual([c["anchor_mood"] for c in meta], ["neutral"] * 3)
        self.assertEqual(tensors["clip.c"][2], b"clip")
        self.assertEqual(self.encoded, [[97, 250, 97], [97, 250, 98], [97, 250, 99]])

    def test_no_replacement_on_an_unbookended_take(self):
        self.compile([dict(id="a", mood="warm", bookended=True),
                      dict(id="z", mood="legacy", bookended=False)])
        self.assertEqual(self.encoded[-1], [122, 250, 122])

    def test_named_bookend_does_not_define_the_shared_home(self):
        tensors, meta, calls = self.compile([
            dict(id="a", mood="bright", bookended=True, anchorMood="bright"),
            dict(id="b", mood="calm", bookended=True),
        ])
        self.assertEqual(calls, 2)
        self.assertEqual(tensors["anchor.bright"][2], b"a")
        self.assertEqual(meta[0]["anchor_mood"], "bright")
        self.assertEqual(self.encoded, [[97, 250, 97], [98, 250, 98]])
        self.assertEqual(tensors["color.calm"][2], b"b")
        self.assertEqual(tensors["anchor.neutral"][2], b"b")
        with self.assertRaisesRegex(ValueError, "Conflicting home"):
            self.compile([dict(id="a", mood="bright", bookended=True, anchor_mood="bright"),
                          dict(id="b", mood="bright", bookended=True)])
        with self.assertRaisesRegex(ValueError, "separate anchor"):
            clip_metadata(dict(id="c", mood="calm", anchor_mood="other", bookended=True))
