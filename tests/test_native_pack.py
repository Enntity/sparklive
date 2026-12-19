# SPDX-License-Identifier: Apache-2.0
"""Native clip imports work without PyTorch and preserve causal windows."""
import base64
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from tools.build_wander_bank import native_clip


class NativeClipImport(unittest.TestCase):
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
