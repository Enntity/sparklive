# SPDX-License-Identifier: Apache-2.0
"""Single-flight CPU observations from existing camera samples. No frame retention."""
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from .acoustic_context import unit


class Face:
    def __init__(self, root):
        import cv2
        root = Path(root)
        self.detector = cv2.FaceDetectorYN.create(str(root / "face_detection_yunet_2023mar.onnx"),
                                                   "", (320, 320), .72, .3, 32)
        self.encoder = cv2.FaceRecognizerSF.create(str(root / "face_recognition_sface_2021dec.onnx"), "")

    def read(self, jpeg):
        import cv2
        try:
            with Image.open(io.BytesIO(base64.b64decode(jpeg, validate=True)), formats=["JPEG"]) as im:
                if im.width * im.height > 4096 * 2160 or min(im.size) < 80:
                    return
                im.thumbnail((480, 480))
                frame = np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])
            self.detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = self.detector.detect(frame)
            if faces is None or len(faces) != 1:
                return
            f = faces[0]
            if not np.isfinite(f).all() or min(f[2:4]) < 42 or f[-1] < (.90 if min(f[2:4]) < 56 else .88):
                return
            crop = self.encoder.alignCrop(frame, f)
            return unit(self.encoder.feature(crop).reshape(-1).copy())
        except (ValueError, OSError, Image.DecompressionBombError, cv2.error):
            return
