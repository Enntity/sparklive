# SPDX-License-Identifier: Apache-2.0
"""Optional CPU models. No torch, CUDA, network or file writes on the call path."""
from collections import deque
import io
import json
from pathlib import Path
import re
import wave

import numpy as np


def session(path, threads=1):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = threads
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-7:
        raise ValueError("invalid embedding")
    return v / norm


def samples(wav):
    with wave.open(io.BytesIO(wav), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError("expected mono 16 kHz signed PCM16")
        f.setpos(max(0, f.getnframes() - 64000))
        x = np.frombuffer(f.readframes(64000), dtype="<i2")
    nz = np.flatnonzero(x)
    return x[nz[0]:nz[-1]+1] if len(nz) else x[:0]


class Verifier:
    """CAMPPlus speaker embeddings, with an optional fixed reference gallery."""
    def __init__(self, root, gallery=None, *, conversation=True):
        import kaldi_native_fbank as kn
        self.model = session(Path(root) / "voice.onnx", 2)
        self.opts = kn.FbankOptions()
        self.opts.frame_opts.samp_freq = 16000
        self.opts.mel_opts.num_bins = 80
        self.opts.frame_opts.dither = 0
        self.fixed_gallery = bool(gallery) or not conversation
        self.refs = {}
        if gallery:
            data = json.loads(Path(gallery).read_text())
            if data.get("version") != 1 or len(data["voices"]) > 32:
                raise ValueError("incompatible gallery")
            for name, ref in data["voices"].items():
                v = np.asarray(ref, dtype=np.float32)
                if not re.fullmatch("[A-Za-z]{1,24}", name) or v.shape != (192,):
                    raise ValueError("invalid gallery entry")
                self.refs[name] = unit(v)

    def vector(self, x):
        import kaldi_native_fbank as kn
        f = kn.OnlineFbank(self.opts)
        f.accept_waveform(16000, x.astype(np.float32) / 32768)
        f.input_finished()
        z = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)])
        return unit(self.model.run(None, {"x": (z - z.mean(0))[None]})[0][0])

    def read(self, wav, raw=False):
        x = np.frombuffer(wav, dtype="<i2") if raw else samples(wav)
        if len(x) < 16000 or np.max(np.abs(x.astype(np.int32))) < 150:
            return None
        # Preserve the enrolled gallery's extraction recipe. For the
        # conversation matcher, use a single longer, speech-centred window.
        if self.fixed_gallery:
            return self.vector(x[-40000:])
        x = x[-128000:]
        level = np.abs(x.astype(np.int32))
        active = np.flatnonzero(level > .049 * level.max())
        if not active.size:
            return None
        x = x[max(0, active[0]-1000):active[-1]+1000]
        return self.vector(x[-64000:]) if len(x) >= 16000 else None


class Listener:
    """One 10 ms causal step per model, bounded to the latest four seconds."""
    def __init__(self, root):
        self.models = []
        for name in ("laugh", "emotion"):
            path = Path(root) / (name + ".onnx")
            if not path.is_file():
                continue
            model = session(path)
            if name == "emotion":
                with np.load(Path(root) / "iso-model.npz", allow_pickle=False) as f:
                    self.head = dict(f)
            self.models.append((name, model, [k.name for k in model.get_inputs()]))
        self.serial = None

    def run(self, chunk, serial):
        if serial != self.serial:
            self.states = {name: [np.zeros(i.shape, np.float32) for i in model.get_inputs()[1:]]
                           for name, model, _ in self.models}
            self.pool = deque(maxlen=400)
            self.serial = serial
        blocks = (np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768).reshape(-1, 1, 160)
        laugh = 0.
        for name, model, keys in self.models:
            for block in blocks:
                out, *states = model.run(None, dict(zip(keys, [block, *self.states[name]])))
                self.states[name] = states
                if name == "laugh":
                    laugh = max(laugh, float(out[0, 0]))
                else:
                    self.pool.append(states[-2][0])
        if len(self.pool) < 60:
            return laugh, None
        h = np.stack(self.pool)
        x = np.concatenate([h.mean(0), h.std(0)])
        a = self.head
        return laugh, a["w"] @ unit(((x - a["mu"]) / a["scale"]).clip(-5, 5))
