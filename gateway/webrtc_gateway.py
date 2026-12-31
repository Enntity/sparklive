#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Low-latency, stutter-free media gateway for SparkLive.

100% of neural inference (Drama 3 NVFP4, Fish DAC TRT, FlashHead 1.3B NVFP4/BF16,
Wav2Vec2 TRT, Causal LTX-VAE TRT, Bookended Wander Banks, and Director) runs
inside the native Glitter C++/CUDA Sparkles binary (`glitter serve-avatar` on :8791).

Key real-time hardening:
- Bound idle buffering before speech so the motion input to FlashHead stays
  in presentation order through the first spoken frame.
- Off-loop ThreadPoolExecutor JPEG pre-encoding so the 25 fps broadcast clock
  does ZERO blocking CPU work and never stalls behind HTTP proxy requests.
- Atomic paired A/V binary frames (`0x03` `[seq:u32][flags:u8][pcm_len:u32][pcm44][jpeg]`)
  for native Apple clients (`?paired=1`) guaranteeing 1:1 sample-locked playout
  with TCP_NODELAY, alongside backwards-compatible `0x01`/`0x02` for browsers.
- Optional GPL-free mode (`SPARKLIVE_ENABLE_WEBRTC=0` skips importing PyAV/libx264).
"""
import argparse
import asyncio
import base64
import contextlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import fractions
import hashlib
import itertools
import mimetypes
import re
import secrets
import io
import json
import math
import os
from pathlib import Path
import socket
import ssl
import struct
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

# Each WebRTC encoder has its own worker pool. Do not let the two BLAS
# libraries imported by NumPy and OpenCV spin up a machine-sized team
# in the middle of a call for a small motion solve.
if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "2")

import aiohttp
from aiohttp import web
import numpy as np
from PIL import Image, ImageOps


def _even_pictures(encoder: type) -> None:
    """Keep every picture near the size of the others: none over 80 ms' worth of the bitrate, and a whole
    one only when the browser asks. After one large picture a browser holds all that follow back by up to
    a quarter of a second, to be ready for the next, and the voice with them.

    The CPU encodes, and quickly: beside her voice and her face, x264's own choice can take longer over a
    picture than it is shown for. The chip's encoder is quicker, but it starts over for every new bitrate
    and waits for the rest of the chip's work to do so: once for over four seconds, with the picture frozen.

    Each picture is written in the colours of HD video and says so. A browser takes one of this size to be
    in them, and one that was not had bluer hair and a more orange skin than her portrait."""
    from av.video.reformatter import ColorRange, Colorspace

    def limit(codec, rate):
        codec.bit_rate = codec.max_bit_rate = rate
        codec.rc_buffer_size = rate * 80 // 1000

    def codec(self):
        codec = self.__dict__.get("codec")
        if codec is not None and not codec.is_open:  # aiortc is still setting it up
            limit(codec, codec.bit_rate or 0)
            codec.gop_size = 1 << 30
            codec.colorspace, codec.color_range = Colorspace.ITU709, ColorRange.MPEG
            codec.color_primaries = codec.color_trc = 1  # BT.709
            codec.thread_count = 2  # a picture waits for the slowest, and an idle VM can take 700 ms to wake one
            codec.options = {**codec.options, "preset": "veryfast"}
        return codec

    encode_frame = encoder._encode_frame

    def encode(self, frame, force_keyframe, **bitrate):  # aiortc 1.18 hands the bitrate over, before that the encoder had it
        frame = frame.reformat(format="yuv420p", dst_colorspace=Colorspace.ITU709, dst_color_range=ColorRange.MPEG)
        codec = self.__dict__.get("codec")
        if codec is not None and codec.is_open:  # aiortc would open another, which sends a whole picture
            limit(codec, bitrate.get("target_bitrate") or self.target_bitrate)
        return encode_frame(self, frame, force_keyframe=force_keyframe, **bitrate)

    encoder.codec = property(codec, lambda self, codec: self.__dict__.update(codec=codec))
    encoder._encode_frame = encode


ENABLE_WEBRTC = os.environ.get("SPARKLIVE_ENABLE_WEBRTC", "1") != "0"
if ENABLE_WEBRTC:
    try:
        import av
        from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        from aiortc import rtcrtpreceiver as aiortc_rtcrtpreceiver, rtcrtpsender as aiortc_rtcrtpsender
        from aiortc.codecs import get_capabilities, h264 as aiortc_h264, vpx as aiortc_vpx

        aiortc_vpx.DEFAULT_BITRATE = 4_000_000
        aiortc_vpx.MIN_BITRATE = 2_000_000
        aiortc_vpx.MAX_BITRATE = 8_000_000
        aiortc_h264.DEFAULT_BITRATE = 4_000_000
        aiortc_h264.MIN_BITRATE = 2_000_000
        aiortc_h264.MAX_BITRATE = 4_000_000 if os.getenv("SPARKLIVE_GLITTER_SCALE", "2") == "2" else 8_000_000
        _even_pictures(aiortc_h264.H264Encoder)
    except Exception:
        ENABLE_WEBRTC = False

def _select_media_clock():
    """Pace samples independently of clock correction in the host or VM."""
    # WSL can slew CLOCK_MONOTONIC alongside wall time by >1%. A 40 ms
    # sample block still takes 40 ms on the listener's device. Measure
    # stream deadlines in raw time, leaving application timers unchanged.
    if hasattr(time, "CLOCK_MONOTONIC_RAW"):
        clock_id = time.CLOCK_MONOTONIC_RAW
        try:
            time.clock_gettime(clock_id)
        except (OSError, ValueError):
            pass
        else:
            return lambda: time.clock_gettime(clock_id)
    return time.monotonic


_media_time = _select_media_clock()


def _stamp_packets_evenly(sender_module) -> None:
    """Stamp each packet with the clock its pictures are paced by. The system's own time can run fast or
    slow by a hundredth in a VM. A browser takes that for a line filling up, asks for ever less, and has
    the smallest picture quality for the rest of the call."""
    clock = sender_module.clock
    ntp, started = clock.current_ntp_time(), _media_time()
    sender_module.clock = SimpleNamespace(
        current_datetime=clock.current_datetime,
        current_ntp_time=lambda: ntp + round((_media_time() - started) * (1 << 32)))


if ENABLE_WEBRTC:
    _stamp_packets_evenly(aiortc_rtcrtpsender)


def _answer_in_real_time(receiver) -> None:
    """A browser learns the round trip from how long its report was held here. A slewing clock misstates
    that by up to 300 ms, and once a few packets were sent again the browser waits that much longer for
    every picture, and for the voice."""
    if getattr(receiver, "time", None) is time and _media_time is not time.monotonic:
        receiver.time = SimpleNamespace(**{**vars(time), "monotonic": _media_time})


class PromptSound:
    """The caller's packets in their order, each as soon as it is there. Nobody plays them, so nothing is gained by
    holding some back: aiortc keeps four, 80 ms of every answer, and after a lost one waits for sixteen."""

    WAITS_FOR = 3  # that many later ones, then a missing packet counts as lost

    def __init__(self) -> None:
        self._next, self._kept = None, {}

    def add(self, packet, **_) -> tuple[bool, list]:
        def ahead(number: int) -> int:
            return (number - self._next + 0x8000) % 0x10000 - 0x8000

        if self._next is None or ahead(packet.sequence_number) < -100:  # the first, or the browser started over
            self._next, self._kept = packet.sequence_number, {}
        if ahead(packet.sequence_number) >= 0:
            self._kept[packet.sequence_number] = packet
        out = []
        while self._kept and (self._next in self._kept or len(self._kept) > self.WAITS_FOR):
            self._next = min(self._kept, key=ahead)
            sound = self._kept.pop(self._next)
            self._next = (self._next + 1) % 0x10000
            out.append(SimpleNamespace(data=sound._data, timestamp=sound.timestamp))
        return False, out


def _hear_at_once(receiver) -> None:
    stock = receiver.JitterBuffer
    receiver.JitterBuffer = lambda **kw: stock(**kw) if kw.get("is_video") else PromptSound()


if ENABLE_WEBRTC:
    _answer_in_real_time(aiortc_rtcrtpreceiver)
    _hear_at_once(aiortc_rtcrtpreceiver)

VIDEO_FPS = 25
VIDEO_W = 512
VIDEO_H = 512
CHUNK_FRAMES = 24
FRAME_BYTES = VIDEO_W * VIDEO_H * 3
OPUS_SR = 48000
OPUS_SAMPLES_PER_PKT = 960  # 20 ms @ 48 kHz
SRC_SR = 44100
PCM44_SAMPLES_PER_FRAME = 1764  # 40 ms @ 44.1 kHz (exact 1:1 with 25 fps)
IDLE_TARGET_FRAMES = 10  # 400 ms smooth idle cover (FlashHead VAE is ~107 ms; keeps speech onset crisp!)
SPEECH_RUNWAY_FRAMES = 24  # a first block has taken 970 ms to arrive behind other work
CUT_OFF_FRAMES = 10  # muted motion that covers the render of an interrupted speaker's return
IDLE_REFILL_LOW_WATER = 8  # 320 ms cushion covers Speech Chunk 0 (~260 ms staged) with 0 freezes and cuts ~400 ms onset lag!
# With several avatars on one engine a shorter one leaves the others room to think: 28 is still a block and a bit.
SPEAK_TARGET_FRAMES = max(24, min(88, int(os.environ.get("SPARKLIVE_SPEAK_AHEAD") or 44)))  # 1.76 s speech cushion lets Glitter grant 240 ms FG Inkling bursts while keeping >= 32f (1.28 s) floor ahead of long Segment 2 prefills!
FIRST_BATCH_FRAMES = 3  # Encode & push first 3 frames (~6 ms) before the remaining frames!
PAIRED_AHEAD_FRAMES = 5  # Bound delivery to 200 ms of already rendered speech.
WS_CLIENT_QUEUE_MAX = 128  # 5.12 s per-client write buffer; prevents drops across concurrent dual-seat streams
WS_SEND_TIMEOUT_SECS = 12.0
UNREACHABLE_PREFIXES = ("10.100.", "172.17.", "172.18.", "172.19.")


_SILENCE = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
PLACE_FULL_SPEED_PICTURES = 64  # one took 2950 ms to paint 32 while she spoke
SLOWS_OVER_PICTURES = 5  # her last ones, while nothing follows them yet
DREAM_FADE_MS = 1100  # into a scene, from one to another, and home again
SCENE_WAITS = 3  # a scene whose first picture carried no mark is taken as shown after so many looks


@dataclass(slots=True)
class PreparedFrame:
    rgb: np.ndarray | None
    jpeg: bytes
    pcm44: bytes  # empty when silent
    pcm48_pkts: tuple[np.ndarray, np.ndarray]
    is_speaking: bool
    transition_ms: int = 0
    clear_overlay_on_show: bool = False
    new_scene: bool = False  # the first of a dream, or of the way back from one
    block: int = 0  # of the engine's, when it speaks
    block_voice: bytes = b""  # on the first pair of a block: all it says

    @property
    def picture(self) -> tuple:
        return self.rgb, self.jpeg, self.transition_ms, self.clear_overlay_on_show, self.new_scene

    @picture.setter
    def picture(self, picture: tuple) -> None:
        self.rgb, self.jpeg, self.transition_ms, self.clear_overlay_on_show, self.new_scene = picture


@dataclass(slots=True)
class WsClient:
    ws: web.WebSocketResponse
    pcm_rate: int
    paired: bool
    send_q: asyncio.Queue
    writer_task: asyncio.Task | None = None
    ahead: bool = False
    voice_ahead: bool = False  # takes the voice of a block before its pictures

    def enqueue(self, is_bytes: bool, payload: bytes | str) -> None:
        if self.ws.closed:
            return
        if self.send_q.full():
            # Never evict JSON control packets (e.g. stream.flush) or 0x04 early-voice blocks
            # (dropping a 0.96s early-voice block clips words and desyncs paired 0x03 video).
            q = getattr(self.send_q, "_queue", None)
            dropped = False
            if q is not None:
                for drop_speaking in (False, True):
                    for idx, (b, p) in enumerate(q):
                        if b and len(p) >= 6 and p[0] == 0x03 and (bool(p[5] & 1) == drop_speaking):
                            del q[idx]
                            dropped = True
                            break
                    if dropped:
                        break
            if not dropped:
                # If only control / 0x04 packets remain and incoming is a 0x03 video frame, drop incoming.
                if is_bytes and len(payload) >= 1 and payload[0] == 0x03:
                    return
                try:
                    self.send_q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
        try:
            self.send_q.put_nowait((is_bytes, payload))
        except asyncio.QueueFull:
            pass


def resample_i16_44k_to_48k(pcm_44k: np.ndarray) -> np.ndarray:
    if pcm_44k.size == 0:
        return np.zeros(0, dtype=np.int16)
    n_out = int(round(pcm_44k.size * OPUS_SR / SRC_SR))
    x_old = np.linspace(0.0, 1.0, pcm_44k.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    y = np.interp(x_new, x_old, pcm_44k.astype(np.float32))
    return np.clip(np.rint(y), -32768, 32767).astype(np.int16)


def encode_jpeg_rgb(arr: np.ndarray, quality: int = 88, subsampling: int = 2) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


def decode_overlay_image(raw_bytes: bytes, fit: str = "contain", side: int = VIDEO_W) -> tuple[np.ndarray, bytes]:
    """Decode PNG/JPEG/WebP bytes to a square RGB array + pre-encoded crisp 4:4:4 JPEG."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = _fit_pil_frame(ImageOps.exif_transpose(img), fit, side)
    return rgb, encode_jpeg_rgb(rgb, quality=93, subsampling=0)


def _fit_pil_frame(img: Image.Image, fit: str = "cover", side: int = VIDEO_W) -> np.ndarray:
    img, square = img.convert("RGB"), (side, side)
    if img.size != square:
        img = (ImageOps.fit(img, square, method=Image.Resampling.LANCZOS) if fit == "cover" else
               ImageOps.pad(img, square, method=Image.Resampling.LANCZOS, color=(13, 15, 20)))
    return np.asarray(img, dtype=np.uint8).copy()


def _at_level(pcm44: bytes, pkts48: tuple[np.ndarray, np.ndarray], start: float, end: float):
    """One tick of sound, from one level to another without a click."""
    def scaled(samples):
        return (samples * np.linspace(start, end, len(samples), dtype=np.float32)).astype("<i2")
    return scaled(np.frombuffer(pcm44, "<i2")).tobytes(), tuple(np.split(scaled(np.concatenate(pkts48)), 2))


def _match_raster(rgb: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Only fit an overlay or cross-resolution transition, never ordinary frames."""
    if rgb.shape == target.shape:
        return rgb
    return np.asarray(Image.fromarray(rgb).resize(
        (target.shape[1], target.shape[0]), Image.Resampling.BILINEAR
    ), dtype=np.uint8)


def drift(old: np.ndarray, new: np.ndarray, t: float) -> np.ndarray:
    """One picture turning into the next the way dreams begin and end: the old one ripples out of focus into a glow, in
    which the colours change over, and the new one comes into focus from there. Two sharp ones on top of each other
    would show two faces."""
    here, sharp = (old, 1.0 - 2.0 * t) if t < 0.5 else (new, 2.0 * t - 1.0)
    if sharp > 0.99:
        return here
    here, (h, w) = Image.fromarray(here), old.shape[:2]
    sizes = (w // 40, h // 40), Image.Resampling.BOX
    a, b = (Image.fromarray(p).resize(*sizes) for p in (old, new))
    glow = Image.blend(a, b, t * t * (3.0 - 2.0 * t)).point(lambda v: min(255, int(v * 1.08) + 6))
    soft = Image.blend(glow.resize((w, h), Image.Resampling.BICUBIC), here, sharp * sharp * (3.0 - 2.0 * sharp))
    pixels = np.asarray(soft.convert("RGBX")).view(np.uint32)[..., 0]
    sway = np.rint(0.014 * w * (1.0 - sharp) * np.sin(2 * np.pi * (2.5 * np.arange(h) / h + t))).astype(np.intp)
    columns = np.clip(np.arange(w) + sway[:, None], 0, w - 1)
    return np.take_along_axis(pixels, columns, 1)[..., None].view(np.uint8)[..., :3].copy()


def change_over(old: np.ndarray, new: np.ndarray | None, jpg: bytes, t: float, drifts: bool) -> tuple[np.ndarray, bytes]:
    """The picture this far from the old one to the new, which may only be there as a JPEG."""
    if new is None:
        new = _decode_jpeg_to_rgb(jpg)
    old = _match_raster(old, new)
    rgb = drift(old, new, t) if drifts else np.asarray(
        Image.blend(Image.fromarray(old), Image.fromarray(new), t * t * (3.0 - 2.0 * t)))
    return rgb, encode_jpeg_rgb(rgb, quality=88, subsampling=2)


def _decode_jpeg_to_rgb(jpg: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpg)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def decode_overlay_video(
    raw_bytes: bytes,
    fit: str = "cover",
    target_fps: int = VIDEO_FPS,
    include_audio: bool = True,
    max_frames: int = 1500,
    side: int = VIDEO_W,
) -> dict:
    """Decode MP4/WebM/MOV bytes into 25 fps square JPEGs + optional 44.1k/48k PCM per frame.

    Stores compact JPEGs (~25-40 KB/frame) instead of uncompressed RGB arrays so even 30-60 s
    in-call videos use < 50 MB RAM while playing at exact 25.0 fps over WS & WebRTC.
    """
    import av as _av

    frames_jpeg: list[bytes] = []
    pcm44_chunks: list[np.ndarray] = []

    with _av.open(io.BytesIO(raw_bytes)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            raise ValueError("Video file contains no video stream")
        vstream = v_streams[0]
        vstream.thread_type = "AUTO"
        tb = float(vstream.time_base) if vstream.time_base else (1.0 / float(target_fps))
        avg_fps = float(vstream.average_rate) if vstream.average_rate else float(target_fps)
        if avg_fps <= 0.1 or avg_fps > 240.0:
            avg_fps = float(target_fps)

        first_pts_s: float | None = None
        raw_jpegs_with_t: list[tuple[float, bytes]] = []
        frame_counter = 0
        for frame in container.decode(video=0):
            if frame.pts is not None:
                ts = float(frame.pts) * tb
            else:
                ts = frame_counter / avg_fps
            if first_pts_s is None:
                first_pts_s = ts
            rel_t = max(0.0, ts - first_pts_s)
            pil_img = frame.to_image()
            rgb = _fit_pil_frame(pil_img, fit, side)
            raw_jpegs_with_t.append((rel_t, encode_jpeg_rgb(rgb, quality=91, subsampling=0)))
            frame_counter += 1
            if rel_t >= (max_frames / float(target_fps)) + 0.5 or len(raw_jpegs_with_t) >= max_frames * 3:
                break

        if not raw_jpegs_with_t:
            raise ValueError("Video stream produced zero decodable frames")

        # Resample timeline cleanly onto exact target_fps (25 Hz) grid
        last_t = raw_jpegs_with_t[-1][0]
        est_dur = max(last_t + (1.0 / avg_fps), len(raw_jpegs_with_t) / avg_fps)
        n_out = max(1, min(max_frames, int(round(est_dur * target_fps))))
        src_idx = 0
        n_src = len(raw_jpegs_with_t)
        for out_i in range(n_out):
            t_out = out_i / float(target_fps)
            while src_idx + 1 < n_src and raw_jpegs_with_t[src_idx + 1][0] <= t_out + 1e-6:
                src_idx += 1
            frames_jpeg.append(raw_jpegs_with_t[src_idx][1])

        if include_audio and any(s.type == "audio" for s in container.streams):
            try:
                container.seek(0)
                resampler = _av.AudioResampler(format="s16", layout="mono", rate=SRC_SR)
                for aframe in container.decode(audio=0):
                    out_frames = resampler.resample(aframe)
                    if not isinstance(out_frames, list):
                        out_frames = [out_frames] if out_frames is not None else []
                    for of in out_frames:
                        arr = of.to_ndarray()
                        if arr.ndim > 1:
                            arr = arr.reshape(-1)
                        pcm44_chunks.append(arr.astype(np.int16, copy=False))
                # Flush resampler
                flushed = resampler.resample(None)
                if not isinstance(flushed, list):
                    flushed = [flushed] if flushed is not None else []
                for of in flushed:
                    arr = of.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr.reshape(-1)
                    pcm44_chunks.append(arr.astype(np.int16, copy=False))
            except Exception:
                pcm44_chunks = []

    n_frames = len(frames_jpeg)
    pcm44_frames: list[bytes] | None = None
    pcm48_frames: list[tuple[np.ndarray, np.ndarray]] | None = None
    has_audio = False
    if pcm44_chunks:
        full44 = np.concatenate(pcm44_chunks)
        if full44.size > 0 and np.any(full44):
            has_audio = True
            total_needed = n_frames * PCM44_SAMPLES_PER_FRAME
            if full44.size < total_needed:
                full44 = np.pad(full44, (0, total_needed - full44.size), mode="constant")
            else:
                full44 = full44[:total_needed]
            full48 = resample_i16_44k_to_48k(full44)
            zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
            pcm44_frames = []
            pcm48_frames = []
            for i in range(n_frames):
                s44 = i * PCM44_SAMPLES_PER_FRAME
                pcm44_frames.append(full44[s44 : s44 + PCM44_SAMPLES_PER_FRAME].tobytes())
                s48 = i * (2 * OPUS_SAMPLES_PER_PKT)
                p0 = full48[s48 : s48 + OPUS_SAMPLES_PER_PKT]
                p1 = full48[s48 + OPUS_SAMPLES_PER_PKT : s48 + 2 * OPUS_SAMPLES_PER_PKT]
                if p0.size < OPUS_SAMPLES_PER_PKT:
                    p0 = np.pad(p0, (0, OPUS_SAMPLES_PER_PKT - p0.size)) if p0.size else zero48
                if p1.size < OPUS_SAMPLES_PER_PKT:
                    p1 = np.pad(p1, (0, OPUS_SAMPLES_PER_PKT - p1.size)) if p1.size else zero48
                pcm48_frames.append((p0.copy(), p1.copy()))

    return {
        "frames_jpeg": frames_jpeg,
        "pcm44_frames": pcm44_frames,
        "pcm48_frames": pcm48_frames,
        "has_audio": has_audio,
        "frames": n_frames,
        "duration_s": round(n_frames / float(target_fps), 3),
    }


def _mix_pcm16_bytes(a: bytes, b: bytes) -> bytes:
    if not a:
        return b
    if not b:
        return a
    aa = np.frombuffer(a, dtype=np.int16).astype(np.int32)
    bb = np.frombuffer(b, dtype=np.int16).astype(np.int32)
    n = max(aa.size, bb.size)
    out = np.zeros(n, dtype=np.int32)
    out[: aa.size] += aa
    out[: bb.size] += bb
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def _mix_pcm16_arr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or not np.any(a):
        return b
    if b.size == 0 or not np.any(b):
        return a
    return np.clip(a.astype(np.int32) + b.astype(np.int32), -32768, 32767).astype(np.int16)


def _pace_video_bursts(sender):
    """Break up large back-to-back video packet trains on one peer.

    A large H.264 picture can fill a receiver socket in a single event-loop
    iteration. Space fragments within a bounded part of the 40 ms frame
    interval. Audio, RTCP and the first packet pass immediately.
    No sender queue, encoder change or retiming of RTP. Older aiortc builds
    without these hooks keep their normal transport.
    """
    transport = getattr(sender, "transport", None)
    send = getattr(transport, "_send_rtp", None)
    ssrc = getattr(sender, "_ssrc", None)
    if not callable(send) or not isinstance(ssrc, int):
        return
    last_stamp = None
    count = 0
    started = 0.

    async def paced(data):
        nonlocal last_stamp, count, started
        if (len(data) >= 12 and not 192 <= data[1] <= 223
                and int.from_bytes(data[8:12], "big") == ssrc):
            stamp = data[4:8]
            if stamp != last_stamp:
                last_stamp, count, started = stamp, 0, _media_time()
            if count and _media_time() - started < .023:
                await asyncio.sleep(.001)
            count += 1
        return await send(data)

    transport._send_rtp = paced


async def _keep_time(track, rate: int, step: int) -> None:
    """Wait for the next frame's moment. After a stall it carries the time it is sent. As one that
    was due earlier, it would have the browser hold back all that follow, and the voice with them."""
    late = _media_time() - track._t0 - track._pts / rate
    if late < 0:
        await asyncio.sleep(-late)
    elif late > .08:
        track._pts += round(late * rate / step) * step


async def _wait_for_pair(queue) -> None:
    """The hub's clock can be a few ms behind a track's. A packet that late is not heard, silence within a word is."""
    for _ in range(4):
        if queue:
            return
        await asyncio.sleep(.005)


def _pair_report_clocks(video_sender, audio_sender):
    """Use one sample clock for both WebRTC sender reports on a slewing VM.

    RTP advances with the raw media clock. Sampling wall time anew for each
    RTCP report can disagree by hundreds of ms across the two tracks. Keep
    this adapter local to the peer, leaving system time and other users of
    aiortc unchanged. Versions without the sender hook retain stock RTCP.
    """
    if _media_time is time.monotonic:
        return
    from aiortc.clock import current_ntp_time
    if not all(callable(getattr(s, "_send_rtcp", None)) and hasattr(s, "_RTCRtpSender__lsr")
               for s in (video_sender, audio_sender)):
        return
    ntp = current_ntp_time()
    started = _media_time()
    def bind(sender, rate):
        original = sender._send_rtcp
        origin = None

        async def send(packets):
            nonlocal origin
            for packet in packets:
                info = getattr(packet, "sender_info", None)
                if info is None:
                    continue
                elapsed = _media_time() - started
                ticks = round(elapsed * rate)
                # aiortc extrapolates from the last encode completion. Only
                # sample that mapping once. Subsequent reports advance at the
                # actual RTP sample rate, even when a large keyframe takes
                # longer to compress.
                if origin is None:
                    origin = info.rtp_timestamp - ticks
                info.rtp_timestamp = (origin + ticks) & 0xffffffff
                info.ntp_timestamp = ntp + round(elapsed * (1 << 32))
                # Match the report ID echoed by the remote peer for RTT.
                sender._RTCRtpSender__lsr = (info.ntp_timestamp >> 16) & 0xffffffff
            return await original(packets)

        sender._send_rtcp = send

    bind(video_sender, 90_000)
    bind(audio_sender, OPUS_SR)


def _bound_av_skew(video: deque, audio: deque) -> None:
    """Bound sender backlog in either direction to one presentation tick.

    A slow video encoder can leave several old frames queued even after it
    recovers to 25 fps. Each image spans two Opus packets. Keep the newest
    complete pair and allow the two track clocks to straddle a tick.
    """
    while len(audio) > 2 * len(video) + 2:
        audio.popleft()
    while 2 * len(video) > len(audio) + 2:
        video.popleft()


def prepare_frame_slice(
    frames_rgb: np.ndarray | None,
    p44: np.ndarray,
    p48_all: np.ndarray,
    start_idx: int,
    end_idx: int,
    is_speaking: bool,
    need_jpeg: bool,
    need_webrtc: bool,
    keep_rgb_until: int = 0,
) -> list[PreparedFrame]:
    """Runs in ThreadPoolExecutor — never blocks the asyncio broadcast clock!"""
    zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
    out: list[PreparedFrame] = []
    for i in range(start_idx, end_idx):
        rgb_view = frames_rgb[i] if (frames_rgb is not None and i < len(frames_rgb)) else None
        jpg = encode_jpeg_rgb(rgb_view, quality=88, subsampling=2) if (need_jpeg and rgb_view is not None) else b""
        rgb = rgb_view.copy() if (rgb_view is not None and (need_webrtc or i < keep_rgb_until)) else None
        s44 = i * PCM44_SAMPLES_PER_FRAME
        seg44 = p44[s44 : s44 + PCM44_SAMPLES_PER_FRAME]
        if seg44.size < PCM44_SAMPLES_PER_FRAME:
            seg44 = np.pad(seg44, (0, PCM44_SAMPLES_PER_FRAME - seg44.size))
        # Always send exact 40 ms PCM while speaking (even across brief stops) to keep 1:1 A/V lock
        pcm44_bytes = seg44.tobytes() if (is_speaking and p44.size > 0) else (seg44.tobytes() if np.any(seg44) else b"")

        if p48_all.size > 0:
            s48a = (i * 2) * OPUS_SAMPLES_PER_PKT
            s48b = s48a + OPUS_SAMPLES_PER_PKT
            pkt_a = p48_all[s48a : s48a + OPUS_SAMPLES_PER_PKT]
            pkt_b = p48_all[s48b : s48b + OPUS_SAMPLES_PER_PKT]
            if pkt_a.size < OPUS_SAMPLES_PER_PKT:
                pkt_a = np.pad(pkt_a, (0, OPUS_SAMPLES_PER_PKT - pkt_a.size))
            if pkt_b.size < OPUS_SAMPLES_PER_PKT:
                pkt_b = np.pad(pkt_b, (0, OPUS_SAMPLES_PER_PKT - pkt_b.size))
            pkts48 = (pkt_a, pkt_b)
        else:
            pkts48 = (zero48, zero48)

        out.append(
            PreparedFrame(
                rgb=rgb if (need_webrtc or i < keep_rgb_until) else None,
                jpeg=jpg,
                pcm44=pcm44_bytes,
                pcm48_pkts=pkts48,
                is_speaking=is_speaking,
            )
        )
    return out


def filter_answer_sdp(sdp: str) -> str:
    """Drop unreachable RoCE/Docker ICE candidates so browsers hit Tailscale/LAN first."""
    lines = sdp.splitlines()
    kept_ipv4: list[tuple[str, str]] = []
    for line in lines:
        if line.startswith("a=candidate:"):
            parts = line.split()
            if len(parts) >= 6:
                ip, port = parts[4], parts[5]
                if ":" not in ip and not ip.startswith(UNREACHABLE_PREFIXES):
                    kept_ipv4.append((ip, port))
    if not kept_ipv4:
        return sdp
    primary = next((p for p in kept_ipv4 if p[0].startswith("100.")), None)
    if primary is None:
        primary = next((p for p in kept_ipv4 if p[0].startswith("192.168.")), kept_ipv4[0])
    pri_ip, pri_port = primary
    out: list[str] = []
    for line in lines:
        if line.startswith("a=candidate:"):
            parts = line.split()
            if len(parts) >= 6 and parts[4].startswith(UNREACHABLE_PREFIXES):
                continue
        elif line.startswith("c=IN IP4 "):
            ip = line.split()[-1]
            if ip.startswith(UNREACHABLE_PREFIXES):
                line = f"c=IN IP4 {pri_ip}"
        elif line.startswith(("m=video ", "m=audio ", "m=application ")):
            parts = line.split()
            if len(parts) >= 3 and parts[1].isdigit():
                parts[1] = pri_port
                line = " ".join(parts)
        out.append(line)
    return "\r\n".join(out) + "\r\n"


class GlitterMediaHub:
    """Pulls sample-locked SAL1 chunks from Glitter (`glitter serve-avatar` on :8791),
    pre-encodes JPEGs off the event loop, and broadcasts lockstep A/V frames at steady 25 fps."""

    def __init__(self, engine_url: str):
        from gateway.voice_first import VoiceFirst
        self.engine_url = engine_url.rstrip("/")
        self.atlas_url = self.engine_url  # backward-compatible attribute alias
        self.frame_q: deque[PreparedFrame] = deque(maxlen=240)
        self._in_place = False
        self._place_shown: np.ndarray | None = None
        self._place_step, self._place_speed = 0.0, 1.0
        self._still: np.ndarray | None = None  # the picture she is at, `_step` on her way to the next one
        self._step, self._speed = 0.0, 1.0
        self._behind = 0.0  # pictures she would have shown by now at full speed
        self._active_chunk_frames: int = CHUNK_FRAMES
        self._live_world_mode: bool = False
        self.voice_frames = 0
        self._scene_gen: int = 0
        self._engine_scene_gen: int = 0
        self._trans_from_rgb: np.ndarray | None = None
        self._trans_drifts = False
        self._trans_pending_cut: bool = False
        self._trans_pending_barge: bool = False
        self._barge_trans_ms: int = 160
        self._force_scene_pull: bool = False
        self._trans_start: float = 0.0
        self._trans_dur: float = 0.0
        self._drop_silent_on_next_speech: bool = False
        self._immediate_speech = os.environ.get("SPARKLIVE_IMMEDIATE_SPEECH", "1") == "1"
        # Cached FlashHead rests are cheap enough to pull through a draft.
        # Keep a render's worth of idle, so the engine's nine-frame motion
        # prefix is also the end of the idle shown to the caller.
        self._handoff_frames = max(0, min(48, int(os.environ.get("SPARKLIVE_HANDOFF_FRAMES") or "36")))
        # An explicit zero opts back into the old latency-first cut.
        self._keep_motion_window = self._handoff_frames > 0
        # FlashHead continues the actual sent history. Warping those frames
        # here makes the renderer and caller see different performances.
        self._legacy_handoff = os.environ.get("SPARKLIVE_LEGACY_HANDOFF") == "1"
        self._settle_corrections = 0
        self._motion_matches = 0
        self._onset_corrections = 0
        self._idle_trimmed = 0
        self._asks = 0  # blocks asked for
        self._joined = 0  # pictures the one on its way takes the place of, left out already
        self._idle_holds = 0
        self._last_broadcast_was_speaking: bool = False
        self._empty_after_speech = 0
        self.speech_gap_frames_total = self.voice_alone_frames_total = 0
        self._used_idle_pingpong: bool = False
        self._idle_loop_frames: list[PreparedFrame] = []
        self._idle_ping_idx: int = 0
        self._idle_ping_dir: int = -1
        self.last_rgb = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        self.last_jpeg = b""
        self.has_live_frame = False
        self.has_live_rgb = False
        self.last_frame_at = 0.0
        self.speaking_hint = False
        self._reserve_draft_frames = os.environ.get("SPARKLIVE_CONVERSATIONAL") == "1"
        self._draft_until = 0.0
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        self.frame_seq = 0
        self._barge_gen = 0
        self._finishing = 0  # pictures of a line cut short that still play, without the voice
        self._voice_held = False  # a line is not shown before its turn has come
        self._voice_first = VoiceFirst()
        self._voice_level = self._voice_goes_to = 1.0
        self._early = deque()  # (block, voice) to be sent as soon as its line is being heard
        self._sent_early = 0  # the newest block whose voice was sent before its pictures
        self._showing_block = 0  # newest speaking block currently being broadcast (caps early-voice lead)
        self._echo_fed_early = 0  # newest early-voice block already pushed into echo_guard
        self._unshown = 0  # frames the engine sent that an interruption threw away
        self.caller_talks = lambda: False  # the call says so
        self._tail_speaking = False
        self._flush_gen = 0
        self._speak_gen = 0
        self._pending_tail_frames = 0
        self._tail_task: asyncio.Task | None = None
        self._pending_async_scene = False
        self._scene_fade_owed = False  # a new scene's first block can be talked over before it shows
        self._changed: tuple[np.ndarray, bytes, float] | None = None  # the picture of a change on show, and how far it is
        self._drawing = 0
        self.pull_chunks_total = 0
        self._detail = os.getenv("SPARKLIVE_GLITTER_SCALE", "2") == "2"
        self.output_side = VIDEO_W
        self.detail_ms = self.detail_kernel_ms = self.detail_read_ms = 0.0
        self.detail_frames = self.detail_profiled_frames = 0
        self.telemetry: dict = {"ok": False, "state": "booting"}
        self.switches = 0  # avatars put on stage so far
        self._tel_wake = asyncio.Event()
        self._shown_scene = ""
        self._scene_waits = 0  # how often the engine was found in a scene that is not on the stage yet
        self.datachannels: set = set()
        self.pcs: set = set()
        self._peer_tasks: dict[object, set[asyncio.Task]] = {}
        self.video_subscribers: dict[int, deque[np.ndarray]] = {}
        self.audio_subscribers: dict[int, deque[np.ndarray]] = {}
        self._webrtc_av_pairs: dict[int, tuple[deque[np.ndarray], deque[np.ndarray]]] = {}
        self.ws_clients: dict[web.WebSocketResponse, WsClient] = {}
        self.echo_guard = None
        self._peer_seq = 0
        self._encode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sal-jpeg")
        self._pull_wake = asyncio.Event()
        self._broadcast_wake = asyncio.Event()
        self._http: aiohttp.ClientSession | None = None
        self._task: asyncio.Task | None = None
        self._tel_task: asyncio.Task | None = None
        self._clock_task: asyncio.Task | None = None
        self._voice_task: asyncio.Task | None = None
        self._overlay_rgb: np.ndarray | None = None
        self._overlay_jpeg: bytes = b""
        self._overlay_video_jpeg: list[bytes] | None = None
        self._overlay_video_pcm44: list[bytes] | None = None
        self._overlay_video_pcm48: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._overlay_video_idx: int = 0
        self._overlay_video_loop: bool = False
        self._overlay_video_has_audio: bool = False
        self._overlay_caption: str = ""
        self._overlay_revision = 0
        self._overlay_composited = False
        self._overlay_alpha: float = 0.0
        self._overlay_fade_from: float = 0.0
        self._overlay_fade_to: float = 0.0
        self._overlay_fade_start: float = 0.0
        self._overlay_fade_dur: float = 0.0
        self._overlay_auto_clear_at: float = 0.0
        self._overlay_auto_fade_dur: float = 0.45

    async def start(self):
        self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120.0))
        self._task = asyncio.create_task(self._pull_loop())
        self._clock_task = asyncio.create_task(self._broadcast_loop())
        self._tel_task = asyncio.create_task(self._telemetry_loop())
        self._voice_task = asyncio.create_task(self._voice_loop())

    async def stop(self):
        for t in (self._task, self._clock_task, self._tel_task, self._voice_task):
            if t:
                t.cancel()
        for c in list(self.ws_clients.values()):
            if c.writer_task:
                c.writer_task.cancel()
        await self.clear_viewers()
        if self._http:
            await self._http.close()
        self._encode_pool.shutdown(wait=False)

    def _start_peer_task(self, pc, worker, name: str) -> None:
        tasks = self._peer_tasks.get(pc)
        if tasks is None:  # A late track event after cleanup.
            return
        task = asyncio.create_task(worker(), name=name)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _stop_peer_tasks(self, pc) -> None:
        # A track can block in recv() forever if ICE never connects. The timeout
        # itself can initiate cleanup, so it must never cancel or await itself.
        tasks = self._peer_tasks.pop(pc, set())
        pending = [task for task in tasks if task is not asyncio.current_task()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def clear_viewers(self) -> None:
        await asyncio.gather(*(self._stop_peer_tasks(pc) for pc in list(self._peer_tasks)))
        await asyncio.gather(*(pc.close() for pc in list(self.pcs)), *(ws.close() for ws in list(self.ws_clients)),
                             return_exceptions=True)

    def has_active_viewers(self) -> bool:
        return bool(self.ws_clients) or bool(self.video_subscribers) or bool(self.audio_subscribers)

    def _speak_target_frames(self) -> int:
        # FlashHead renders 24f in ~0.27s (SPEAK_TARGET_FRAMES=44). Live LTX-2.5 renders 48-64f in
        # ~1.3-1.9s, so hold a full chunk+24 cushion so Chunk N+1 always lands before Chunk N drains!
        # World voiceover arrives in 32-frame slices from a 64-frame
        # render. Size the cushion for the full render, even when the
        # most recent header describes a smaller slice.
        if self._live_world_mode and self._active_chunk_frames <= 32:
            return max(SPEAK_TARGET_FRAMES, 64 + 24)
        if self._active_chunk_frames > 32:
            return max(SPEAK_TARGET_FRAMES, self._active_chunk_frames + 24)
        return SPEAK_TARGET_FRAMES

    def _idle_target_frames(self) -> int:
        # Continuous live LTX-2.5 Dreams (both Dream(self) and pure-T2V worlds) generate fresh
        # 56f (~2.24s) chunks in ~1.94s instead of replaying a static cached loop: hold a full
        # chunk+20 cushion (~3.0s) so idle AND speech onset never drain frame_q dry!
        if self._active_chunk_frames >= 32 and not self._live_world_mode:
            return max(IDLE_TARGET_FRAMES, self._active_chunk_frames + 20)
        return max(IDLE_TARGET_FRAMES, self._idle_low_water() + 2)

    def _idle_low_water(self) -> int:
        if self._live_world_mode:
            # A reply plays over the queued pictures, so holding more of them delays nothing. Its
            # voice can run on them while the next ones are rendered, which takes two seconds.
            return 120
        if self._active_chunk_frames >= 32:
            return max(IDLE_REFILL_LOW_WATER, self._active_chunk_frames + 4)
        if self._handoff_frames and self._active_chunk_frames == 24 and not self._live_world_mode:
            return self._handoff_frames
        # Cover the draft window plus the six-frame reserve. These are silent
        # pairs and can be dropped atomically once chunk zero is available.
        if self._reserve_draft_frames and self._immediate_speech:
            return 24
        return 18 if self._reserve_draft_frames else IDLE_REFILL_LOW_WATER

    def note_engine_chunk_frames(self, chunk_frames: int, *, live_world: bool | None = None) -> None:
        if 8 <= chunk_frames <= 96:
            self._active_chunk_frames = int(chunk_frames)
            if self._active_chunk_frames <= 24 and live_world is None:
                self._live_world_mode = False
        if live_world is not None:
            self._live_world_mode = bool(live_world)

    def _showing(self, pair: PreparedFrame) -> None:
        """Whoever has no direct connection gets JPEG alone. An RGB picture from before is not the one on screen then."""
        if pair.rgb is None and not pair.jpeg:
            return
        self.last_rgb = self.last_rgb if pair.rgb is None else pair.rgb
        self.last_jpeg = pair.jpeg or self.last_jpeg
        self.has_live_rgb, self.has_live_frame, self.last_frame_at = pair.rgb is not None, True, time.time()

    def _snapshot_current_rgb(self) -> np.ndarray | None:
        if self._changed is not None:
            return self._changed[0].copy()
        if self.has_live_rgb and self.last_rgb is not None:
            return self.last_rgb.copy()
        if self.last_jpeg:
            try:
                return _decode_jpeg_to_rgb(self.last_jpeg)
            except Exception:
                return None
        return None

    def _snapshot_displayed_rgb(self, now: float) -> np.ndarray | None:
        """Snapshot the exact currently displayed pixels (including any active image/video overlay)
        so a live scene transition dissolves directly from what the viewer actually sees right now."""
        base_rgb = self._snapshot_current_rgb()
        if not self._has_overlay_media():
            return base_rgb
        alpha = self._current_overlay_alpha(now)
        if alpha <= 0.005:
            return base_rgb
        ov_rgb: np.ndarray | None = None
        if self._overlay_video_jpeg:
            idx = min(self._overlay_video_idx, len(self._overlay_video_jpeg) - 1)
            try:
                ov_rgb = _decode_jpeg_to_rgb(self._overlay_video_jpeg[idx])
            except Exception:
                ov_rgb = None
        elif self._overlay_rgb is not None:
            ov_rgb = self._overlay_rgb
        if ov_rgb is None:
            return base_rgb
        if alpha >= 0.995 or base_rgb is None:
            return ov_rgb.copy()
        return (
            (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * _match_raster(ov_rgb, base_rgb).astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

    def _arm_frame_transition(self, frame: PreparedFrame, now_tick: float) -> None:
        """Start a frame-accurate smoothstep crossfade at the exact broadcast tick `frame` pops,
        dissolving directly from any active overlay photo/video or the previous live frame."""
        if frame.transition_ms <= 0:
            return
        if frame.new_scene:
            self._scene_waits = SCENE_WAITS
            self._tel_wake.set()
        if frame.clear_overlay_on_show and self._has_overlay_media():
            snap_rgb = self._snapshot_displayed_rgb(now_tick)
            self._reset_overlay_media()
        else:
            snap_rgb = self._snapshot_current_rgb()
        if snap_rgb is not None:
            self._trans_from_rgb = snap_rgb
            self._changed = snap_rgb, encode_jpeg_rgb(snap_rgb) if self.ws_clients else self.last_jpeg, -1.0
            self._trans_drifts = frame.new_scene
            self._trans_dur = max(0.08, min(1.5, float(frame.transition_ms) / 1000.0))
            self._trans_start = now_tick - (0.5 / VIDEO_FPS)

    def _draw_change(self, new: np.ndarray | None, jpg: bytes, t: float) -> None:
        """Draw a picture of the change beside the show, which sends the voice too and never waits for it: a thread can
        take a second to wake on a virtual machine. The newest one that is ready is shown."""
        old = self._trans_from_rgb

        def drawn(drawing: asyncio.Future) -> None:
            self._drawing -= 1
            if self._trans_from_rgb is old and t > self._changed[2] and not drawing.cancelled():
                self._changed = *drawing.result(), t

        if self._drawing < 3:
            self._drawing += 1
            asyncio.get_running_loop().run_in_executor(
                None, change_over, old, new, jpg, t, self._trans_drifts).add_done_callback(drawn)

    def note_async_scene_staging(self) -> None:
        """Keep `_pull_loop` awake while Glitter stages an async 202 Dream/World in the background."""
        self._pending_async_scene = True
        self._pull_wake.set()

    def begin_scene_transition(
        self,
        fade_ms: int = 320,
        *,
        live_world: bool | None = None,
        engine_scene_gen: int = 0,
    ) -> None:
        """Arm a zero-freeze full-frame crossfade onto a new live scene/world. Keep playing
        already-buffered frames while Chunk 0 of the new scene pulls in the background, then cut
        and smoothstep-crossfade the instant the new scene's first frames pop in `_broadcast_loop`!"""
        self._pending_async_scene = False
        if live_world is not None:
            self._live_world_mode = bool(live_world)
        # If `_pull_loop` already pulled and transitioned onto this exact `scene_gen`, don't re-arm!
        if engine_scene_gen > 0 and self._engine_scene_gen >= engine_scene_gen:
            return
        self._scene_gen += 1
        self._trans_pending_cut = True
        self._force_scene_pull = True
        self._trans_dur = max(0.08, min(1.5, float(fade_ms) / 1000.0)) if fade_ms > 0 else 0.0
        self._pull_wake.set()

    def _standby_if_no_viewers(self) -> None:
        if self.has_active_viewers():
            return
        if self.echo_guard is not None:
            self.echo_guard.reset()
        self._flush_gen += 1
        self._broadcast_wake.set()
        if self._tail_task is not None and not self._tail_task.done():
            self._tail_task.cancel()
        self._tail_task = None
        self._pending_tail_frames = 0
        self._trans_pending_barge = False
        self._unshown = 0
        self.frame_q.clear()
        self._still = None
        self.last_jpeg = b""
        self.has_live_frame = False
        self.has_live_rgb = False
        self.last_frame_at = 0.0
        self.clear_overlay(fade_ms=0)
        self.speaking_hint = False
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        # Ensure Glitter immediately exits speaking/settle and clears urgent_live_work
        # so background Presence LLM calls are never preempted while disconnected.
        if self._http is not None:
            async def _notify_standby():
                try:
                    await self._http.post(
                        f"{self.engine_url}/v1/live/barge_in",
                        json={"standby": True},
                        timeout=aiohttp.ClientTimeout(total=2.0),
                    )
                except Exception:
                    pass
            try:
                asyncio.get_running_loop().create_task(_notify_standby())
            except RuntimeError:
                pass

    def register_ws_client(self, ws: web.WebSocketResponse, pcm_rate: int, paired: bool) -> WsClient:
        was_idle = not self.has_active_viewers()
        client = WsClient(
            ws=ws,
            pcm_rate=pcm_rate,
            paired=paired,
            send_q=asyncio.Queue(maxsize=WS_CLIENT_QUEUE_MAX),
        )
        client.writer_task = asyncio.create_task(self._ws_writer_loop(client))
        self.ws_clients[ws] = client
        if was_idle:
            self._pull_wake.set()
        return client

    def unregister_ws_client(self, ws: web.WebSocketResponse) -> None:
        client = self.ws_clients.pop(ws, None)
        if client and client.writer_task and not client.writer_task.done():
            client.writer_task.cancel()
        self._standby_if_no_viewers()

    async def _ws_writer_loop(self, client: WsClient):
        """Single serialized writer per WebSocket so slow/backgrounded clients never stall `_broadcast_loop`."""
        try:
            while not client.ws.closed:
                is_bytes, payload = await client.send_q.get()
                if client.ws.closed:
                    break
                if is_bytes:
                    await asyncio.wait_for(client.ws.send_bytes(payload), timeout=WS_SEND_TIMEOUT_SECS)
                else:
                    await asyncio.wait_for(client.ws.send_str(payload), timeout=WS_SEND_TIMEOUT_SECS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[WS] writer closed client ({type(exc).__name__}: {exc})", flush=True)
            try:
                await client.ws.close()
            except Exception:
                pass
        finally:
            self.ws_clients.pop(client.ws, None)
            self._standby_if_no_viewers()

    def reserve_draft_window(self, active: bool) -> None:
        # The idle VAE pass is not preemptible. Spend buffered idle frames
        # first, with a deadline and a low-water fallback for long drafts.
        self._draft_until = time.monotonic() + 0.65 if active else 0.0
        if not active:
            self._pull_wake.set()

    def _pause_idle_for_voice(self, queued: int) -> bool:
        # A non-face world can reuse silent video for the next voiceover.
        # Draining it to six frames leaves too little time for the next LTX
        # render. Defer only optional work while a full slice remains.
        if self.speaking_hint:
            return False
        if self._live_world_mode:
            return queued >= 40 and (self._speech_prefilling or time.monotonic() < self._draft_until)
        floor = SPEECH_RUNWAY_FRAMES if self._handoff_frames and self._active_chunk_frames == 24 else 6
        return queued >= floor and (self._speech_prefilling or time.monotonic() < self._draft_until)

    def begin_speech_prefill(self) -> bool:
        """Pause idle slice refills while cold Segment 1 Drama 3 prefill (~150 ms) runs so
        existing idle frames drain naturally instead of stacking another +160 ms idle slice."""
        if self.speaking_hint:
            return False
        self._speech_prefilling = True
        return True

    def end_speech_prefill(self) -> None:
        self._speech_prefilling = False
        self._pull_wake.set()

    def _paired_clock(self) -> bool:
        # One presentation timeline. A mixed audience needs steady delivery.
        return bool(self.ws_clients) and not (self.video_subscribers or self.audio_subscribers) and all(
            c.paired and c.ahead for c in self.ws_clients.values()
        )

    def _speech_grace(self) -> float:
        # A queued sentence can finish prefill a few ms after the next tick.
        # Within one frame of the browser's existing 88 ms lead, wait for a
        # real pair instead of inserting a silent, open-mouth placeholder.
        if (not self.frame_q and self._last_broadcast_was_speaking and self.speaking_hint
                and self._paired_clock() and not self._has_overlay_media() and not self._live_world_mode):
            return 1 / VIDEO_FPS
        return 0.0

    def _ahead_seconds(self) -> float:
        # Never advance an idle frame, video overlay or scene change.
        if not self.frame_q or self._has_overlay_media():
            return 0.0
        frame = self.frame_q[0]
        if self._voice_held or not (frame.is_speaking and frame.pcm44 and self._paired_clock()
                                    and (frame.jpeg or self._live_world_mode)):
            return 0.0
        if self._trans_pending_cut or self._trans_pending_barge or self._force_scene_pull:
            return 0.0
        return PAIRED_AHEAD_FRAMES / VIDEO_FPS

    def _retire_still_tail(self) -> int:
        """Retire redundant silent pictures only when the speaking pairs are ready.

        Preserve the exact outgoing frame that seeded motion. Bound both
        overall and local change so a blink, nod or moving hand still plays.
        """
        if (not self._keep_motion_window or not self.has_live_rgb or self.last_rgb is None
                or self._trans_from_rgb is not None or not 2 <= len(self.frame_q) <= 6):
            return 0
        prev = self.last_rgb
        side = prev.shape[0]
        if side not in (512, 1024) or prev.shape != (side, side, 3):
            return 0
        stride = side // 128
        baseline = prev[::stride, ::stride, 1].astype(np.int16)
        for pair in self.frame_q:
            if (pair.is_speaking or pair.pcm44 or pair.transition_ms or pair.clear_overlay_on_show
                    or pair.rgb is None or pair.rgb.shape != prev.shape):
                return 0
            delta = np.abs(pair.rgb[::stride, ::stride, 1] - baseline)
            if delta.mean() > 1.65 or delta.reshape(16, 8, 16, 8).mean(axis=(1, 3)).max() > 10:
                return 0
        count = len(self.frame_q) - 1
        for _ in range(count):
            self.frame_q.popleft()
        return count

    def _keeps_motion(self) -> bool:
        """The studio engine renders each block from the exact frames it sent before."""
        return self._keep_motion_window and self._active_chunk_frames == 24 and not self._live_world_mode

    def _spare_idle(self) -> int:
        """Silent pairs at the end of the queue. A studio reply may replace them. In a place without
        a face, they are pictures its voice can play over."""
        if not self._keeps_motion() and not self._live_world_mode:
            return 0
        n = 0 if self._tail_speaking else self._pending_tail_frames
        for pair in reversed(self.frame_q):
            if pair.is_speaking or pair.pcm44 or pair.transition_ms or pair.clear_overlay_on_show:
                break
            n += 1
        return n

    def hold_voice(self) -> None:
        """A line is on its way before its turn. Until `release_voice` none of it is shown, and
        `silence_audio_queues` takes it back."""
        self._voice_held = True

    def release_voice(self) -> None:
        self._voice_held = False
        self._broadcast_wake.set()

    def voice_frames_due(self) -> int:
        """Pairs of voice sent so far, once those already queued for an earlier line have gone too."""
        return self.voice_frames + (0 if self._voice_held else sum(pair.is_speaking for pair in self.frame_q))

    def voice_left(self) -> int | None:
        """Pairs until the last sound that is queued. None while the engine still makes more of the line."""
        if self.speaking_hint or self._voice_held:
            return None
        return next((i for i in range(len(self.frame_q), 0, -1) if (pcm := self.frame_q[i - 1].pcm44)
                     and np.abs(np.frombuffer(pcm, np.int16).astype(np.int32)).max() > 300), 0)

    def _voice_ahead(self) -> int:
        """Pairs until the queued voice ends."""
        return next((i for i in range(len(self.frame_q), 0, -1) if self.frame_q[i - 1].is_speaking), 0)

    async def _voice_loop(self) -> None:
        """What she says in the next block, as soon as the engine has made it."""
        while True:
            try:
                async with self._http.get(f"{self.engine_url}/v1/live/voice", timeout=aiohttp.ClientTimeout(total=None)) as r:
                    while r.status == 200:
                        block, size = struct.unpack("<II", await r.content.readexactly(8))
                        said = await r.content.readexactly(size)
                        if block:
                            self.voice_came(block, np.frombuffer(said, np.int16))
                        elif (told := struct.unpack("<II", said))[0] == self._asks:
                            await self._join(told[1])
            except (aiohttp.ClientError, asyncio.IncompleteReadError, OSError):
                pass
            await asyncio.sleep(2)

    def voice_came(self, block: int, p44: np.ndarray) -> None:
        pairs = prepare_frame_slice(
            None, p44, resample_i16_44k_to_48k(p44), 0, -(-len(p44) // PCM44_SAMPLES_PER_FRAME), True, False, False)
        for pair in pairs:
            pair.block = block
        if self._voice_first.came(block, pairs) and self._paired_clock() and not self._has_overlay_media():
            self._early.append((block, b"".join(pair.pcm44 for pair in pairs)))
            if self._last_broadcast_was_speaking:
                self._send_early_voice()

    def _voice_alone(self) -> PreparedFrame | None:
        """Her voice for this tick, when its picture is not there in time."""
        if not self.speaking_hint or self.frame_q or self._voice_held or self._live_world_mode:
            return None
        pair = self._voice_first.next()
        self.voice_alone_frames_total += pair is not None
        return pair

    def _enqueue(self, batch: list[PreparedFrame], block: int = 0) -> None:
        """A place has no mouth to match, so there the pictures and the voice each follow on from
        their own kind. The voice starts on the first silent picture that is already queued. It can
        also run ahead of the pictures, which then fill in under it."""
        for pair in batch:
            pair.block = block
        if not self._live_world_mode:
            self.frame_q.extend(self._voice_first.arrived(block, batch))
            return

        def slot(i: int) -> PreparedFrame:
            if i == len(self.frame_q):
                self.frame_q.append(PreparedFrame(None, b"", b"", (_SILENCE, _SILENCE), False))
            return self.frame_q[i]

        voice = self._voice_ahead()
        picture = next((i for i, f in enumerate(self.frame_q) if not self._pictured(f)), len(self.frame_q))
        for new in batch:
            if self._pictured(new):
                pair = slot(picture)
                pair.picture = new.picture
                picture += 1
            if new.is_speaking:
                pair = slot(voice)
                pair.is_speaking, pair.pcm44, pair.pcm48_pkts = True, new.pcm44, new.pcm48_pkts
                voice += 1

    @staticmethod
    def _pictured(pair: PreparedFrame) -> bool:
        return pair.rgb is not None or bool(pair.jpeg)

    def _pace_place(self, pair: PreparedFrame) -> None:
        """Painting a place and speaking over it can need more than the GPU has. While few pictures
        are left they go by more slowly, down to half speed, with steps drawn in between, because a
        place that stops dead looks broken. The voice keeps its own time."""
        if pair.new_scene:
            self._in_place, self._place_speed = self._live_world_mode, 1.0
        if not (self._in_place and self._live_world_mode) or pair.rgb is None or pair.transition_ms:
            self._place_shown = None
            return
        left = [p.picture for p in (pair, *itertools.takewhile(self._pictured, self.frame_q))]
        speed = min(1.0, max(0.5, len(left) / PLACE_FULL_SPEED_PICTURES))
        self._place_speed = min(self._place_speed + 0.02, max(self._place_speed - 0.02, speed))
        whole = self._place_shown is None or self._place_speed == 1.0
        self._place_step = 1.0 if whole else self._place_step + self._place_speed
        if self._place_step >= 1.0:
            self._place_step -= 1.0
            self._place_shown = pair.rgb
            left = left[1:]
        else:  # not its turn yet: every picture waits one tick, and the voice does not
            if len(left) > len(self.frame_q):
                self.frame_q.append(PreparedFrame(None, b"", b"", (_SILENCE, _SILENCE), False))
            for later, picture in zip(self.frame_q, left):
                later.picture = picture
            pair.picture = self._place_shown, b"", 0, False, False
        coming, _, fade, *_ = left[0] if left else (None, b"", 0)
        if self._place_step and coming is not None and not fade and coming.shape == pair.rgb.shape:
            pair.rgb = np.asarray(Image.blend(Image.fromarray(pair.rgb), Image.fromarray(coming), self._place_step))

    def _next_pair(self) -> PreparedFrame | None:
        """The pair for this tick, if there is one. Her silent pictures can run out before the next ones are made, or
        before it is her turn to speak. She slows down over the last of them, because stopping dead looks like a
        broken call. A line that is ready never waits for that: it starts when it would have started anyway."""
        silent, waits = 0, False
        if self._keeps_motion() and not self._has_overlay_media():
            silent = next((i for i, f in enumerate(self.frame_q)
                           if f.is_speaking or f.pcm44 or f.rgb is None or f.transition_ms or f.clear_overlay_on_show),
                          len(self.frame_q))
            waits = silent == len(self.frame_q) or self._voice_held
        if waits and not silent:
            if not self.frame_q or self.frame_q[0].is_speaking:
                return None
            waits = False  # another picture altogether, which stands for itself
        speed = 1.0
        if waits and self._still is not None:
            left = silent - self._step + self._joined + (0 if self._tail_speaking else self._pending_tail_frames)
            speed = min(speed, left / SLOWS_OVER_PICTURES, self._speed + 0.2)
        self._speed = speed
        if speed == 1.0:
            if not waits:
                for _ in range(min(silent, round(self._behind + self._step))):
                    self.frame_q.popleft()
                self._behind = 0.0
            self._step = 0.0
            if not self.frame_q or self._voice_held and self.frame_q[0].is_speaking:
                return None
            pair = self.frame_q.popleft()
            self._still = pair.rgb
            return pair
        self._behind += 1.0 - speed
        self._step += speed
        if self._step >= 1.0:
            self._step -= 1.0
            silent -= 1
            pair = self.frame_q.popleft()
            self._still = pair.rgb
        else:
            pair = PreparedFrame(self._still, b"", b"", (_SILENCE, _SILENCE), False)
        if silent and self._still.shape == self.frame_q[0].rgb.shape:
            pair.rgb = np.asarray(Image.blend(Image.fromarray(self._still), Image.fromarray(self.frame_q[0].rgb), self._step))
        return pair

    @staticmethod
    def _mute(pairs) -> None:
        for pair in pairs:
            pair.is_speaking, pair.pcm44, pair.pcm48_pkts = False, b"", (_SILENCE, _SILENCE)

    async def _join(self, count: int) -> None:
        """The next block follows on from so many pictures before the last one queued. Those are left out as soon as that
        is known. It can take longer to come than the renderer thought, and from a later one she would jump."""
        more, self._joined = count - self._joined, count
        if more > 0:
            if self._pending_tail_frames:
                await asyncio.wait({self._tail_task})
            self._idle_trimmed += self._drop_idle(more)

    def _drop_idle(self, count: int) -> int:
        """The renderer joined this many frames earlier. Those must never be shown."""
        count = min(count, self._spare_idle()) if self._keeps_motion() else 0
        for _ in range(count):
            self.frame_q.pop()
        return count

    def _trim_speech_queue(self) -> int:
        """Trim only unplayed idle pairs when the first speaking pair is ready."""
        before = len(self.frame_q)
        if self._live_world_mode:
            return 0  # the voice goes over them
        if self._keeps_motion():
            # The renderer has already encoded this FIFO's final nine frames.
            # Dropping even a middle slice changes the velocity seen at onset.
            # Bound the queue at refill instead; the paired sender can burst
            # the first speech frames once it has drained the silent tail.
            return 0
        keep_idle = self._active_chunk_frames < 32 and not (self._immediate_speech or self._paired_clock())
        kept: deque[PreparedFrame] = deque(maxlen=self.frame_q.maxlen)
        for frame in self.frame_q:
            if frame.is_speaking:
                kept.append(frame)
            elif keep_idle:
                kept.append(frame)
                keep_idle = False
        self.frame_q = kept
        return before - len(kept)

    def expect_speech(self):
        """The engine has a line to say. A silent block that was already on its way says nothing about that."""
        self._speak_gen += 1
        self.speaking_hint = True
        self._pull_wake.set()

    def trim_idle_for_speech_onset(self):
        """Wake pull loop immediately for speech chunk 0 and trim excess unplayed idle frames
        once Speech Chunk 0 lands so staged speech starts speaking without waiting behind a long
        backlog of silent idle frames."""
        self._speech_prefilling = False
        self.force_speech_pulls = max(self.force_speech_pulls, 2)
        self._drop_silent_on_next_speech = True
        self.expect_speech()

    def trim_idle_for_gesture(self):
        """Ask for the next pictures now, however many are queued: a gesture can take the place of those."""
        if self.speaking_hint:
            return
        self._force_scene_pull = True
        self._pull_wake.set()

    def _cut_voice(self) -> None:
        """Take back a line. The picture carries on from the last frame that stays queued."""
        queued = len(self.frame_q)
        if self._last_broadcast_was_speaking:
            self._finishing = max(0, CUT_OFF_FRAMES - queued)
        first = next((i for i, f in enumerate(self.frame_q) if f.is_speaking or f.pcm44), queued)
        if first == queued and not (self._pending_tail_frames and self._tail_speaking):
            return  # nothing of it reached the queue, or only its return is left
        # The engine resumes the idle motion behind an unseen line without a render to cover.
        keep = min(queued, CUT_OFF_FRAMES) if self._last_broadcast_was_speaking else first
        self._unshown += queued - keep + self._pending_tail_frames
        while len(self.frame_q) > keep:
            self.frame_q.pop()
        self._mute(self.frame_q)
        if self._tail_task is not None:
            self._tail_task.cancel()
        self._tail_task = None
        self._pending_tail_frames = 0

    def _still_plays(self, count: int) -> int:
        """Of so many pictures of a line cut short that are only now arriving, those that play. They cover the render
        of her return, as those that were queued do."""
        plays = min(count, self._finishing)
        self._finishing -= plays
        self._unshown += count - plays
        return plays

    def _cut_in_flight(self, barge_gen: int, is_speaking: bool, count: int) -> bool:
        """A block from before an interruption that must not play. A silent one may follow a dropped line."""
        if self._barge_gen == barge_gen or not (is_speaking or self._unshown):
            return False
        if self._keeps_motion():
            self._unshown += count
        return True

    def lower_voice(self, lowered: bool) -> None:
        """Somebody talks over the voice, and whether that is meant to stop it is being decided. Go on softly meanwhile."""
        self._set_voice_level(.3 if lowered else 1.0)

    def _set_voice_level(self, level: float) -> None:
        if level != self._voice_goes_to:
            for client in self.ws_clients.values():
                if client.voice_ahead:  # the voice it has already gets softer too
                    client.enqueue(False, json.dumps({"type": "stream.level", "level": level}))
        self._voice_goes_to = level

    def _send_early_voice(self, showing: int = 0) -> None:
        """A picture is some thirty times the size of its voice. On a slow line her words would wait behind them, with
        next to nothing in hand to play meanwhile, so the voice of a block leaves as soon as it is there. Blocks go in
        their order: the opening of her next line waits for its turn, and what follows it was made before that.
        Cap early voice to at most 2 blocks ahead of the currently shown block so multi-segment / multi-seat bursts
        never overflow the browser's WebAudio schedule."""
        if showing > self._showing_block:
            self._showing_block = showing
        cap = (self._showing_block + 2) if self._showing_block > 0 else max(self._sent_early + 1, showing)
        while self._early and self._early[0][0] <= min(max(self._sent_early + 1, showing), cap):
            block, voice = self._early.popleft()
            if block <= self._sent_early:
                continue
            self._sent_early = block
            sent_any = False
            for client in self.ws_clients.values():
                if client.voice_ahead:
                    client.enqueue(True, struct.pack("<BIBI", 0x04, block, 1, len(voice)) + voice)
                    sent_any = True
            if sent_any and self.echo_guard is not None and hasattr(self.echo_guard, "playback_chunk"):
                self.echo_guard.playback_chunk(voice)
                self._echo_fed_early = block

    def silence_audio_queues(self):
        """Stop the voice at once on barge-in. The studio engine continues from the last frame that
        is still shown. Any other renderer drops its queue and arms a crisp 160 ms smoothstep
        crossfade into the listening pose, keeping `last_rgb`/`last_jpeg` alive (zero black flash)."""
        self._barge_gen += 1
        self._finishing = 0
        had_speech = (
            self._last_broadcast_was_speaking
            or self.speaking_hint
            or self._sent_early > 0
            or any(f.is_speaking or bool(f.pcm44) for f in self.frame_q)
        )
        if self._keeps_motion() and not self._legacy_handoff and not self._has_overlay_media():
            if had_speech:
                self._reset_ws_playout()
            self._cut_voice()
            for aq in list(self.audio_subscribers.values()):
                aq.clear()
            self._end_speech_playout()
            return
        if self._live_world_mode and not self._has_overlay_media():
            # Only the voice stops. The place goes on.
            if had_speech:
                self._reset_ws_playout()
            self._mute(self.frame_q)
            while self.frame_q and not self._pictured(self.frame_q[-1]):
                self.frame_q.pop()
            for aq in list(self.audio_subscribers.values()):
                aq.clear()
            self._end_speech_playout()
            return
        if self._tail_task is not None and not self._tail_task.done():
            self._tail_task.cancel()
        self._tail_task = None
        self._pending_tail_frames = 0
        was_speaking = (
            self.speaking_hint
            or self._last_broadcast_was_speaking
            or any(f.is_speaking or bool(f.pcm44) for f in self.frame_q)
        )
        # Drop ALL queued pre-barge-in talking frames together with BOTH WebRTC audio & video
        # subscriber queues so A/V stays 100% phase-locked and her mouth stops moving immediately!
        self.frame_q.clear()
        for vq in list(self.video_subscribers.values()):
            vq.clear()
        for aq in list(self.audio_subscribers.values()):
            aq.clear()
        self._reset_ws_playout()
        if was_speaking and self.has_live_frame:
            self._trans_pending_barge = True
            self._barge_trans_ms = 160
        self._end_speech_playout()

    def _end_speech_playout(self):
        self._voice_held = False
        self._voice_first.clear()
        self._set_voice_level(1.0)
        self._voice_level = 1.0
        self._early.clear()
        self._sent_early = 0
        self._showing_block = 0
        self._echo_fed_early = 0
        self.speaking_hint = False
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        self._drop_silent_on_next_speech = False
        self._last_broadcast_was_speaking = False
        self._used_idle_pingpong = False
        self._idle_loop_frames.clear()
        self._idle_ping_idx = 0
        self._idle_ping_dir = -1
        self._pull_wake.set()

    def _reset_ws_playout(self):
        self._empty_after_speech = 0
        self._broadcast_wake.set()
        # Drain any queued binary media packets from WS send queues while preserving JSON telemetry.
        for client in list(self.ws_clients.values()):
            kept_text: list[tuple[bool, bytes | str]] = []
            while True:
                try:
                    is_bytes, payload = client.send_q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not is_bytes:
                    kept_text.append((is_bytes, payload))
            for item in kept_text:
                client.enqueue(*item)
            # This socket orders the cut after any in-flight pair, even
            # when a different participant initiated the interruption.
            if client.ahead:
                client.enqueue(False, '{"type":"stream.flush"}')

    def flush_media_queues(self):
        """Instant clean cut on entity switch."""
        self._voice_held = False
        self._voice_first.clear()
        self._early.clear()
        self._sent_early = 0
        self._showing_block = 0
        self._echo_fed_early = 0
        self._reset_ws_playout()
        self._flush_gen += 1
        if self._tail_task is not None and not self._tail_task.done():
            self._tail_task.cancel()
        self._tail_task = None
        self._pending_tail_frames = 0
        self._trans_pending_barge = False
        self._unshown = 0
        self.frame_q.clear()
        self._still = self._trans_from_rgb = self._changed = None
        self.last_jpeg = b""
        self.has_live_frame = False
        self.has_live_rgb = False
        self.last_frame_at = 0.0
        for q in list(self.video_subscribers.values()):
            q.clear()
        for aq in list(self.audio_subscribers.values()):
            aq.clear()
        self.speaking_hint = False
        self._speech_prefilling = False
        self.force_speech_pulls = 0
        self._drop_silent_on_next_speech = False
        self._last_broadcast_was_speaking = False
        self._used_idle_pingpong = False
        self._idle_loop_frames.clear()
        self._idle_ping_idx = 0
        self._idle_ping_dir = -1
        self._pull_wake.set()

    def _has_overlay_media(self) -> bool:
        return self._overlay_rgb is not None or bool(self._overlay_video_jpeg)

    def _reset_overlay_media(self) -> None:
        self._overlay_rgb = None
        self._overlay_jpeg = b""
        self._overlay_video_jpeg = None
        self._overlay_video_pcm44 = None
        self._overlay_video_pcm48 = None
        self._overlay_video_idx = 0
        self._overlay_video_loop = False
        self._overlay_video_has_audio = False
        self._overlay_caption = ""
        self._overlay_alpha = 0.0
        self._overlay_fade_from = 0.0
        self._overlay_fade_to = 0.0
        self._overlay_auto_clear_at = 0.0
        self._pull_wake.set()

    def set_overlay(
        self,
        rgb: np.ndarray,
        jpeg: bytes,
        caption: str = "",
        fade_ms: int = 450,
        duration_sec: float = 0.0,
    ) -> None:
        now = time.monotonic()
        self._overlay_revision += 1
        self._overlay_composited = False
        cur = self._current_overlay_alpha(now) if self._has_overlay_media() else 0.0
        self._overlay_video_jpeg = None
        self._overlay_video_pcm44 = None
        self._overlay_video_pcm48 = None
        self._overlay_video_idx = 0
        self._overlay_video_loop = False
        self._overlay_video_has_audio = False
        self._overlay_rgb = rgb
        self._overlay_jpeg = jpeg
        self._overlay_caption = str(caption or "")[:200]
        dur = max(0.0, min(3.0, float(fade_ms) / 1000.0))
        self._overlay_fade_from = cur if cur < 0.99 else 0.0
        self._overlay_fade_to = 1.0
        self._overlay_fade_start = now
        self._overlay_fade_dur = dur
        self._overlay_auto_fade_dur = max(0.2, dur if dur > 0 else 0.45)
        self._overlay_auto_clear_at = (now + float(duration_sec)) if float(duration_sec or 0) > 0 else 0.0

    def set_video_overlay(
        self,
        frames_jpeg: list[bytes],
        pcm44_frames: list[bytes] | None = None,
        pcm48_frames: list[tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        caption: str = "",
        fade_ms: int = 350,
        loop: bool = False,
        duration_sec: float = 0.0,
        has_audio: bool = False,
    ) -> None:
        if not frames_jpeg:
            return
        now = time.monotonic()
        self._overlay_revision += 1
        self._overlay_composited = False
        cur = self._current_overlay_alpha(now) if self._has_overlay_media() else 0.0
        self._overlay_rgb = None
        self._overlay_jpeg = b""
        self._overlay_video_jpeg = frames_jpeg
        self._overlay_video_pcm44 = pcm44_frames
        self._overlay_video_pcm48 = pcm48_frames
        self._overlay_video_idx = 0
        self._overlay_video_loop = bool(loop)
        self._overlay_video_has_audio = bool(has_audio)
        self._overlay_caption = str(caption or "")[:200]
        dur = max(0.0, min(3.0, float(fade_ms) / 1000.0))
        self._overlay_fade_from = cur if cur < 0.99 else 0.0
        self._overlay_fade_to = 1.0
        self._overlay_fade_start = now
        self._overlay_fade_dur = dur
        self._overlay_auto_fade_dur = max(0.2, dur if dur > 0 else 0.35)
        self._overlay_auto_clear_at = (now + float(duration_sec)) if float(duration_sec or 0) > 0 else 0.0

    def clear_overlay(self, fade_ms: int = 450) -> None:
        if not self._has_overlay_media():
            return
        self._pull_wake.set()
        now = time.monotonic()
        cur = self._current_overlay_alpha(now)
        dur = max(0.0, min(3.0, float(fade_ms) / 1000.0))
        self._overlay_auto_clear_at = 0.0
        if dur <= 0.001 or cur <= 0.002:
            self._reset_overlay_media()
            return
        self._overlay_fade_from = cur
        self._overlay_fade_to = 0.0
        self._overlay_fade_start = now
        self._overlay_fade_dur = dur

    def _current_overlay_alpha(self, now: float) -> float:
        if not self._has_overlay_media():
            return 0.0
        if self._overlay_fade_dur <= 0.001:
            return self._overlay_fade_to
        t = max(0.0, min(1.0, (now - self._overlay_fade_start) / self._overlay_fade_dur))
        eased = t * t * (3.0 - 2.0 * t)
        return self._overlay_fade_from + (self._overlay_fade_to - self._overlay_fade_from) * eased

    def is_overlay_pausing_idle_pulls(self, now: float) -> bool:
        """Pause FlashHead idle chunk pulls when an opaque fullscreen overlay covers the frame
        and Pixel isn't speaking, freeing 100% of GPU for LTX/LLM until ~1s before fade-back."""
        if not self._has_overlay_media():
            return False
        if self._force_scene_pull or self._trans_pending_cut or self._pending_async_scene:
            return False
        if self.speaking_hint or self._speech_prefilling or self.force_speech_pulls > 0:
            return False
        if self._overlay_fade_to < 0.995:
            return False
        if self._current_overlay_alpha(now) < 0.995:
            return False
        if self._overlay_auto_clear_at > 0.0 and (self._overlay_auto_clear_at - now) <= 1.0:
            return False
        if self._overlay_video_jpeg and not self._overlay_video_loop:
            remaining = len(self._overlay_video_jpeg) - self._overlay_video_idx
            if remaining <= VIDEO_FPS:
                return False
        return True

    def overlay_status(self) -> dict:
        now = time.monotonic()
        has_media = self._has_overlay_media()
        alpha = self._current_overlay_alpha(now) if has_media else 0.0
        is_vid = bool(self._overlay_video_jpeg)
        return {
            "revision": self._overlay_revision,
            "composited": has_media and self._overlay_composited,
            "active": has_media and (alpha > 0.002 or self._overlay_fade_to > 0.0),
            "kind": "video" if is_vid else ("image" if self._overlay_rgb is not None else "none"),
            "alpha": round(alpha, 3),
            "caption": self._overlay_caption if has_media else "",
            **(
                {
                    "frames": len(self._overlay_video_jpeg),
                    "frame_index": self._overlay_video_idx,
                    "loop": self._overlay_video_loop,
                    "has_audio": self._overlay_video_has_audio,
                }
                if is_vid
                else {}
            ),
        }

    def compose_output_frame(self, base_rgb: np.ndarray, base_jpeg: bytes, now: float) -> tuple[np.ndarray, bytes]:
        out_rgb, out_jpeg, _, _, _ = self.compose_output_tick(
            base_rgb, base_jpeg, b"", (np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16), np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)), False, now, advance_video=False
        )
        return out_rgb, out_jpeg

    def compose_output_tick(
        self,
        base_rgb: np.ndarray,
        base_jpeg: bytes,
        base_pcm44: bytes,
        base_pkts48: tuple[np.ndarray, np.ndarray],
        base_speaking: bool,
        now: float,
        *,
        advance_video: bool = True,
        need_rgb: bool = True,
    ) -> tuple[np.ndarray, bytes, bytes, tuple[np.ndarray, np.ndarray], bool]:
        if not self._has_overlay_media():
            return base_rgb, base_jpeg, base_pcm44, base_pkts48, base_speaking

        if self._overlay_auto_clear_at > 0.0 and now >= self._overlay_auto_clear_at and self._overlay_fade_to > 0.0:
            self.clear_overlay(fade_ms=int(round(self._overlay_auto_fade_dur * 1000)))

        out_pcm44 = base_pcm44
        out_pkts48 = base_pkts48
        out_speaking = base_speaking

        if self._overlay_video_jpeg:
            n_vid = len(self._overlay_video_jpeg)
            idx = min(self._overlay_video_idx, n_vid - 1)
            ov_jpeg = self._overlay_video_jpeg[idx]

            # Wake FlashHead pull loop 1s before video finishes so return-to-face is 100% seamless
            if advance_video and not self._overlay_video_loop:
                remaining = n_vid - 1 - idx
                if remaining == VIDEO_FPS:
                    self._pull_wake.set()
                fade_frames = max(2, int(round(self._overlay_auto_fade_dur * VIDEO_FPS)))
                if remaining <= fade_frames and self._overlay_fade_to > 0.0:
                    self.clear_overlay(fade_ms=int(round(self._overlay_auto_fade_dur * 1000)))

            alpha = self._current_overlay_alpha(now)
            self._overlay_alpha = alpha

            # Mix video audio while overlay is audible
            if self._overlay_video_has_audio and alpha > 0.15:
                if self._overlay_video_pcm44 and idx < len(self._overlay_video_pcm44):
                    out_pcm44 = _mix_pcm16_bytes(out_pcm44, self._overlay_video_pcm44[idx])
                    out_speaking = True
                if self._overlay_video_pcm48 and idx < len(self._overlay_video_pcm48):
                    vp0, vp1 = self._overlay_video_pcm48[idx]
                    out_pkts48 = (_mix_pcm16_arr(out_pkts48[0], vp0), _mix_pcm16_arr(out_pkts48[1], vp1))

            if advance_video:
                if self._overlay_video_loop:
                    self._overlay_video_idx = (idx + 1) % n_vid
                elif idx + 1 < n_vid:
                    self._overlay_video_idx = idx + 1

            if alpha <= 0.002 and self._overlay_fade_to == 0.0:
                self._reset_overlay_media()
                return base_rgb, base_jpeg, base_pcm44, base_pkts48, base_speaking

            if alpha >= 0.998:
                ov_rgb = _decode_jpeg_to_rgb(ov_jpeg) if need_rgb else base_rgb
                return ov_rgb, ov_jpeg, out_pcm44, out_pkts48, out_speaking

            ov_rgb = _decode_jpeg_to_rgb(ov_jpeg)
            blended = (
                (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * _match_raster(ov_rgb, base_rgb).astype(np.float32)
            ).clip(0, 255).astype(np.uint8)
            return blended, encode_jpeg_rgb(blended, quality=91, subsampling=0), out_pcm44, out_pkts48, out_speaking

        # Static image overlay
        alpha = self._current_overlay_alpha(now)
        self._overlay_alpha = alpha
        if alpha <= 0.002 and self._overlay_fade_to == 0.0:
            self._reset_overlay_media()
            return base_rgb, base_jpeg, base_pcm44, base_pkts48, base_speaking
        if alpha >= 0.998:
            return self._overlay_rgb, self._overlay_jpeg, base_pcm44, base_pkts48, base_speaking
        blended = (
            (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * _match_raster(self._overlay_rgb, base_rgb).astype(np.float32)
        ).clip(0, 255).astype(np.uint8)
        return blended, encode_jpeg_rgb(blended, quality=93, subsampling=0), base_pcm44, base_pkts48, base_speaking

    async def capture_live_snapshot(
        self,
        include_overlay: bool = False,
        pull_if_idle: bool = True,
    ) -> dict | None:
        """Capture a crisp JPEG of the avatar's live video frame (zero GPU cost while streaming,
        optional single-slice render when idle with no active viewers)."""
        loop = asyncio.get_running_loop()
        if self.has_active_viewers() and not self.has_live_frame:
            deadline = time.monotonic() + 0.45
            while self.has_active_viewers() and not self.has_live_frame and time.monotonic() < deadline:
                await asyncio.sleep(0.025)

        if self.has_live_frame and (self.last_jpeg or (self.has_live_rgb and self.last_rgb is not None)):
            if include_overlay:
                base_rgb = self.last_rgb
                if not self.has_live_rgb and self.last_jpeg and self._has_overlay_media():
                    def _decode_rgb(raw_jpg: bytes) -> np.ndarray:
                        with Image.open(io.BytesIO(raw_jpg)) as im:
                            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
                    base_rgb = await loop.run_in_executor(self._encode_pool, _decode_rgb, self.last_jpeg)
                rgb, jpg = self.compose_output_frame(base_rgb, self.last_jpeg, time.monotonic())
            else:
                rgb, jpg = self.last_rgb, self.last_jpeg
            if not jpg:
                rgb_copy = rgb.copy()
                jpg = await loop.run_in_executor(self._encode_pool, encode_jpeg_rgb, rgb_copy, 93, 0)
            # The snapshot can be a 512 overlay, 1024 video or the last WS JPEG.
            with Image.open(io.BytesIO(jpg)) as snapshot:
                w, h = snapshot.size
            captured_iso = datetime.fromtimestamp(self.last_frame_at or time.time(), timezone.utc).isoformat().replace("+00:00", "Z")
            return {
                "jpeg": jpg,
                "width": w,
                "height": h,
                "source": "live_stream",
                "captured_at": captured_iso,
                "overlay_active": bool(self.overlay_status().get("active")),
            }

        if pull_if_idle and self._http is not None and not self.has_active_viewers():
            try:
                async with self._http.get(
                    f"{self.engine_url}/v1/live/next_chunk?buffered_frames=0",
                    timeout=aiohttp.ClientTimeout(total=5.0),
                ) as resp:
                    if resp.status != 200:
                        return None
                    blob = await resp.read()
                if len(blob) < 16 or blob[:4] != b"SAL1":
                    return None
                _flags, rgb_len, _pcm_len = struct.unpack_from("<III", blob, 4)
                if rgb_len < FRAME_BYTES:
                    return None
                arr = np.frombuffer(blob, dtype=np.uint8, count=FRAME_BYTES, offset=16)
                rgb = arr.reshape(VIDEO_H, VIDEO_W, 3).copy()
                if include_overlay:
                    rgb, jpg = self.compose_output_frame(rgb, b"", time.monotonic())
                    if not jpg:
                        jpg = await loop.run_in_executor(self._encode_pool, encode_jpeg_rgb, rgb, 93, 0)
                else:
                    jpg = await loop.run_in_executor(self._encode_pool, encode_jpeg_rgb, rgb, 93, 0)
                captured_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                return {
                    "jpeg": jpg,
                    "width": VIDEO_W,
                    "height": VIDEO_H,
                    "source": "on_demand_render",
                    "captured_at": captured_iso,
                    "overlay_active": bool(self.overlay_status().get("active")),
                }
            except Exception:
                return None
        return None

    def _observe_speech_gap(self, frame: PreparedFrame | None) -> None:
        # A stall may emit consecutive sequence numbers with invented silent
        # pairs. Count them only if more real speech follows before any idle
        # render. Genuine silence inside a speaking frame is part of the voice.
        # Over a place the voice waits for no picture, so one without it is a gap too.
        if frame is None or (self._live_world_mode and not frame.is_speaking and self._voice_ahead()):
            if self._last_broadcast_was_speaking or self._empty_after_speech:
                self._empty_after_speech += 1
            return
        if frame.is_speaking:
            self.speech_gap_frames_total += self._empty_after_speech
        self._empty_after_speech = 0

    async def _broadcast_loop(self):
        t0 = _media_time()
        v_idx = 0
        zero48 = np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
        quiet = 0
        while True:
            if not self.has_active_viewers():
                self._empty_after_speech = 0
                self._last_broadcast_was_speaking = False
                await asyncio.sleep(0.08)
                t0 = _media_time() - v_idx / VIDEO_FPS
                continue
            # A compatible browser presents each pair on the audio clock.
            # Advance the sender only while a real pair is ready. An empty
            # queue waits until its normal deadline, or until a pair lands.
            now = _media_time()
            delay = t0 + v_idx / VIDEO_FPS - now
            ahead = self._ahead_seconds()
            if delay < -0.06 or (
                ahead and not self._last_broadcast_was_speaking and 0 < delay <= 1 / VIDEO_FPS
            ):
                # Start a new line as soon as the first pair arrives,
                # without waiting for idle.
                t0 = now - v_idx / VIDEO_FPS
                delay = 0.0
            wait = delay - ahead + self._speech_grace()
            tracks = [q for q, _ in self._webrtc_av_pairs.values()]
            if wait <= 0 and not ahead and tracks and all(len(q) > 1 and quiet > q.maxlen for q in tracks):
                t0 += 1 / VIDEO_FPS  # nothing in there is said, and her next line would wait behind it
                continue
            if wait > 0:
                self._broadcast_wake.clear()
                wake = asyncio.get_running_loop().call_later(wait, self._broadcast_wake.set)
                try:
                    await self._broadcast_wake.wait()
                finally:
                    wake.cancel()
                continue

            frame = self._next_pair() or self._voice_alone()
            if frame is None and self._drop_silent_on_next_speech:
                self._idle_holds += 1
            self._observe_speech_gap(frame)
            wake_thresh = self._speak_target_frames() if self.speaking_hint else self._idle_target_frames()
            if len(self.frame_q) <= wake_thresh:
                self._pull_wake.set()

            # Drive crossfades by presentation time even in a packet burst.
            now_tick = time.monotonic() + max(0.0, delay)
            if frame is not None:
                self._pace_place(frame)
                if frame.transition_ms > 0:
                    self._arm_frame_transition(frame, now_tick)
                self._showing(frame)
                pkts48 = frame.pcm48_pkts
                pcm44 = frame.pcm44
                is_spk = frame.is_speaking
                self.voice_frames += is_spk
                self._last_broadcast_was_speaking = is_spk
                self._used_idle_pingpong = False
                if not is_spk and frame.jpeg:
                    self._idle_loop_frames.append(frame)
                    if len(self._idle_loop_frames) > 48:
                        self._idle_loop_frames.pop(0)
                    self._idle_ping_idx = len(self._idle_loop_frames) - 1
                    self._idle_ping_dir = -1
            else:
                pkts48 = (zero48, zero48)
                pcm44 = b""
                is_spk = False
                self._last_broadcast_was_speaking = False
                # Hold cleanly on the latest broadcast frame if the queue momentarily empties
                # (never reverse/ping-pong frames backward like a rewinding tape).

            disp_rgb = self.last_rgb
            disp_jpeg = self.last_jpeg
            if self._trans_from_rgb is not None and disp_jpeg:
                t_tr = (now_tick - self._trans_start) / max(0.01, self._trans_dur)
                if t_tr >= 1.0:
                    self._trans_from_rgb = self._changed = None
                else:
                    self._draw_change(disp_rgb if self.has_live_rgb else None, disp_jpeg, max(0.0, t_tr))
                    disp_rgb, disp_jpeg = self._changed[:2]

            out_rgb, out_jpeg, pcm44, pkts48, is_spk = self.compose_output_tick(
                disp_rgb,
                disp_jpeg,
                pcm44,
                pkts48,
                is_spk,
                now_tick,
                advance_video=True,
                need_rgb=bool(self.video_subscribers),
            )
            if self._voice_level != 1.0 or self._voice_goes_to != 1.0:
                softer, pkts48 = _at_level(pcm44, pkts48, self._voice_level, self._voice_goes_to)
                self._voice_level = self._voice_goes_to
            else:
                softer = pcm44
            if self.echo_guard is not None:
                # If this block's audio was already fed to echo_guard when `0x04` early voice left,
                # skip double-pushing the same samples so the 2.5s reference buffer stays accurate.
                already_fed = (
                    is_spk
                    and frame is not None
                    and 0 < frame.block <= self._echo_fed_early
                )
                if not already_fed:
                    self.echo_guard.playback(softer)
            # Only a stream tick counts. Snapshot and health probes cannot establish display.
            if self._has_overlay_media() and self._overlay_alpha >= 0.5:
                self._overlay_composited = True
            if self.video_subscribers:
                # Keep the H.264 encoder at the same raster through a full overlay.
                out_rgb = _match_raster(out_rgb, disp_rgb)
            if self.has_live_rgb or self._has_overlay_media():
                for q in list(self.video_subscribers.values()):
                    q.append(out_rgb)
            for aq in list(self.audio_subscribers.values()):
                aq.append(pkts48[0])
                aq.append(pkts48[1])
            # Keep paired WebRTC audio/video queues strictly phase-locked (<= 40 ms skew)
            quiet = 0 if is_spk else quiet + 1
            for vq, aq in list(self._webrtc_av_pairs.values()):
                _bound_av_skew(vq, aq)

            if self.ws_clients and out_jpeg:
                self.frame_seq = (self.frame_seq + 1) & 0xFFFFFFFF
                jpg = out_jpeg
                legacy_jpg = b"\x01" + jpg
                legacy_pcm44 = (b"\x02" + softer) if softer else None
                pcm48_cat = np.concatenate(pkts48)
                legacy_pcm48 = (b"\x02" + pcm48_cat.tobytes()) if np.any(pcm48_cat) else None
                flags = int(is_spk)
                if is_spk and frame is not None:
                    if frame.block_voice and self._paired_clock() and not self._has_overlay_media():
                        self._early.appendleft((frame.block, frame.block_voice))
                    self._send_early_voice(frame.block)
                    if 0 < frame.block <= self._sent_early:
                        flags |= 2 | (frame.block & 63) << 2
                paired_44 = struct.pack("<BIBI", 0x03, self.frame_seq, flags, len(pcm44)) + pcm44 + jpg

                dead = []
                for ws, client in list(self.ws_clients.items()):
                    if ws.closed:
                        dead.append(ws)
                        continue
                    if client.paired:
                        client.enqueue(True, paired_44 if client.voice_ahead or softer == pcm44 else
                                       paired_44[:10] + softer + jpg)
                    else:
                        client.enqueue(True, legacy_jpg)
                        p = legacy_pcm44 if client.pcm_rate == SRC_SR else legacy_pcm48
                        if p is not None:
                            client.enqueue(True, p)
                for ws in dead:
                    self.unregister_ws_client(ws)
            v_idx += 1

    def _ahead(self) -> int:
        """Pictures still to be shown, or voice to be heard over a place, with those being unpacked."""
        queued = self._voice_ahead() if self._live_world_mode and self.speaking_hint else len(self.frame_q)
        return queued + self._pending_tail_frames

    async def _room_for_more(self) -> bool:
        """Whether the next block is wanted now. If not, wait a moment, or until something changes."""
        ahead = self._ahead()
        if not self.has_active_viewers():
            # Zero avatar video generation when no call / viewer is connected!
            if self._tail_task is not None:
                self._tail_task.cancel()
                self._tail_task = None
                self._pending_tail_frames = 0
            self._unshown = 0
            self.frame_q.clear()
            self.speaking_hint = False
            self._speech_prefilling = False
            self.force_speech_pulls = 0
            wait = 0.5
        elif self.is_overlay_pausing_idle_pulls(time.monotonic()):
            wait = 0.05
        elif self._force_scene_pull:
            self._force_scene_pull = False
            return True
        elif self.force_speech_pulls > 0:
            self.force_speech_pulls -= 1
            return True
        elif self._pause_idle_for_voice(ahead):
            # Segment 1 Drama 3 prefill (~150 ms) is in flight: let existing idle frames
            # drain cleanly instead of pulling another 3-frame idle slice on top!
            wait = 0.02
        elif ahead >= (self._speak_target_frames() if self.speaking_hint else self._idle_low_water()):
            # Idle hysteresis: don't hammer Glitter with idle pulls while cushion is healthy
            wait = 0.04
        else:
            return True
        self._pull_wake.clear()
        try:
            await asyncio.wait_for(self._pull_wake.wait(), timeout=wait)
        except asyncio.TimeoutError:
            pass
        return False

    async def _pull_loop(self):
        from gateway.trajectory import join, join_speech
        enabled = os.environ.get("SPARKLIVE_MOTION_MATCH", "1") == "1"
        previous = motion = last_clip = None
        from gateway.settle import align_continuation, align_delayed_onset, align_head, release_slice, settle_slice
        idle_end = speech_end = correction = generation = None
        loop = asyncio.get_running_loop()
        assert self._http is not None

        async def _finish_tail(
            frames_rgb, p44, p48_all, first_n, n_frames, is_speaking, need_jpeg, need_webrtc, barge_gen, flush_gen, scene_gen, keep_rgb_until, voiced
        ):
            try:
                tail = await loop.run_in_executor(
                    self._encode_pool,
                    prepare_frame_slice,
                    frames_rgb,
                    p44,
                    p48_all,
                    first_n,
                    n_frames,
                    is_speaking,
                    need_jpeg,
                    need_webrtc,
                    keep_rgb_until,
                )
                if self._flush_gen != flush_gen:
                    return
                if not is_speaking and self._scene_gen != scene_gen:
                    return
                if self._barge_gen != barge_gen:
                    # Drop stale pre-barge-in talking tail completely (never push silent mouth flaps!)
                    if is_speaking and (frames_rgb is None or not self._live_world_mode):
                        return
                    self._mute(tail)
                self._enqueue(tail, voiced)
                if tail:
                    self._broadcast_wake.set()
            finally:
                self._pending_tail_frames = 0

        def ask(ahead):
            """Ask for the next block with so many still to be shown. An interruption or a flush that comes while the
            answer is on its way makes that stale."""
            buf_qs = f"?buffered_frames={sum(1 for f in self.frame_q if f.is_speaking) if self._drop_silent_on_next_speech else ahead}"
            if self._detail:
                buf_qs += "&upscale=2&progressive=1"
            # Always. A reply can be committed while this request is on its way.
            self._asks, self._joined = self._asks + 1, 0
            buf_qs += f"&idle={self._spare_idle()}&ask={self._asks}"
            self._behind = 0.0  # the renderer counts from here
            if not self.speaking_hint and (short := self._idle_target_frames() - ahead) > 0:
                buf_qs += f"&want={short}"
            if self.caller_talks():
                buf_qs += "&caller=1"
            if self._live_world_mode:
                buf_qs += f"&pictures={sum(map(self._pictured, self.frame_q))}"
            if self._unshown:
                buf_qs += f"&dropped={self._unshown}"
                self._unshown = 0
            return ((self._speak_gen, self._scene_gen, self._barge_gen, self._flush_gen),
                    asyncio.ensure_future(self._http.get(f"{self.engine_url}/v1/live/next_chunk{buf_qs}")))

        asked = None
        while True:
            resp = None
            try:
                if asked is None:
                    if not await self._room_for_more():
                        if not self.has_active_viewers():
                            generation = None  # the next call begins anew
                        continue
                    asked = ask(self._ahead())
                (speak_gen, scene_gen, barge_gen, flush_gen), request = asked
                asked = None
                resp = await request
                if resp.status != 200:
                    await asyncio.sleep(0.10)
                    continue
                side = int(resp.headers.get("x-sparklive-side", VIDEO_W))
                if side not in (512, 1024):
                    raise ValueError("Unsupported Glitter frame size")
                self.output_side = side
                frame_bytes = side * side * 3
                detail_ms = float(resp.headers.get("x-glitter-detail-ms", 0))
                kernel_ms = float(resp.headers.get("x-glitter-detail-kernel-ms", 0))
                read_start = time.monotonic()
                hdr_scene_gen = int(resp.headers.get("x-sparklive-scene-gen", "0") or 0)
                hdr_chunk_f = int(resp.headers.get("x-sparklive-chunk-frames", "0") or 0)
                hdr_live_world = resp.headers.get("x-sparklive-live-world", "")
                hdr_trans_ms = int(resp.headers.get("x-sparklive-transition-ms", "0") or 0)
                hdr_barge_aborted = resp.headers.get("x-sparklive-barge-aborted", "0") == "1"
                # Before any other await. The sender must not run past the new seam.
                await self._join(int(resp.headers.get("x-sparklive-drop-idle", 0)))
                if hdr_barge_aborted:
                    self.pull_chunks_total += 1
                    continue
                header = await resp.content.readexactly(16)
                flags, rgb_len, pcm_len = struct.unpack_from("<III", header, 4)
                progressive = header[:4] == b"SAL2"
                if progressive:
                    if (not self._detail or not (flags & 1) or side != 1024 or
                            not 11 * frame_bytes <= rgb_len <= 64 * frame_bytes or
                            pcm_len > 64 * PCM44_SAMPLES_PER_FRAME * 2):
                        raise ValueError("Invalid progressive speech header")
                    # One audio resample for the entire block, just as with SAL1.
                    blob = await resp.content.readexactly(pcm_len + frame_bytes)
                elif header[:4] == b"SAL1":
                    blob = await resp.read()
                    if len(blob) != rgb_len + pcm_len:
                        raise ValueError("Invalid SAL1 lengths")
                else:
                    raise ValueError("Unknown live media packet")
                read_ms = (time.monotonic() - read_start) * 1000
                self.pull_chunks_total += 1
                # Ensure previous chunk's pipelined tail finished and appended before pushing new head (strict FIFO!)
                if self._tail_task is not None:
                    await asyncio.wait({self._tail_task})  # cut short or not. Stopping this loop still stops it here
                    self._tail_task = None
                scene_changed_on_engine = False
                if hdr_scene_gen > 0:
                    prev_eg = self._engine_scene_gen
                    self._engine_scene_gen = hdr_scene_gen
                    scene_changed_on_engine = (prev_eg > 0 and hdr_scene_gen != prev_eg)
                    if scene_changed_on_engine:
                        self._pending_async_scene = False
                        self._scene_fade_owed = hdr_trans_ms > 0
                    if hdr_chunk_f > 0:
                        lw_opt = (hdr_live_world == "1") if hdr_live_world in ("0", "1") else None
                        self.note_engine_chunk_frames(hdr_chunk_f, live_world=lw_opt)
                is_speaking = bool(flags & 1)
                voiced = int(resp.headers.get("x-sparklive-voice-block", 0)) if is_speaking else 0
                if is_speaking and self._live_world_mode and self._barge_gen != barge_gen:
                    is_speaking, pcm_len = False, 0  # interrupted: its pictures still follow
                if rgb_len == 0 and pcm_len == 0:
                    continue
                if self._flush_gen != flush_gen:
                    continue
                n_frames = rgb_len // frame_bytes
                silenced = is_speaking and n_frames > 0 and self._finishing > 0 and self._barge_gen != barge_gen
                if silenced:
                    n_frames, is_speaking, barge_gen = self._still_plays(n_frames), False, self._barge_gen
                # Drop any stale pre-barge-in talking chunk that was already in flight across barge-in!
                if self._cut_in_flight(barge_gen, is_speaking, n_frames):
                    continue
                # Drop a stale silent chunk that was already in flight when a scene switch occurred
                if not is_speaking and scene_gen != self._scene_gen and not scene_changed_on_engine:
                    continue
                # A place changes to a new shot of itself behind the pictures already queued.
                new_shot = (hdr_trans_ms > 0 and rgb_len > 0 and self._live_world_mode and not scene_changed_on_engine
                            and not self._scene_fade_owed and not self._trans_pending_cut)
                if new_shot:
                    hdr_trans_ms = 0
                # Determine frame-accurate transition for THIS chunk's Frame 0 (`head[0]`):
                cut_trans_ms = 0
                if not is_speaking and self._trans_pending_barge and self._barge_gen == barge_gen:
                    self._trans_pending_barge = False
                    cut_trans_ms = max(80, min(600, hdr_trans_ms if hdr_trans_ms > 0 else self._barge_trans_ms))
                elif is_speaking and self._trans_pending_barge and self._barge_gen == barge_gen:
                    # User interrupted and immediately resumed speaking before an idle chunk arrived:
                    # apply a crisp 120 ms crossfade directly into the new reply!
                    self._trans_pending_barge = False
                    cut_trans_ms = max(80, min(320, hdr_trans_ms if hdr_trans_ms > 0 else 120))
                if scene_changed_on_engine or self._scene_fade_owed:
                    self._trans_pending_cut = False
                    self._force_scene_pull = False
                    if self._scene_fade_owed:
                        cut_trans_ms = DREAM_FADE_MS
                elif self._trans_pending_cut and scene_gen == self._scene_gen:
                    if hdr_scene_gen == 0 or hdr_trans_ms > 0:
                        self._trans_pending_cut = False
                        self._force_scene_pull = False
                        if hdr_trans_ms > 0:
                            cut_trans_ms = max(cut_trans_ms, max(80, min(1500, hdr_trans_ms)))
                        elif self._trans_dur > 0.0:
                            cut_trans_ms = max(cut_trans_ms, max(80, min(1500, int(round(self._trans_dur * 1000.0)))))
                elif hdr_trans_ms > 0 and cut_trans_ms == 0:
                    cut_trans_ms = max(80, min(1500, hdr_trans_ms))
                if cut_trans_ms > 0:
                    self._idle_loop_frames.clear()
                    self._idle_ping_idx = 0
                    self._idle_ping_dir = -1
                    if self.frame_q:
                        self.frame_q = deque((f for f in self.frame_q if f.is_speaking), maxlen=self.frame_q.maxlen)
                entering_speech = is_speaking and self._drop_silent_on_next_speech
                if entering_speech:
                    self._drop_silent_on_next_speech = False
                    dropped_silent = self._trim_speech_queue()
                    self._idle_trimmed += dropped_silent
                    if (cut_trans_ms == 0 and (self._used_idle_pingpong or dropped_silent > 2)
                            and (self._legacy_handoff or self._active_chunk_frames != 24 or self._live_world_mode)):
                        cut_trans_ms = 100 if self._active_chunk_frames < 32 else 120
                if is_speaking or self._speak_gen == speak_gen:
                    self.speaking_hint = is_speaking
                onset_carry = None
                check_delayed = False
                frames_rgb = None
                if rgb_len % frame_bytes or pcm_len % 2:
                    raise ValueError("Incomplete RGB frame or audio sample")
                if rgb_len == 0:
                    n_frames = -(-pcm_len // (2 * PCM44_SAMPLES_PER_FRAME))
                if rgb_len > 0:
                    self.detail_ms += detail_ms
                    self.detail_kernel_ms += kernel_ms
                    self.detail_read_ms += read_ms
                    self.detail_frames += n_frames
                    self.detail_profiled_frames += int(resp.headers.get("x-glitter-detail-frames", 0))
                    received = 1 if progressive else n_frames
                    arr = np.frombuffer(blob, dtype=np.uint8, count=received * frame_bytes,
                                        offset=pcm_len if progressive else 0)
                    frames_rgb = arr.reshape(received, side, side, 3)
                    if is_speaking and n_frames >= 24:
                        self.note_engine_chunk_frames(n_frames)
                # Only align contiguous FlashHead blocks. Never bridge across
                # a scene switch, dropped idle tail, overlay or interruption.
                stamp = (barge_gen, flush_gen)
                studio = (self._active_chunk_frames == 24 and not self._live_world_mode
                          and not self._has_overlay_media() and frames_rgb is not None)
                if generation != stamp or cut_trans_ms or scene_changed_on_engine or not studio:
                    idle_end = speech_end = correction = previous = motion = last_clip = None
                generation = stamp
                if studio and self._legacy_handoff:
                    original = frames_rgb
                    clip = resp.headers.get("x-sparklive-clip", "")
                    switching = (is_speaking != (speech_end is not None) or clip != last_clip)
                    if switching:
                        motion = correction = None
                    if (enabled and self._keep_motion_window and previous is not None
                            and (switching or motion is not None) and (not is_speaking or n_frames >= 11)):
                        # Follow the velocity of the actual decoded clip, including
                        # a partial idle or the end of a generated settle. A carry
                        # belongs to this performance only.
                        frames_rgb, motion = await loop.run_in_executor(
                            self._encode_pool, join_speech if is_speaking else join,
                            previous, speech_end if speech_end is not None else idle_end, frames_rgb, motion
                        )
                        if switching and frames_rgb is not original:
                            self._motion_matches += 1
                    last_clip = clip
                    if frames_rgb is not original:
                        # Never apply the old pose reset on top of a velocity match.
                        correction = None
                    elif is_speaking:
                        correction = None
                        if idle_end is not None and self._keep_motion_window:
                            frames_rgb, onset_carry = await loop.run_in_executor(
                                self._encode_pool, align_head, idle_end, frames_rgb, n_frames
                            )
                            check_delayed = progressive and frames_rgb is original
                        elif speech_end is not None:
                            frames_rgb, onset_carry = await loop.run_in_executor(
                                self._encode_pool, align_continuation, speech_end, frames_rgb, n_frames
                            )
                    elif speech_end is not None or correction is not None:
                        frames_rgb, correction = await loop.run_in_executor(
                            self._encode_pool, release_slice, speech_end, correction, frames_rgb
                        )
                    if stamp != (self._barge_gen, self._flush_gen):
                        idle_end = speech_end = correction = previous = motion = last_clip = None
                        continue
                    if frames_rgb is not original:
                        if is_speaking:
                            self._onset_corrections += 1
                        elif speech_end is not None:
                            self._settle_corrections += 1
                    previous = frames_rgb[-2].copy() if enabled and len(frames_rgb) >= 2 else None
                    speech_end = frames_rgb[-1].copy() if is_speaking else None
                    idle_end = frames_rgb[-1].copy() if not is_speaking else None
                off = 0 if progressive else rgb_len
                p44 = (
                    np.frombuffer(blob, dtype=np.int16, count=pcm_len // 2, offset=off).copy()
                    if pcm_len > 0 and not silenced
                    else np.zeros(0, dtype=np.int16)
                )
                need_jpeg = bool(self.ws_clients) or not self.last_jpeg
                need_webrtc = bool(self.video_subscribers)
                keep_rgb_until = min(n_frames, ((cut_trans_ms + 39) // 40) + 2) if cut_trans_ms > 0 else 0
                p48_all = (
                    await loop.run_in_executor(self._encode_pool, resample_i16_44k_to_48k, p44)
                    if (p44.size > 0 and (need_webrtc or any(not c.paired and c.pcm_rate != SRC_SR for c in self.ws_clients.values())))
                    else np.zeros(0, dtype=np.int16)
                )
                first_n = 1 if progressive else min(FIRST_BATCH_FRAMES, n_frames)
                # Micro-batch the first (~6 ms) so Frame 0 hits the wire immediately, then
                # overlap encoding the remaining frames IN PARALLEL with Glitter's next GPU chunk!
                head = await loop.run_in_executor(
                    self._encode_pool,
                    prepare_frame_slice,
                    frames_rgb,
                    p44,
                    p48_all,
                    0,
                    first_n,
                    is_speaking,
                    need_jpeg,
                    need_webrtc,
                    keep_rgb_until,
                )
                if is_speaking and head and p44.size:
                    target_bytes = max(n_frames, -(-p44.size // PCM44_SAMPLES_PER_FRAME)) * 2 * PCM44_SAMPLES_PER_FRAME
                    raw_voice = p44.tobytes()
                    head[0].block_voice = raw_voice + bytes(max(0, target_bytes - len(raw_voice)))
                if cut_trans_ms > 0 and head:
                    head[0].transition_ms = cut_trans_ms
                    head[0].clear_overlay_on_show = True
                    head[0].new_scene = self._scene_fade_owed
                elif new_shot and head:
                    head[0].transition_ms, head[0].new_scene = DREAM_FADE_MS, True
                if (self._cut_in_flight(barge_gen, is_speaking, n_frames)
                        or progressive and stamp != (self._barge_gen, self._flush_gen)):
                    continue
                if self._flush_gen == flush_gen:
                    if entering_speech and studio and not cut_trans_ms and head and self.has_live_rgb:
                        self._idle_trimmed += self._retire_still_tail()
                    self._enqueue(head, voiced)
                    self._scene_fade_owed = False
                    if head:
                        self._broadcast_wake.set()
                    if progressive:
                        # Keep this response open until the tail is drained. Never
                        # admit pre-interruption frames back into the new call.
                        prior_tail = frames_rgb[-1] if studio and self._legacy_handoff else None
                        i = first_n
                        # The next block takes nearly as long to make as this one plays, so it is asked for right away.
                        ahead = self._ahead() + n_frames - i
                        if self.force_speech_pulls > 0 or ahead < self._speak_target_frames():
                            self.force_speech_pulls = max(0, self.force_speech_pulls - 1)
                            asked = ask(ahead)
                        while i < n_frames:
                            count = min(4, n_frames - i)
                            started = time.monotonic()
                            raw = await resp.content.readexactly(count * frame_bytes)
                            self.detail_read_ms += (time.monotonic() - started) * 1000
                            part = np.frombuffer(raw, np.uint8).reshape(count, side, side, 3)
                            if motion is not None:
                                part, motion = await loop.run_in_executor(
                                    self._encode_pool, join, None, None, part, motion
                                )
                            elif onset_carry is not None:
                                part, onset_carry = await loop.run_in_executor(
                                    self._encode_pool, settle_slice, None, onset_carry, part
                                )
                            elif check_delayed and i == first_n:
                                delayed, onset_carry = await loop.run_in_executor(
                                    self._encode_pool, align_delayed_onset, frames_rgb[-1], part, n_frames - i
                                )
                                if delayed is not part:
                                    self._onset_corrections += 1
                                    part = delayed
                            batch = await loop.run_in_executor(
                                self._encode_pool, prepare_frame_slice, part,
                                p44[i * PCM44_SAMPLES_PER_FRAME:],
                                p48_all[i * 2 * OPUS_SAMPLES_PER_PKT:], 0, count, is_speaking,
                                need_jpeg, need_webrtc, max(0, keep_rgb_until - i)
                            )
                            if self._flush_gen != flush_gen or self._barge_gen != barge_gen and not self._finishing:
                                self._cut_in_flight(barge_gen, True, n_frames - i)
                                break
                            if self._barge_gen != barge_gen:
                                n_frames, is_speaking, barge_gen = i + self._still_plays(n_frames - i), False, self._barge_gen
                                p44, p48_all = p44[:0], p48_all[:0]
                                self._mute(batch)
                                del batch[n_frames - i:]
                            self._enqueue(batch, voiced)
                            self._broadcast_wake.set()
                            if studio and self._legacy_handoff and i + count == n_frames:
                                # A 3 + 5*4 + 1 delivery still has a penultimate frame.
                                previous = (part[-2] if count >= 2 else prior_tail).copy() if enabled else None
                                speech_end = part[-1].copy()
                            prior_tail = part[-1]
                            i += count
                    elif first_n < n_frames:
                        self._pending_tail_frames = n_frames - first_n
                        self._tail_speaking = is_speaking
                        self._tail_task = asyncio.create_task(
                            _finish_tail(
                                frames_rgb,
                                p44,
                                p48_all,
                                first_n,
                                n_frames,
                                is_speaking,
                                need_jpeg,
                                need_webrtc,
                                barge_gen,
                                flush_gen,
                                scene_gen,
                                keep_rgb_until,
                                voiced,
                            )
                        )
            except asyncio.CancelledError:
                if self._tail_task is not None:
                    self._tail_task.cancel()
                    self._tail_task = None
                if asked is not None:
                    asked[1].cancel()
                raise
            except Exception as exc:
                idle_end = speech_end = correction = generation = previous = motion = last_clip = None
                print(f"[Gateway] pull error: {exc}", flush=True)
                await asyncio.sleep(0.20)
            finally:
                if resp is not None:
                    resp.release()

    def _scene_on_stage(self, scene: str) -> str:
        """The scene viewers see. The engine is ahead of it by the pictures already queued."""
        if scene == self._shown_scene or self._scene_waits >= SCENE_WAITS or not self.has_active_viewers():
            self._shown_scene, self._scene_waits = scene, 0
        else:
            self._scene_waits += 1
        return self._shown_scene

    async def _telemetry_loop(self):
        assert self._http is not None
        while True:
            try:
                switches = self.switches
                async with self._http.get(f"{self.engine_url}/health", timeout=aiohttp.ClientTimeout(total=4.0)) as r:
                    if r.status == 200:
                        told = await r.json()
                        if switches != self.switches:  # asked before the switch: it may still name who left
                            told["entity"] = self.telemetry.get("entity")
                        self.telemetry = told
                        self.telemetry["shown_scene"] = self._scene_on_stage(str(self.telemetry.get("active_scene") or ""))
                        self.telemetry["buf_frames"] = len(self.frame_q)
                        self.telemetry["webrtc_peers"] = len(self.pcs)
                        self.telemetry["ws_viewers"] = len(self.ws_clients)
                        self.telemetry["video_active"] = self.has_active_viewers()
                        self.telemetry["pull_chunks_total"] = self.pull_chunks_total
                        self.telemetry["idle_trim_frames_total"] = self._idle_trimmed
                        self.telemetry["idle_hold_frames_total"] = self._idle_holds
                        self.telemetry["speech_gap_frames_total"] = self.speech_gap_frames_total
                        tel_cf = int(self.telemetry.get("chunk_frames") or 0)
                        if tel_cf > 0 and tel_cf != self._active_chunk_frames:
                            tel_lw = self.telemetry.get("live_world")
                            self.note_engine_chunk_frames(
                                tel_cf,
                                live_world=(bool(tel_lw) if tel_lw is not None else None),
                            )
                        tel_sg = int(self.telemetry.get("scene_gen") or 0)
                        if tel_sg > 0 and self._engine_scene_gen > 0 and tel_sg != self._engine_scene_gen:
                            self._force_scene_pull = True
                            self._pull_wake.set()
                        if self.telemetry.get("state") == "speaking":
                            self.speaking_hint = True
                        msg = json.dumps({"type": "telemetry", **self.telemetry})
                        for dc in list(self.datachannels):
                            if dc.readyState == "open":
                                try:
                                    dc.send(msg)
                                except Exception:
                                    pass
                        for ws, client in list(self.ws_clients.items()):
                            if not ws.closed:
                                client.enqueue(False, msg)
                            else:
                                self.unregister_ws_client(ws)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            seen = self.telemetry
            painting = seen.get("dream_staging") and seen.get("active_scene") == seen.get("shown_scene")
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._tel_wake.wait(),
                                       2.5 if not self.has_active_viewers() else 0.1 if painting else 1.0)
            self._tel_wake.clear()


AtlasMediaHub = GlitterMediaHub  # backward-compatible alias


if ENABLE_WEBRTC:
    class GlitterVideoTrack(MediaStreamTrack):
        kind = "video"

        def __init__(self, hub: GlitterMediaHub):
            super().__init__()
            self.hub = hub
            self.q: deque[np.ndarray] = deque(maxlen=6)
            self._shown: np.ndarray | None = None
            self._pts = 0
            self._t0 = _media_time()

        def stop(self):
            self.hub.video_subscribers.pop(id(self.q), None)
            self.hub._standby_if_no_viewers()
            super().stop()

        async def recv(self):
            if not self._pts and self.readyState == "live":
                # Not before it is taken: a connection that never comes about would hold up everybody else.
                self.hub.video_subscribers[id(self.q)] = self.q
                self.hub._pull_wake.set()
                for _ in range(100):  # a call opens on a live picture. Until then the page shows the portrait
                    if self.q or self.hub.has_live_rgb:
                        break
                    await asyncio.sleep(.02)
            await _keep_time(self, VIDEO_FPS, 1)
            await _wait_for_pair(self.q)
            if self.q or self._shown is None:
                self._shown = self.q.popleft() if self.q else self.hub.last_rgb
            arr = self._shown
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            side = VIDEO_W * (2 if self.hub._detail else 1)
            if frame.width < side:  # her first picture may be a still. With another size the encoder starts over
                frame = frame.reformat(side, side)
            frame.pts = self._pts
            frame.time_base = fractions.Fraction(1, VIDEO_FPS)
            self._pts += 1
            return frame

    class GlitterAudioTrack(MediaStreamTrack):
        kind = "audio"

        def __init__(self, hub: GlitterMediaHub):
            super().__init__()
            self.hub = hub
            self.q: deque[np.ndarray] = deque(maxlen=12)
            self._pts = 0
            self._t0 = _media_time()

        def stop(self):
            self.hub.audio_subscribers.pop(id(self.q), None)
            self.hub._standby_if_no_viewers()
            super().stop()

        async def recv(self):
            if not self._pts and self.readyState == "live":
                self.hub.audio_subscribers[id(self.q)] = self.q
            await _keep_time(self, OPUS_SR, OPUS_SAMPLES_PER_PKT)
            await _wait_for_pair(self.q)
            pcm = self.q.popleft() if self.q else np.zeros(OPUS_SAMPLES_PER_PKT, dtype=np.int16)
            frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = OPUS_SR
            frame.pts = self._pts
            frame.time_base = fractions.Fraction(1, OPUS_SR)
            self._pts += OPUS_SAMPLES_PER_PKT
            return frame


# --- Entity Portrait Endpoint Helpers ---
_PORTRAIT_CACHE: dict[str, tuple[str, int, int, bytes, str, str]] = {}


def _sanitize_entity_slug(raw: str | None) -> str:
    slug = re.sub(r"[^a-z0-9_-]", "", (raw or "").strip().lower())
    if slug.endswith("-rig"):
        slug = slug[:-4]
    return slug or "default"


def _portrait_search_roots(repo_root: Path, extra_roots: list[Path] | None = None) -> list[Path]:
    roots: list[Path] = list(extra_roots or [])
    for env_key in ("SPARKLIVE_PACKS_DIR", "SPARKLIVE_ASSETS_DIR"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            roots.append(Path(raw))
    state_raw = (os.environ.get("SPARKLIVE_STATE_DIR") or "").strip()
    if state_raw:
        roots.append(Path(state_raw) / "avatars")
    banks_raw = (os.environ.get("SPARKLIVE_BANKS_DIR") or "").strip()
    if banks_raw:
        roots.append(Path(banks_raw).parent)
    app_root = Path(__file__).resolve().parent.parent
    roots.append(app_root)
    roots.append(repo_root)
    seen: set[str] = set()
    unique: list[Path] = []
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def _find_entity_portrait_path(repo_root: Path, entity: str, extra_roots: list[Path] | None = None) -> Path | None:
    slug = _sanitize_entity_slug(entity)
    candidates: list[Path] = []
    for root in _portrait_search_roots(repo_root, extra_roots=extra_roots):
        base: list[Path] = [
            root / slug / "portrait.png",
            root / slug / "portrait.jpg",
            root / slug / "home.png",
            root / f"{slug}-avatar" / "identity" / "home.png",
            root / f"{slug}-avatar" / "identity" / "home.jpg",
            root / "sparklive" / "avatars" / f"{slug}-avatar" / "identity" / "home.png",
            root / "avatars" / f"{slug}-avatar" / "identity" / "home.png",
            root / f"{slug}_expr" / "home.png",
            root / f"{slug}_expr" / "home.jpg",
            root / "portraits" / f"{slug}_home_1080.png",
            root / "portraits" / f"{slug}_home.png",
            root / "portraits" / f"{slug}.png",
            root / "portraits" / f"{slug}.jpg",
            root / "portraits" / "moods" / f"{slug}_warm.png",
        ]
        portraits_dir = root / "portraits"
        if portraits_dir.is_dir():
            for p in sorted(portraits_dir.glob(f"{slug}_base_*.png")):
                base.insert(6, p)
            for p in sorted(portraits_dir.glob(f"{slug}_base_*.jpg")):
                base.insert(6, p)
        candidates.extend(base)
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        except OSError:
            continue
    return None


def _load_entity_portrait(
    repo_root: Path, entity: str, extra_roots: list[Path] | None = None
) -> tuple[bytes, str, str] | None:
    slug = _sanitize_entity_slug(entity)
    path = _find_entity_portrait_path(repo_root, slug, extra_roots=extra_roots)
    if path is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    cached = _PORTRAIT_CACHE.get(slug)
    if cached and cached[0] == str(path) and cached[1] == st.st_mtime_ns and cached[2] == st.st_size:
        return cached[3], cached[4], cached[5]
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    ctype = mimetypes.guess_type(path.name)[0] or "image/png"
    _PORTRAIT_CACHE[slug] = (str(path), st.st_mtime_ns, st.st_size, raw, ctype, sha256)
    return raw, ctype, sha256


HTTPS_KEY = web.AppKey("sparklive_https", dict) if hasattr(web, "AppKey") else "sparklive_https"
SEAT_HUB_KEY = web.AppKey("sparklive_seat_hub", object) if hasattr(web, "AppKey") else "_seat_hub"


def https_context(tls_dir: Path) -> ssl.SSLContext:
    """The certificate the HTTPS port serves: `cert.pem` and `key.pem` in the state folder's `tls/`.

    Put your own pair there to use it. With none, a self-signed pair is made: a browser asks once before
    it trusts one, and then gives the page the microphone, which it never does over plain http from
    another computer."""
    cert, key = tls_dir / "cert.pem", tls_dir / "key.pem"
    if cert.exists() != key.exists():  # half of somebody's pair: never write over it
        raise FileNotFoundError(f"{tls_dir} holds only one of cert.pem and key.pem; put both there, or neither")
    if not cert.exists():
        import ipaddress

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        host = socket.gethostname() or "sparklive"
        private = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, host[:64])])
        names = [x509.DNSName(host), x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
        now = datetime.now(timezone.utc)
        made = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(private.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName(names), critical=False)
            .sign(private, hashes.SHA256())
        )
        tls_dir.mkdir(parents=True, exist_ok=True)
        pem = serialization.Encoding.PEM
        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(private.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        cert.write_bytes(made.public_bytes(pem))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


async def serve(app: web.Application, host: str, port: int, https_port: int, tls_dir: Path) -> None:
    """Serve the gateway on its plain port and, when asked, on an HTTPS port as well.

    The plain port stays as it was for this box, native apps and the command line. If HTTPS cannot be
    offered the gateway still starts: calls work, and only the microphone from another computer is lost."""
    runner = web.AppRunner(app, handle_signals=True)
    await runner.setup()
    try:
        if https_port:  # first: once the plain port answers, /health already says whether HTTPS opened
            try:
                await web.TCPSite(runner, host, https_port, ssl_context=https_context(tls_dir)).start()
                app[HTTPS_KEY]["port"] = https_port
                print(f"[gateway] https://{host}:{https_port} (certificate in {tls_dir})", flush=True)
            except Exception as exc:
                print(f"[gateway] no HTTPS on port {https_port}: {exc}", flush=True)
        if private := int(os.environ.get("SPARKLIVE_PRIVATE_PORT") or 0):
            await web.TCPSite(runner, "127.0.0.1", private).start()
            print(f"[gateway] private calls on 127.0.0.1:{private}", flush=True)
        await web.TCPSite(runner, host, port).start()
        print(f"[gateway] http://{host}:{port}", flush=True)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def create_app(
    engine_url: str,
    web_root: Path,
    *,
    admin_token: str | None = None,
    state_dir: Path | None = None,
    avatars_root: Path | None = None,
    seat_urls: list[str] | tuple[str, ...] | None = None,
    _seat_index: int = 0,
    _shared: dict | None = None,
) -> web.Application:
    repo_root_path = Path(__file__).resolve().parent.parent
    repo_root_str = str(repo_root_path)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from gateway.pack_sync import PACK_SYNC_KEY, mount_pack_sync_routes
    from gateway.session_auth import (
        AUTH_CTX_KEY,
        REQ_MANAGER_KEY,
        SessionAuthManager,
        make_auth_middleware,
        mount_session_auth_routes,
    )

    resolved_state_dir = (
        Path(state_dir)
        if state_dir is not None
        else Path(os.environ.get("SPARKLIVE_STATE_DIR") or (repo_root_path / "state"))
    )
    resolved_avatars_root = (
        Path(avatars_root)
        if avatars_root is not None
        else Path(os.environ.get("SPARKLIVE_PACKS_DIR") or (resolved_state_dir / "avatars"))
    )
    resolved_admin_token = (
        os.environ.get("SPARKLIVE_ADMIN_TOKEN", "")
        if admin_token is None
        else str(admin_token)
    )
    auth_manager = SessionAuthManager(admin_token=resolved_admin_token)
    extra_portrait_roots = [resolved_avatars_root]

    hub = GlitterMediaHub(engine_url)
    if os.environ.get("SPARKLIVE_ECHO_GUARD", "1") != "0":
        from gateway.echo import PlaybackEchoGuard
        hub.echo_guard = PlaybackEchoGuard()
    engine_url = engine_url.rstrip("/")
    voice_bridge_key = None
    from bridge.call_contract import PRIVATE_CALL
    from bridge.minds import MindStore
    # Outside optional route handling: a damaged registration must fail closed at startup.
    mind_store = _shared["mind_store"] if _shared else MindStore(resolved_state_dir, avatars_root=resolved_avatars_root)
    managed = mind_store.registry.bound
    seat_entries: list[dict] = []

    def stage_allowed(slug, *, replace=False):
        if not managed:
            return True
        current = hub.telemetry.get("entity")
        if replace and slug in managed:
            return False
        if current == slug or not (current in managed or slug in managed):
            return True
        return not in_call()

    def in_call():
        session = app.get(voice_bridge_key) if voice_bridge_key is not None else None
        return bool(session and (session.call_clients or session._http_active or session._call_owner or session._turn_lock.locked()))

    motion_manager_key = None
    avatar_restore_key: Any = "sparklive_avatar_restore"
    avatars_gone_key: Any = "sparklive_avatars_gone"

    async def _maybe_auto_forge(app_ref: web.Application, slug_hint: str = "") -> None:
        if motion_manager_key is None or motion_manager_key not in app_ref:
            return
        mgr = app_ref[motion_manager_key]
        if not mgr.auto_forge_enabled or hub.has_active_viewers():
            return
        try:
            assert hub._http is not None
            async with hub._http.get(f"{engine_url}/health", timeout=aiohttp.ClientTimeout(total=4.0)) as r:
                if r.status != 200:
                    return
                data = await r.json()
            caps = data.get("capabilities") or {}
            if not (caps.get("motion_forge") or caps.get("ltx_video")):
                return
            slug = _sanitize_entity_slug(slug_hint or str(data.get("entity") or ""))
            if slug:
                await mgr.ensure_standard_motions(slug, background=True)
        except Exception:
            pass

    async def on_startup(app_ref):
        await hub.start()
        asyncio.create_task(_maybe_auto_forge(app_ref), name="sparklive-startup-auto-forge")
        if motion_manager_key is not None and motion_manager_key in app_ref:
            asyncio.get_running_loop().run_in_executor(None, app_ref[motion_manager_key].read_rests)

    async def on_cleanup(app_ref):
        if motion_manager_key is not None and motion_manager_key in app_ref:
            app_ref[motion_manager_key].close()
        await hub.stop()

    async def index(_req):
        return web.FileResponse(
            web_root / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    async def offer(req):
        if not ENABLE_WEBRTC:
            return web.json_response({"ok": False, "error": "WebRTC disabled; use /ws/stream"}, status=503)
        params = await req.json()
        hub._peer_seq += 1
        pid = hub._peer_seq
        t0 = time.monotonic()
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        hub.pcs.add(pc)
        hub._peer_tasks[pc] = set()
        v_track = GlitterVideoTrack(hub)
        a_track = GlitterAudioTrack(hub)
        hub._webrtc_av_pairs[pid] = (v_track.q, a_track.q)
        closed = False

        async def cleanup(reason: str):
            nonlocal closed
            if closed:
                return
            closed = True
            hub._webrtc_av_pairs.pop(pid, None)
            v_track.stop()
            a_track.stop()
            hub.pcs.discard(pc)
            await hub._stop_peer_tasks(pc)
            try:
                await pc.close()
            except Exception:
                pass
            print(f"[WebRTC #{pid}] closed ({reason}); active_peers={len(hub.pcs)}", flush=True)

        @pc.on("datachannel")
        def on_dc(dc):
            hub.datachannels.add(dc)

            @dc.on("message")
            def on_msg(raw):
                async def fwd():
                    try:
                        data = json.loads(raw)
                        if data.get("type") == "direct" and hub._http:
                            await hub._http.post(f"{engine_url}/v1/live/direct", json=data)
                    except Exception:
                        pass

                asyncio.create_task(fwd())

            @dc.on("close")
            def on_close():
                hub.datachannels.discard(dc)

        @pc.on("track")
        def on_track(track):
            if track.kind != "audio":
                return
            bridge_ref = app.get(voice_bridge_key) if voice_bridge_key is not None else None
            if bridge_ref is None:
                return

            async def _pump_mic():
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000) if ENABLE_WEBRTC else None
                try:
                    while not closed:
                        frame = await track.recv()
                        if resampler is not None:
                            for rf in resampler.resample(frame):
                                arr = rf.to_ndarray()
                                await bridge_ref.ingest_mic_pcm16k(arr.astype(np.int16, copy=False).tobytes())
                        else:
                            arr = frame.to_ndarray()
                            await bridge_ref.ingest_mic_pcm16k(arr.astype(np.int16, copy=False).tobytes())
                except Exception:
                    pass

            hub._start_peer_task(pc, _pump_mic, f"sparklive-mic-{pid}")

        @pc.on("connectionstatechange")
        async def on_state():
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await cleanup(f"conn={pc.connectionState}")

        @pc.on("iceconnectionstatechange")
        async def on_ice():
            if pc.iceConnectionState in ("failed", "closed"):
                await cleanup(f"ice={pc.iceConnectionState}")

        async def _ice_connect_timeout():
            await asyncio.sleep(10.0)
            if (
                not closed
                and pc.connectionState != "connected"
                and pc.iceConnectionState not in ("connected", "completed")
            ):
                await cleanup("ice_timeout")

        hub._start_peer_task(pc, _ice_connect_timeout, f"sparklive-ice-{pid}")

        try:
            video_sender = pc.addTrack(v_track)
            audio_sender = pc.addTrack(a_track)
            _pair_report_clocks(video_sender, audio_sender)
            try:
                v_caps = get_capabilities("video").codecs
                h264_first = [c for c in v_caps if c.mimeType == "video/H264"] + [
                    c for c in v_caps if c.mimeType != "video/H264"
                ]
                for tr in pc.getTransceivers():
                    if tr.kind == "video" and h264_first:
                        tr.setCodecPreferences(h264_first)
            except Exception:
                pass
            await pc.setRemoteDescription(RTCSessionDescription(sdp=params["sdp"], type=params["type"]))
            ans = await pc.createAnswer()
            await pc.setLocalDescription(ans)
            if hub._detail and os.getenv("SPARKLIVE_RTP_PACING", "1") == "1":
                _pace_video_bursts(video_sender)
            clean_sdp = filter_answer_sdp(pc.localDescription.sdp)
        except (Exception, asyncio.CancelledError):
            await cleanup("offer_failed")
            raise
        print(f"[WebRTC #{pid}] answered in {(time.monotonic()-t0)*1000:.1f} ms", flush=True)
        return web.json_response({"sdp": clean_sdp, "type": pc.localDescription.type})

    async def restore_avatar(app_ref: web.Application, slug: str) -> dict | None:
        """The engine restarted and knows only its bundled avatars: put a studio-built or synced one back."""
        if avatar_restore_key in app_ref:
            try:
                res = await asyncio.get_running_loop().run_in_executor(None, app_ref[avatar_restore_key], slug)
                if res and res.get("ok"):
                    return res
            except Exception:
                pass
        pack_ctx = app_ref.get(PACK_SYNC_KEY)
        if isinstance(pack_ctx, dict) and callable(pack_ctx.get("restore")):
            try:
                return await pack_ctx["restore"](slug)
            except Exception:
                return None
        return None

    def now_on_stage(slug: str) -> None:
        """A switch took. The bridge reads who is on stage from the telemetry, which is next read from
        the engine up to half a second from now: a turn in that gap must not go to the avatar who left."""
        if slug:
            hub.telemetry["entity"] = slug
            hub.switches += 1
        hub.flush_media_queues()

    async def ws_switch(app_ref: web.Application, payload: dict) -> bool:
        """A native client's switch, with the same care the web page's gets."""
        slug = str(payload.get("entity") or "")
        if not stage_allowed(slug) or not hub._http:
            return False
        async with hub._http.post(f"{engine_url}/v1/live/switch", json=payload) as r:
            took = r.status == 200
        if not took:
            took = bool((await restore_avatar(app_ref, slug) or {}).get("ok"))
        if took and private_keys:
            async with hub._http.get(f"{engine_url}/health") as resp:
                took = resp.status == 200 and (await resp.json()).get("entity") == slug
        if took:
            now_on_stage(slug)
        return took

    async def ws_stream(req):
        # No aiohttp PING/PONG heartbeat: 25 fps binary writes + WS_SEND_TIMEOUT_SECS
        # already detect dead peers without tripping URLSessionWebSocketTask's 7.5s PONG race.
        ws = web.WebSocketResponse(heartbeat=None, max_msg_size=1024 * 1024)
        await ws.prepare(req)
        # Disable Nagle's algorithm so 40 ms paired A/V frames leave immediately
        try:
            sock = req.transport.get_extra_info("socket") if req.transport else None
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

        req_rate = int(req.query.get("pcm_rate", str(OPUS_SR)))
        rate = SRC_SR if req_rate == SRC_SR else OPUS_SR
        paired = req.query.get("paired", "0") in ("1", "true", "yes")
        auth_ctx = req.get(AUTH_CTX_KEY)
        private = req.get(PRIVATE_CALL)  # chosen and checked before it got here
        bound_entity = auth_ctx.entity if (auth_ctx is not None and not auth_ctx.is_admin) else None
        req_entity = req.query.get("entity", "").strip().lower() or (bound_entity or "")
        if not private and req_entity and req_entity != str(hub.telemetry.get("entity", "")).lower() and hub._http:
            try:
                await ws_switch(req.app, {"entity": req_entity})
            except Exception:
                pass
        session_guard = None
        if private:
            async def check_grant():
                while not ws.closed:
                    await asyncio.sleep(1)
                    if not private():
                        await ws.close(code=1008)
                        return

            session_guard = asyncio.create_task(check_grant())
        client = hub.register_ws_client(ws, pcm_rate=rate, paired=paired)
        client.ahead = paired and req.query.get("ahead") in ("1", "2")
        client.voice_ahead = client.ahead and req.query["ahead"] == "2"
        print(
            f"[WS] viewer connected from {req.remote} (rate={rate}, paired={paired}, entity={req_entity or 'current'}); ws_viewers={len(hub.ws_clients)}",
            flush=True,
        )
        try:
            if not req_entity and hub.last_jpeg:
                if paired:
                    pkt = struct.pack("<BIBI", 0x03, hub.frame_seq, 0, 0) + hub.last_jpeg
                    client.enqueue(True, pkt)
                else:
                    client.enqueue(True, b"\x01" + hub.last_jpeg)
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT and hub._http:
                    try:
                        data = json.loads(msg.data)
                        mtype = data.get("type")
                        if private and data.get("entity", bound_entity) != bound_entity and mtype != "switch":
                            continue
                        if mtype == "direct":
                            await hub._http.post(f"{engine_url}/v1/live/direct", json=data)
                            if data.get("gesture"):
                                hub.trim_idle_for_gesture()
                        elif mtype == "barge_in":
                            hub.silence_audio_queues()
                            await hub._http.post(f"{engine_url}/v1/live/barge_in")
                        elif mtype == "switch" and data.get("entity"):
                            target_ent = _sanitize_entity_slug(str(data.get("entity") or ""))
                            if bound_entity and target_ent != bound_entity:
                                await ws.send_json({
                                    "type": "error",
                                    "error": "entity_scope_violation",
                                    "allowed_entity": bound_entity,
                                    "requested_entity": target_ent,
                                })
                            elif not private and target_ent not in private_keys:
                                await ws_switch(req.app, data)
                    except Exception:
                        pass
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                    break
        finally:
            if session_guard:
                session_guard.cancel()
                await asyncio.gather(session_guard, return_exceptions=True)
            hub.unregister_ws_client(ws)
            print(
                f"[WS] viewer closed (code={ws.close_code}, err={ws.exception()}); ws_viewers={len(hub.ws_clients)}",
                flush=True,
            )
        return ws

    async def proxy_post(req: web.Request, target_path: str):
        body = await req.read()
        if managed and target_path == "/v1/live/register_entity":
            raise web.HTTPConflict(text="Use an authorized pack installation")
        if managed and target_path in ("/v1/live/switch", "/v1/live/entity"):
            try:
                switch = json.loads(body)
                slug = switch.get("entity")
            except (ValueError, AttributeError):
                raise web.HTTPBadRequest()
            if not isinstance(slug, str) or not stage_allowed(slug):
                raise web.HTTPConflict(text="End the active call before switching")
        if target_path == "/v1/live/barge_in":
            hub.silence_audio_queues()
            if not hub.has_active_viewers():
                body = b'{"standby":true}'
        qs = f"?{req.query_string}" if req.query_string else ""
        assert hub._http is not None
        fwd_headers = {"Content-Type": req.headers.get("Content-Type", "application/json")}
        for hk in (
            "x-lloom-request-class",
            "x-sparklive-bank",
            "x-enntity-entity",
            "x-enntity-purpose",
            "x-client-name",
        ):
            hv = req.headers.get(hk)
            if hv:
                fwd_headers[hk] = hv
        is_speech_onset_post = target_path in ("/v1/live/commit_staged", "/v1/live/speak", "/v1/live/play_pcm", "/v1/live/preset", "/v1/presence/turn")
        prefill_marked = hub.begin_speech_prefill() if is_speech_onset_post else False
        try:
            async with hub._http.post(
                f"{engine_url}{target_path}{qs}",
                data=body,
                headers=fwd_headers,
            ) as r:
                if target_path == "/v1/live/stage_speak" and r.headers.get("X-SparkLive-Stage") == "ready":
                    # Prefill can be committed while Drama is producing the first block.
                    reply = web.StreamResponse(status=r.status, headers={
                        "X-SparkLive-Stage": "ready", "Content-Type": "application/json"})
                    await reply.prepare(req)
                    async for block in r.content.iter_any():
                        await reply.write(block)
                    await reply.write_eof()
                    return reply
                if r.content_type == "text/event-stream":
                    sresp = web.StreamResponse(
                        status=r.status,
                        headers={
                            "Content-Type": "text/event-stream",
                            "Cache-Control": "no-cache",
                            "Access-Control-Allow-Origin": "*",
                        },
                    )
                    try:
                        await sresp.prepare(req)
                        async for chunk in r.content.iter_any():
                            if chunk:
                                await sresp.write(chunk)
                        await sresp.write_eof()
                    except (ConnectionResetError, aiohttp.ClientConnectionResetError, asyncio.CancelledError):
                        pass
                    return sresp
                raw = await r.read()
                status = r.status
                if target_path in ("/v1/live/scene", "/v1/live/world", "/v1/live/dream") and status in (200, 202) and voice_bridge_key in req.app:
                    req.app[voice_bridge_key].note_scene(body)
                if target_path in ("/v1/live/switch", "/v1/live/entity") and status != 200:
                    try:
                        wanted = str(json.loads(body.decode("utf-8")).get("entity") or "")
                    except Exception:
                        wanted = ""
                    restored = await restore_avatar(req.app, wanted)
                    if restored and restored.get("ok"):
                        raw, status = json.dumps(restored).encode("utf-8"), 200
                if target_path in ("/v1/live/switch", "/v1/live/entity", "/v1/live/register_entity") and status == 200:
                    try:
                        parsed_req = json.loads(body.decode("utf-8")) if body else {}
                        sw_ent = str(parsed_req.get("entity") or "")
                    except Exception:
                        sw_ent = ""
                    if target_path in ("/v1/live/switch", "/v1/live/entity"):
                        now_on_stage(sw_ent)
                    asyncio.create_task(_maybe_auto_forge(req.app, sw_ent))
                elif target_path == "/v1/live/direct" and r.status == 200 and (b'"gesture"' in body or b'"mood"' in body):
                    hub.trim_idle_for_gesture()
                    try:
                        asked = json.loads(body)
                        gesture = asked.get("gesture")
                    except (ValueError, AttributeError):
                        gesture = ""
                    # The engine plays a gesture it has. One it does not have is learned here first.
                    if gesture and isinstance(gesture, str) and voice_bridge_key in req.app:
                        call_bridge = req.app[voice_bridge_key]
                        call_bridge._track_aux(call_bridge.perform(
                            str(hub.telemetry.get("entity") or ""), gesture, str(asked.get("description") or "")[:600]))
                elif target_path in ("/v1/scenes/compile", "/v1/live/scene", "/v1/live/world", "/v1/live/dream", "/v1/live/wake", "/v1/live/perform", "/v1/live/video_engine") and status == 202:
                    hub.note_async_scene_staging()
                elif target_path in ("/v1/scenes/compile", "/v1/live/scene", "/v1/live/world", "/v1/live/dream", "/v1/live/wake", "/v1/live/perform", "/v1/live/video_engine") and status == 200:
                    live_world_flag: bool | None = None
                    activated_now = True
                    resp_scene_gen = 0
                    is_seamless_fh_gesture = False
                    try:
                        parsed_resp = json.loads(raw.decode("utf-8")) if raw else {}
                        if "live_world" in parsed_resp:
                            live_world_flag = bool(parsed_resp.get("live_world"))
                        elif parsed_resp.get("active_video_engine") == "flashhead":
                            live_world_flag = False
                        if "activated" in parsed_resp:
                            activated_now = bool(parsed_resp.get("activated"))
                        elif "ready_now" in parsed_resp:
                            activated_now = bool(parsed_resp.get("ready_now"))
                        resp_scene_gen = int(parsed_resp.get("scene_gen") or 0)
                        if target_path == "/v1/live/perform" and resp_scene_gen == 0 and (
                            parsed_resp.get("seamless_flashhead") or parsed_resp.get("already_exists")
                        ):
                            is_seamless_fh_gesture = True
                        cf = int(parsed_resp.get("chunk_frames") or 0)
                        if cf > 0:
                            hub.note_engine_chunk_frames(cf, live_world=live_world_flag)
                    except Exception:
                        pass
                    if is_seamless_fh_gesture:
                        hub._pending_async_scene = False
                        hub.trim_idle_for_gesture()
                    elif activated_now:
                        # Do NOT prematurely fade an active overlay back to FlashHead — let
                        # `head[0].clear_overlay_on_show` dissolve directly from the overlay
                        # into Frame 0 of the new live scene!
                        hub.begin_scene_transition(
                            fade_ms=320,
                            live_world=live_world_flag,
                            engine_scene_gen=resp_scene_gen,
                        )
                elif (is_speech_onset_post and r.status == 200 and
                      (target_path != "/v1/live/commit_staged" or json.loads(raw).get("committed") is True)):
                    prefill_marked = False
                    hub.trim_idle_for_speech_onset()
                resp = web.Response(status=status, body=raw, content_type=r.content_type)
                for k in (
                    "x-sparklive-ms-per-frame",
                    "x-sparklive-rt-factor",
                    "x-sparklive-video-ms",
                    "x-glitter-chunk-ms",
                    "x-lloom-error-code",
                    "retry-after",
                    "retry-after-ms",
                ):
                    if k in r.headers:
                        resp.headers[k] = r.headers[k]
                return resp
        except (ConnectionResetError, aiohttp.ClientConnectionResetError, asyncio.CancelledError):
            return web.Response(status=499)
        finally:
            if prefill_marked:
                hub.end_speech_prefill()

    portrait_repo_root = Path(__file__).resolve().parent.parent.parent

    async def live_overlay(req: web.Request):
        ctype = (req.content_type or "").lower()
        caption = ""
        fade_ms = 450
        duration_sec = 0.0
        fit = "contain"
        if "application/json" in ctype:
            try:
                body = await req.json()
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
            if str(body.get("video_b64") or "").strip():
                return await _apply_video_overlay_json(body)
            b64 = str(body.get("image_b64") or "").strip()
            if not b64:
                return web.json_response({"ok": False, "error": "image_b64 or video_b64 is required"}, status=400)
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64, validate=False)
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_base64"}, status=400)
            caption = str(body.get("caption") or "").strip()
            fade_ms = int(body.get("fade_ms", 450))
            duration_sec = float(body.get("duration_sec", 0.0) or 0.0)
            fit = "cover" if str(body.get("fit") or "contain").lower() == "cover" else "contain"
        else:
            raw_bytes = await req.read()
            if not raw_bytes:
                return web.json_response({"ok": False, "error": "empty image body"}, status=400)
            caption = str(req.query.get("caption") or "").strip()
            fade_ms = int(req.query.get("fade_ms", "450"))
            duration_sec = float(req.query.get("duration_sec", "0") or 0.0)
            fit = "cover" if str(req.query.get("fit") or "contain").lower() == "cover" else "contain"
        try:
            loop = asyncio.get_running_loop()
            rgb, jpg = await loop.run_in_executor(hub._encode_pool, decode_overlay_image, raw_bytes, fit, hub.output_side)
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"invalid_image: {exc}"}, status=400)
        hub.set_overlay(rgb, jpg, caption=caption, fade_ms=fade_ms, duration_sec=duration_sec)
        return web.json_response({"ok": True, "overlay": hub.overlay_status(), "fade_ms": fade_ms, "duration_sec": duration_sec, "fit": fit})

    async def _apply_video_overlay_json(body: dict) -> web.Response:
        b64 = str(body.get("video_b64") or "").strip()
        if not b64:
            return web.json_response({"ok": False, "error": "video_b64 is required"}, status=400)
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64, validate=False)
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_base64"}, status=400)
        caption = str(body.get("caption") or "").strip()
        fade_ms = int(body.get("fade_ms", 350))
        duration_sec = float(body.get("duration_sec", 0.0) or 0.0)
        fit = "contain" if str(body.get("fit") or "cover").lower() == "contain" else "cover"
        loop_vid = bool(body.get("loop", False))
        include_audio = bool(body.get("audio", True))
        return await _decode_and_set_video_overlay(
            raw_bytes,
            caption=caption,
            fade_ms=fade_ms,
            duration_sec=duration_sec,
            fit=fit,
            loop_vid=loop_vid,
            include_audio=include_audio,
        )

    async def _decode_and_set_video_overlay(
        raw_bytes: bytes,
        *,
        caption: str,
        fade_ms: int,
        duration_sec: float,
        fit: str,
        loop_vid: bool,
        include_audio: bool,
    ) -> web.Response:
        try:
            loop = asyncio.get_running_loop()
            decoded = await loop.run_in_executor(
                hub._encode_pool,
                lambda: decode_overlay_video(raw_bytes, fit=fit, include_audio=include_audio, side=hub.output_side),
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"invalid_video: {exc}"}, status=400)
        hub.set_video_overlay(
            decoded["frames_jpeg"],
            decoded["pcm44_frames"],
            decoded["pcm48_frames"],
            caption=caption,
            fade_ms=fade_ms,
            loop=loop_vid,
            duration_sec=duration_sec,
            has_audio=decoded["has_audio"],
        )
        return web.json_response(
            {
                "ok": True,
                "overlay": hub.overlay_status(),
                "frames": decoded["frames"],
                "duration_s": decoded["duration_s"],
                "has_audio": decoded["has_audio"],
                "fade_ms": fade_ms,
                "fit": fit,
                "loop": loop_vid,
            }
        )

    async def live_overlay_video(req: web.Request):
        ctype = (req.content_type or "").lower()
        if "application/json" in ctype:
            try:
                body = await req.json()
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
            return await _apply_video_overlay_json(body)
        raw_bytes = await req.read()
        if not raw_bytes:
            return web.json_response({"ok": False, "error": "empty video body"}, status=400)
        caption = str(req.query.get("caption") or "").strip()
        fade_ms = int(req.query.get("fade_ms", "350"))
        duration_sec = float(req.query.get("duration_sec", "0") or 0.0)
        fit = "contain" if str(req.query.get("fit") or "cover").lower() == "contain" else "cover"
        loop_vid = str(req.query.get("loop") or "0").lower() in ("1", "true", "yes")
        include_audio = str(req.query.get("audio") or "1").lower() not in ("0", "false", "no")
        return await _decode_and_set_video_overlay(
            raw_bytes,
            caption=caption,
            fade_ms=fade_ms,
            duration_sec=duration_sec,
            fit=fit,
            loop_vid=loop_vid,
            include_audio=include_audio,
        )

    async def live_overlay_clear(req: web.Request):
        fade_ms = 450
        if req.method == "POST" and "application/json" in (req.content_type or "").lower():
            try:
                body = await req.json()
                fade_ms = int(body.get("fade_ms", 450))
            except Exception:
                pass
        elif req.query.get("fade_ms"):
            try:
                fade_ms = int(req.query.get("fade_ms", "450"))
            except Exception:
                pass
        hub.clear_overlay(fade_ms=fade_ms)
        return web.json_response({"ok": True, "overlay": hub.overlay_status(), "fade_ms": fade_ms})

    async def live_portrait(req: web.Request):
        entity = _sanitize_entity_slug(req.query.get("entity") or str(hub.telemetry.get("entity") or "default"))
        loaded = _load_entity_portrait(portrait_repo_root, entity, extra_roots=extra_portrait_roots)
        if loaded is None:
            return web.json_response({"ok": False, "error": f"portrait not found for {entity}"}, status=404)
        raw, ctype, sha256 = loaded
        etag = f'"{sha256}"'
        inm = (req.headers.get("If-None-Match") or "").strip()
        inm_clean = inm[2:].strip() if inm.startswith("W/") else inm
        inm_clean = inm_clean.strip('"')
        cache_ctrl = "public, max-age=31536000, immutable" if req.query.get("v") else "public, max-age=300, must-revalidate"
        headers = {
            "ETag": etag,
            "X-Portrait-Sha256": sha256,
            "X-Portrait-Entity": entity,
            "Cache-Control": cache_ctrl,
            "Access-Control-Allow-Origin": "*",
        }
        if inm_clean and (inm_clean == sha256 or inm_clean == sha256[:12]):
            return web.Response(status=304, headers=headers)
        return web.Response(status=200, body=raw, content_type=ctype, headers=headers)

    async def live_snapshot(req: web.Request):
        inc_ov = str(req.query.get("include_overlay", "0")).strip().lower() in ("1", "true", "yes")
        pull_idle = str(req.query.get("pull_if_idle", "1")).strip().lower() not in ("0", "false", "no")
        fmt = str(req.query.get("format", "json")).strip().lower()
        snap = await hub.capture_live_snapshot(include_overlay=inc_ov, pull_if_idle=pull_idle)
        if snap is None or not snap.get("jpeg"):
            return web.json_response(
                {"ok": False, "camera_off": True, "error": "no live camera frame available"},
                status=404,
            )
        if fmt in ("jpeg", "jpg", "image"):
            return web.Response(
                status=200,
                body=snap["jpeg"],
                content_type="image/jpeg",
                headers={
                    "Cache-Control": "no-store",
                    "X-Snapshot-Source": snap["source"],
                    "X-Snapshot-Captured-At": snap["captured_at"],
                    "Access-Control-Allow-Origin": "*",
                },
            )
        return web.json_response(
            {
                "ok": True,
                "mime_type": "image/jpeg",
                "width": snap["width"],
                "height": snap["height"],
                "captured_at": snap["captured_at"],
                "source": snap["source"],
                "entity": str(hub.telemetry.get("entity") or "default"),
                "mood": str(hub.telemetry.get("mood") or ""),
                "overlay_active": snap["overlay_active"],
                "jpeg_base64": base64.b64encode(snap["jpeg"]).decode("ascii"),
            }
        )

    async def health(req: web.Request):
        try:
            assert hub._http is not None
            async with hub._http.get(f"{engine_url}/health", timeout=aiohttp.ClientTimeout(total=3.0)) as r:
                data = await r.json()
                data["buf_frames"] = len(hub.frame_q)
                data["webrtc_peers"] = len(hub.pcs)
                data["ws_viewers"] = len(hub.ws_clients)
                data["video_active"] = hub.has_active_viewers()
                data["overlay"] = hub.overlay_status()
                data["pull_chunks_total"] = hub.pull_chunks_total
                data["live_detail"] = {
                    "side": hub.output_side, "frames": hub.detail_frames,
                    "profiled_frames": hub.detail_profiled_frames,
                    "kernel_ms": round(hub.detail_kernel_ms, 3),
                    "engine_ms": round(hub.detail_ms, 3),
                    "read_ms": round(hub.detail_read_ms, 3),
                }
                data["motion_matches_total"] = hub._motion_matches
                data["onset_corrections_total"] = hub._onset_corrections
                data["settle_corrections_total"] = hub._settle_corrections
                data["idle_trim_frames_total"] = hub._idle_trimmed
                data["idle_hold_frames_total"] = hub._idle_holds
                data["speech_gap_frames_total"] = hub.speech_gap_frames_total
                data["voice_alone_frames_total"] = hub.voice_alone_frames_total
                data["webrtc_enabled"] = ENABLE_WEBRTC
                data["echo_guard"] = hub.echo_guard is not None
                data["echo_suppressed_frames_total"] = hub.echo_guard.rejected_frames if hub.echo_guard else 0
                data["auth_enabled"] = auth_manager.enabled
                data["https_port"] = req.app[HTTPS_KEY]["port"]  # where a page on plain http can find the microphone
                gone = set(req.app[avatars_gone_key]() if avatars_gone_key in req.app else ())
                if private_port and not req.get(REQ_MANAGER_KEY):
                    gone |= set(private_keys)
                if gone:  # deleted in the studio (the engine holds an avatar until it restarts), or private
                    data["available_entities"] = [e for e in data.get("available_entities") or [] if e not in gone]
                active_ent = _sanitize_entity_slug(req.query.get("entity") or str(data.get("entity") or "default"))
                # Only publish validated register names. Voice samples and transcripts stay local.
                policy = voice_profiles.get(active_ent)
                if policy:
                    from studio.delivery import RECIPE
                    data["voice_delivery"] = {"entity": active_ent, "recipe": RECIPE,
                                              "registers": sorted(policy[0]), "warm_cues": sorted(policy[1])}
                portraits_map = {}
                for cand_ent in list(data.get("available_entities") or []) + [active_ent]:
                    slug = _sanitize_entity_slug(str(cand_ent))
                    if slug in portraits_map:
                        continue
                    loaded = _load_entity_portrait(portrait_repo_root, slug, extra_roots=extra_portrait_roots)
                    if loaded is not None:
                        _, _, sha = loaded
                        portraits_map[slug] = {
                            "url": f"/v1/live/portrait?entity={slug}&v={sha[:12]}",
                            "sha256": sha,
                        }
                if portraits_map:
                    data["portraits"] = portraits_map
                if active_ent in portraits_map:
                    data["portrait_url"] = portraits_map[active_ent]["url"]
                    data["portrait_sha256"] = portraits_map[active_ent]["sha256"]
                if _seat_index == 0 and seat_entries:
                    data["seats"] = _snapshot_seats(
                        fallback_entities=list(data.get("available_entities") or [])
                    )
                return web.json_response(data)
        except Exception:
            # the gateway is up before the engine: `sparklive up` reads the HTTPS port from this answer
            return web.json_response({"ok": False, "state": "booting", "https_port": req.app[HTTPS_KEY]["port"]}, status=503)

    async def proxy_get(req: web.Request, target_path: str):
        qs = f"?{req.query_string}" if req.query_string else ""
        assert hub._http is not None
        async with hub._http.get(f"{engine_url}{target_path}{qs}") as r:
            raw = await r.read()
            return web.Response(status=r.status, body=raw, content_type=r.content_type)

    @web.middleware
    async def cors_middleware(req: web.Request, handler):
        # Minds, keys and avatars are changed by this box's own page, never by a page from another site
        # that a browser on this network happens to have open. Apps that are not browsers send no such header.
        # Over plain http a browser says only where the page came from: `Origin`, on every request that
        # changes something.
        site, origin = req.headers.get("Sec-Fetch-Site"), req.headers.get("Origin")
        elsewhere = site == "cross-site" or (site is None and origin is not None and urlsplit(origin).netloc != req.host)
        if elsewhere and req.method not in ("GET", "HEAD") and req.path.startswith(("/v1/mind/", "/v1/studio/", "/v1/live/canvas")):
            return web.json_response({"ok": False, "error": "Only this box's own page may change it."}, status=403)
        if req.method == "OPTIONS":
            return web.Response(
                status=204,
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, Authorization, X-SparkLive-Admin-Token, X-SparkLive-Session-Token, X-SparkLive-Entity, X-SparkLive-Pack-Sha256",
                },
            )
        resp = await handler(req)
        if not isinstance(resp, web.WebSocketResponse):
            resp.headers.setdefault("Access-Control-Allow-Origin", "*")
        return resp

    def _strip_data_uri_b64(val: str) -> str:
        s = str(val or "").strip()
        if s.startswith("data:") and "," in s:
            return s.split(",", 1)[1].strip()
        return s

    async def proxy_images(req: web.Request, default_dst: str):
        """OpenAI-compatible /v1/images/generations & /v1/images/edits adapter for Glitter Qwen-Image.

        Supports:
          - Standard JSON text-to-image (/v1/images/generations)
          - Inline JSON single/multi-reference edits (`image` / `images` data URIs or base64)
          - Standard OpenAI multipart/form-data edits (`image` / `image[]` uploads)
        """
        assert hub._http is not None
        ctype = (req.content_type or "").lower()
        dst = default_dst
        payload: dict = {}
        if ctype.startswith("multipart/"):
            reader = await req.multipart()
            imgs_b64: list[str] = []
            while True:
                part = await reader.next()
                if part is None:
                    break
                name = str(part.name or "").strip()
                if name in ("image", "image[]", "images", "images[]"):
                    raw = await part.read(decode=False)
                    if raw:
                        imgs_b64.append(base64.b64encode(raw).decode("ascii"))
                else:
                    val = (await part.text()).strip()
                    if not val:
                        continue
                    if name in ("width", "height", "steps", "seed", "resolution"):
                        try:
                            payload[name] = int(val)
                        except ValueError:
                            pass
                    else:
                        payload[name] = val
            if len(imgs_b64) == 1:
                payload["image_b64"] = imgs_b64[0]
            elif len(imgs_b64) > 1:
                payload["images_b64"] = imgs_b64
            dst = "/v1/images/edits" if imgs_b64 else "/v1/images/generations"
        else:
            raw_body = await req.read()
            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
            inline_imgs: list[str] = []
            if isinstance(payload.get("images"), list):
                inline_imgs.extend(_strip_data_uri_b64(x) for x in payload.pop("images") if str(x or "").strip())
            if isinstance(payload.get("image"), str) and payload.get("image").strip():
                inline_imgs.insert(0, _strip_data_uri_b64(payload.pop("image")))
            if inline_imgs:
                if len(inline_imgs) == 1 and not payload.get("images_b64"):
                    payload["image_b64"] = inline_imgs[0]
                else:
                    existing = list(payload.get("images_b64") or [])
                    payload["images_b64"] = inline_imgs + [_strip_data_uri_b64(x) for x in existing]
                dst = "/v1/images/edits"
            elif payload.get("image_b64") or payload.get("images_b64"):
                if payload.get("image_b64"):
                    payload["image_b64"] = _strip_data_uri_b64(payload["image_b64"])
                if isinstance(payload.get("images_b64"), list):
                    payload["images_b64"] = [_strip_data_uri_b64(x) for x in payload["images_b64"] if str(x or "").strip()]
                dst = "/v1/images/edits"
        try:
            async with hub._http.post(
                f"{engine_url}{dst}",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=300.0),
            ) as r:
                raw = await r.read()
                return web.Response(
                    status=r.status,
                    body=raw,
                    content_type=r.content_type or "application/json",
                )
        except (ConnectionResetError, aiohttp.ClientConnectionResetError, asyncio.CancelledError):
            return web.Response(status=499)

    key_file = os.environ.get("SPARKLIVE_RUNTIME_KEYS_FILE")
    private_port = int(os.environ.get("SPARKLIVE_PRIVATE_PORT") or 0)
    private_keys = {}
    middleware = make_auth_middleware(auth_manager)
    if key_file is not None:
        from gateway.private_calls import private_calls, read_keys
        private_keys = read_keys(key_file)
        middleware = private_calls(
            # Beside a page nobody administers the private port, so nobody knows its token.
            SessionAuthManager(secrets.token_urlsafe(32)) if private_port else auth_manager,
            private_keys, ws_switch, port=private_port, page=middleware,
            on_stage=lambda: str(hub.telemetry.get("entity") or ""), in_call=in_call, clear=hub.clear_viewers)
    if _seat_index == 0:
        app = web.Application(
            client_max_size=256 * 1024 * 1024,
            middlewares=[cors_middleware, middleware],
        )
        app[HTTPS_KEY] = {"port": 0}  # set by serve() once the HTTPS port is up
        voice_profiles = {}
    else:
        # Sub-app mounted at /s/<idx> inherits parent app middlewares (CORS + auth).
        app = web.Application(client_max_size=256 * 1024 * 1024)
        app[HTTPS_KEY] = _shared["https_state"]
        voice_profiles = _shared["voice_profiles"]
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    def refresh_pack(slug):
        _PORTRAIT_CACHE.pop(slug, None)
        bank = resolved_avatars_root / slug / "voice_ref.json"
        if not bank.is_file() or not bank.resolve().is_relative_to(resolved_avatars_root.resolve()):
            return
        from studio.delivery import profile
        policy = profile(bank, pack_entity=slug)
        if policy:
            voice_profiles[slug] = policy
        else:
            voice_profiles.pop(slug, None)

    if _seat_index == 0:
        mount_session_auth_routes(app, auth_manager)
        mount_pack_sync_routes(
            app,
            avatars_root=resolved_avatars_root,
            stage_allowed=stage_allowed,
            engine_url=engine_url,
            get_http_session=lambda: hub._http,
            on_pack_updated=refresh_pack,
        )
        app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/live/portrait", live_portrait)
    app.router.add_get("/v1/live/snapshot", live_snapshot)
    app.router.add_post("/v1/live/overlay", live_overlay)
    app.router.add_post("/v1/live/overlay_video", live_overlay_video)
    app.router.add_post("/v1/live/overlay/clear", live_overlay_clear)
    app.router.add_delete("/v1/live/overlay", live_overlay_clear)
    app.router.add_get("/ws/stream", ws_stream)
    app.router.add_post("/offer", offer)
    for gpath in (
        "/v1/models",
        "/v1/limits",
        "/v1/sparkles",
        "/v1/live/state",
        "/v1/live/entities",
        "/v1/live/presets",
        "/v1/live/dynamic_pack",
        "/v1/live/motion_clips",
        "/v1/live/ltx_prompts",
    ):
        app.router.add_get(gpath, lambda req, d=gpath: proxy_get(req, d))
    routes = [
        ("/api/speak", "/v1/live/speak"),
        ("/api/preset", "/v1/live/preset"),
        ("/api/switch", "/v1/live/switch"),
        ("/api/mode", "/v1/live/mode"),
        ("/api/barge-in", "/v1/live/barge_in"),
        ("/v1/live/direct", "/v1/live/direct"),
        ("/v1/live/gesture", "/v1/live/gesture"),
        ("/v1/live/register_entity", "/v1/live/register_entity"),
        ("/v1/live/encode_anchor", "/v1/live/encode_anchor"),
        ("/v1/live/warm_voice_registers", "/v1/live/warm_voice_registers"),
        ("/v1/live/video_engine", "/v1/live/video_engine"),
        ("/v1/live/forge_gesture", "/v1/live/forge_gesture"),
        ("/v1/live/perform", "/v1/live/perform"),
        ("/v1/live/scene", "/v1/live/scene"),
        ("/v1/live/world", "/v1/live/world"),
        ("/v1/live/dream", "/v1/live/dream"),
        ("/v1/live/wake", "/v1/live/wake"),
        ("/v1/live/encode_prompt", "/v1/live/encode_prompt"),
        ("/v1/live/ltx_prompts", "/v1/live/ltx_prompts"),
        ("/v1/live/render_avatar_video", "/v1/live/render_avatar_video"),
        ("/v1/scenes/compile", "/v1/scenes/compile"),
        ("/v1/sparkles/load", "/v1/sparkles/load"),
        ("/v1/sparkles/unload", "/v1/sparkles/unload"),
        ("/v1/sparkles/prefetch", "/v1/sparkles/prefetch"),
        ("/v1/systemone", "/v1/systemone"),
        ("/v1/score", "/v1/score"),
        ("/v1/embeddings", "/v1/embeddings"),
        ("/v1/chat/warm", "/v1/chat/warm"),
        ("/v1/chat/interrupt", "/v1/chat/interrupt"),
        ("/v1/chat/completions", "/v1/chat/completions"),
        ("/v1/videos/generations", "/v1/videos/generations"),
        ("/v1/presence/turn", "/v1/presence/turn"),
        ("/v1/audio/speech", "/v1/audio/speech"),
        ("/v1/audio/transcriptions", "/v1/audio/transcriptions"),
        ("/v1/audio/encode", "/v1/audio/encode"),
        ("/v1/live/video_chunk", "/v1/live/video_chunk"),
        ("/v1/live/stage_speak", "/v1/live/stage_speak"),
        ("/v1/live/commit_staged", "/v1/live/commit_staged"),
        ("/v1/live/cancel_staged", "/v1/live/cancel_staged"),
        ("/v1/live/speak", "/v1/live/speak"),
        ("/v1/live/play_pcm", "/v1/live/play_pcm"),
        ("/v1/live/barge_in", "/v1/live/barge_in"),
        ("/v1/live/interrupt", "/v1/live/interrupt"),
        ("/v1/live/switch", "/v1/live/switch"),
        ("/v1/live/entity", "/v1/live/entity"),
        ("/v1/live/mode", "/v1/live/mode"),
    ]
    async def proxy_thought(req: web.Request, target_path: str):
        """An answer the asker has given up on is not made: reading its prompt would put the call's own out of the way."""
        answer = asyncio.ensure_future(proxy_post(req, target_path))
        try:
            while not answer.done():
                if req.transport is None or req.transport.is_closing():
                    answer.cancel()
                await asyncio.wait((answer,), timeout=0.05)
        finally:
            answer.cancel()
        return web.Response(status=499) if answer.cancelled() else answer.result()

    for src, dst in routes:
        forward = proxy_thought if dst.startswith("/v1/chat/") else proxy_post
        app.router.add_post(src, lambda req, d=dst, f=forward: f(req, d))
    app.router.add_post("/v1/images/generations", lambda req: proxy_images(req, "/v1/images/generations"))
    app.router.add_post("/v1/images/edits", lambda req: proxy_images(req, "/v1/images/edits"))

    # Serve the embeddable zero-dep browser SDK (`/sdk/web/*.js`) with no-store so reloads
    # immediately pick up A/V playback and barge-in client updates without hard-refreshing.
    sdk_web_dir = repo_root_path / "sdk" / "web"
    if _seat_index == 0 and sdk_web_dir.is_dir():
        for sdk_js in sdk_web_dir.glob("*.js"):
            app.router.add_get(
                f"/sdk/web/{sdk_js.name}",
                lambda _req, p=sdk_js: web.FileResponse(
                    p,
                    headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
                ),
            )
        app.router.add_static("/sdk/web", sdk_web_dir)

    # Mount Avatar Studio (`/studio`, `/v1/studio/*`) on seat 0, and Voice-Call Bridge on every seat.
    if _seat_index == 0:
        try:
            from studio.api import AVATAR_RESTORE_KEY, AVATARS_GONE_KEY, DELIVERY_KEY, MOTION_MANAGER_KEY, mount_studio_routes

            motion_manager_key = MOTION_MANAGER_KEY
            avatar_restore_key, avatars_gone_key = AVATAR_RESTORE_KEY, AVATARS_GONE_KEY
            mount_studio_routes(
                app,
                engine_url=engine_url,
                web_root=Path(web_root),
                is_live_active=hub.has_active_viewers,
                registry=mind_store.registry,
                hidden=private_keys if private_port else (),
            )
            voice_profiles = app[DELIVERY_KEY]
            for bank in resolved_avatars_root.glob("*/voice_ref.json"):
                slug = bank.parent.name
                if _sanitize_entity_slug(slug) == slug:
                    refresh_pack(slug)
        except Exception as exc:
            print(f"[gateway] studio routes skipped: {exc}", flush=True)
    else:
        try:
            from studio.api import AVATAR_RESTORE_KEY, AVATARS_GONE_KEY
            from studio.builder import register_avatar_live, slugify_avatar

            avatar_restore_key, avatars_gone_key = AVATAR_RESTORE_KEY, AVATARS_GONE_KEY
            eff_banks = _shared["banks_dir"]

            def _restore_seat_avatar(slug: str) -> dict | None:
                clean = slugify_avatar(slug)
                if not (eff_banks / f"{clean}_wander_bank.safetensors").is_file():
                    return None
                return register_avatar_live(engine_url, clean, eff_banks, switch_to=True)

            app[avatar_restore_key] = _restore_seat_avatar
            if _shared.get("avatars_gone"):
                app[avatars_gone_key] = _shared["avatars_gone"]
        except Exception as exc:
            print(f"[gateway] seat {_seat_index} avatar restore skipped: {exc}", flush=True)

    seat_bridge = None
    try:
        from bridge.call_session import VOICE_BRIDGE_KEY, mount_bridge_routes

        voice_bridge_key = VOICE_BRIDGE_KEY
        bridge = mount_bridge_routes(app, engine_url=engine_url, hub=hub)
        seat_bridge = bridge
        hub.caller_talks = bridge._is_user_speaking
        if _seat_index == 0:
            from bridge.minds import mount_mind_routes

            mount_mind_routes(app, bridge=bridge, store=mind_store)
            if motion_manager_key is not None and motion_manager_key in app:
                bridge.motions_for = app[motion_manager_key].inspect_entity_motions
                bridge.learn_gesture = app[motion_manager_key].learn
                bridge.forget_gesture = app[motion_manager_key].forget
                bridge.dreamt = app[motion_manager_key].dreamt
                bridge.rest_in = app[motion_manager_key].rest_in
                bridge.find_manner = app[motion_manager_key].find_manner
                bridge.voice_profiles = app[DELIVERY_KEY]
        else:
            bridge.minds = mind_store
            bridge.voice_profiles = voice_profiles
            for attr in ("motions_for", "find_manner"):
                if _shared.get(attr) is not None:
                    setattr(bridge, attr, _shared[attr])
    except Exception as exc:
        if managed:
            raise
        print(f"[gateway] bridge routes skipped: {exc}", flush=True)

    if _seat_index == 0:
        resolved_seat_urls = (
            [u.strip().rstrip("/") for u in os.environ.get("SPARKLIVE_SEAT_URLS", "").split(",") if u.strip()]
            if seat_urls is None
            else [str(u).strip().rstrip("/") for u in seat_urls if str(u or "").strip()]
        )
        eff_banks_dir = Path(os.environ.get("SPARKLIVE_BANKS_DIR") or (repo_root_path / "banks"))
        seat_entries.append({"seat": 0, "prefix": "", "hub": hub, "bridge": seat_bridge, "app": app})
        if resolved_seat_urls:
            shared_ctx = {
                "mind_store": mind_store,
                "voice_profiles": voice_profiles,
                "https_state": app[HTTPS_KEY],
                "banks_dir": eff_banks_dir,
                "avatars_gone": app.get(avatars_gone_key),
                "motions_for": getattr(seat_bridge, "motions_for", None),
                "find_manner": getattr(seat_bridge, "find_manner", None),
            }
            for idx, surl in enumerate(resolved_seat_urls, start=1):
                sub = create_app(
                    surl,
                    web_root,
                    admin_token=resolved_admin_token,
                    state_dir=resolved_state_dir,
                    avatars_root=resolved_avatars_root,
                    seat_urls=(),
                    _seat_index=idx,
                    _shared=shared_ctx,
                )
                app.add_subapp(f"/s/{idx}", sub)
                seat_entries.append(
                    {
                        "seat": idx,
                        "prefix": f"/s/{idx}",
                        "hub": sub[SEAT_HUB_KEY],
                        "bridge": sub.get(voice_bridge_key) if voice_bridge_key is not None else None,
                        "app": sub,
                    }
                )
                print(f"[gateway] mounted seat {idx} at /s/{idx} -> {surl}", flush=True)

        def _snapshot_seats(fallback_entities: list[str] | None = None) -> list[dict]:
            gone = set(app[avatars_gone_key]() if avatars_gone_key in app else ())
            bank_entities = sorted(
                p.name.removesuffix("_wander_bank.safetensors")
                for p in eff_banks_dir.glob("*_wander_bank.safetensors")
                if p.is_file()
            ) if eff_banks_dir.is_dir() else []
            out = []
            for entry in seat_entries:
                s_hub = entry["hub"]
                s_bridge = entry["bridge"]
                tel = s_hub.telemetry if isinstance(s_hub.telemetry, dict) else {}
                avail = list(dict.fromkeys(
                    [
                        e
                        for e in (
                            list(tel.get("available_entities") or [])
                            + (fallback_entities or [])
                            + bank_entities
                        )
                        if e and e not in gone
                    ]
                ))
                busy = bool(
                    s_hub.has_active_viewers()
                    or (s_bridge is not None and (s_bridge._call_owner is not None or s_bridge._turn_lock.locked()))
                )
                out.append(
                    {
                        "seat": entry["seat"],
                        "prefix": entry["prefix"],
                        "entity": str(tel.get("entity") or ""),
                        "busy": busy,
                        "online": bool(tel.get("ok") or tel.get("entity")),
                        "available_entities": avail,
                    }
                )
            return out

        async def get_seats(_req: web.Request) -> web.Response:
            return web.json_response({"ok": True, "seats": _snapshot_seats()})

        app.router.add_get("/v1/seats", get_seats)
    else:
        app[SEAT_HUB_KEY] = hub

    return app


def main():
    default_web_root = str(Path(__file__).resolve().parent.parent / "web")
    ap = argparse.ArgumentParser(description="SparkLive WebRTC/WS media gateway (Glitter Sparkles)")
    ap.add_argument(
        "--engine-url",
        "--glitter-url",
        "--atlas-url",
        dest="engine_url",
        default="http://127.0.0.1:8791",
        help="Upstream Glitter `glitter serve-avatar` HTTP base URL",
    )
    ap.add_argument(
        "--seat-url",
        dest="seat_urls",
        action="append",
        default=None,
        help="Additional Glitter seat engine URL (repeatable); mounted under /s/1, /s/2, ...",
    )
    ap.add_argument("--web-root", default=default_web_root)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument(
        "--https-port",
        type=lambda port: int(port) if port.strip().isdigit() else 0,  # "off", or left empty: no HTTPS
        default=os.environ.get("SPARKLIVE_HTTPS_PORT") or "0",
        help="Also serve HTTPS here, so browsers on other computers allow the microphone (0: off)",
    )
    args = ap.parse_args()
    tls_dir = Path(os.environ.get("SPARKLIVE_STATE_DIR") or (Path(__file__).resolve().parent.parent / "state")) / "tls"
    try:
        asyncio.run(
            serve(
                create_app(args.engine_url, Path(args.web_root), seat_urls=args.seat_urls),
                args.host,
                args.port,
                args.https_port,
                tls_dir,
            )
        )
    except (web.GracefulExit, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
