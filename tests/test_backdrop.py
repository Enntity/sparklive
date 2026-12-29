# SPDX-License-Identifier: Apache-2.0
"""Offline tests for portrait edits and backdrop review."""

import base64
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image

from studio.api import mount_studio_routes
from studio.backdrop import edit_portrait, edit_reference, make_real
from studio.motion_review import backdrop_detail, backdrop_drift


def png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_green_screen_uses_reference_and_rejects_unchanged_or_wrong_color():
    reference = png("white")
    edited = png("green")
    with patch("studio.backdrop._http_json") as call:
        call.return_value = {"data": [{"b64_json": base64.b64encode(edited).decode()}]}
        assert edit_portrait("http://engine/", reference, "green", 42) == (edited, 42)
        url, body = call.call_args.args
        assert url == "http://engine/v1/images/edits"
        assert base64.b64decode(body["image_b64"]) == reference
        assert body["prompt"] == "just the person in front of a green screen"
        assert body["seed"] == 42
        with pytest.raises(ValueError, match="unmodified"):
            edit_portrait("http://engine", edited, "green")
        call.return_value = {"data": [{"b64_json": base64.b64encode(png("gray")).decode()}]}
        with pytest.raises(ValueError, match="green screen"):
            edit_portrait("http://engine", reference, "green")
        edit_reference("http://engine", reference, "silver earrings", 7)
        assert call.call_args.args[1]["prompt"] == "silver earrings"
        # An edit that starts from the noise its picture was made of barely changes it.
        call.return_value = {"data": [{"b64_json": base64.b64encode(edited).decode()}]}
        assert edit_portrait("http://engine", reference, "green")[1] != edit_portrait("http://engine", reference, "green")[1]


def test_a_real_portrait_keeps_the_colors_it_had():
    y, x = np.mgrid[0:1024, 0:1024] / 1024
    before = np.stack([90 + 120 * x, 80 + 110 * y, 200 - 90 * x], -1)
    before[400:600, 400:600] = 0
    pores = np.random.default_rng(1).normal(0, 6, (1024, 1024, 1))
    def encoded(rgb, side):
        out = io.BytesIO()
        Image.fromarray(rgb.clip(0, 255).astype("uint8")).resize((side, side)).save(out, format="PNG")
        return out.getvalue()
    painted = encoded(before * (0.86, 0.9, 0.93) + pores * (before > 0), 1024)
    with patch("studio.backdrop._http_json") as call:
        call.return_value = {"data": [{"b64_json": base64.b64encode(painted).decode()}]}
        raw, _ = make_real("http://engine", encoded(before, 512), 42)
    real = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(float)
    assert np.abs(real.mean((0, 1)) - before.mean((0, 1))).max() < 1.5
    assert real[450:550, 450:550].max() < 3  # and black is still black
    assert (real - before).std() > 4  # the texture is still there


def test_a_real_portrait_is_painted_large_and_in_more_steps():
    real = io.BytesIO()
    Image.new("RGB", (1024, 1024), "white").save(real, format="PNG")
    with patch("studio.backdrop._http_json") as call:
        call.return_value = {"data": [{"b64_json": base64.b64encode(real.getvalue()).decode()}]}
        raw, seed = make_real("http://engine", png("white"), 42)
        assert seed == 42 and Image.open(io.BytesIO(raw)).size == (1024, 1024)
        body = call.call_args.args[1]
        assert (body["width"], body["height"], body["steps"], body["same_face"]) == (1024, 1024, 16, True)
        call.return_value = {"data": [{"b64_json": base64.b64encode(png("green")).decode()}]}
        edit_reference("http://engine", png("white"), "silver earrings", 7)
        assert "steps" not in call.call_args.args[1]  # an engine keeps its own number


def test_bad_inputs_never_reach_engine():
    with patch("studio.backdrop._http_json") as call:
        for image, color in [(b"not an image", "green"), (png("white"), "invalid")]:
            with pytest.raises(ValueError):
                edit_portrait("http://engine", image, color)
        call.assert_not_called()


def test_side_motion_ignores_face_and_uniform_exposure():
    frames = np.zeros((24, 160, 160), dtype="f")
    frames[4:18] += 8
    frames[4:18, :, 40:120] = 128
    assert backdrop_drift(frames) == 0
    frames[4:18, ::3, :19] += 64
    assert backdrop_drift(frames) == 0
    frames[4:18, ::3, -19:] += 64
    assert backdrop_detail(frames[5]) > 2.5
    assert backdrop_drift(frames) > 5


class StudioBackdrop(AioHTTPTestCase):
    async def get_application(self):
        app = web.Application()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.busy = False
        root = Path(tmp.name)
        mount_studio_routes(
            app,
            engine_url="http://engine",
            web_root=root,
            packs_root=root / "packs",
            banks_dir=root / "banks",
            is_live_active=lambda: self.busy,
        )
        return app

    async def test_preview_only(self):
        body = {"portrait_b64": "data:image/png;base64,YWJj", "color": "pearl"}
        with patch("studio.api.edit_portrait", return_value=(b"candidate", 42)) as edit:
            request = await self.client.post("/v1/studio/backdrop", json=body)
            self.assertEqual(request.status, 200)
            self.assertEqual(base64.b64decode((await request.json())["image_b64"]), b"candidate")
            self.busy = True
            self.assertEqual((await self.client.post("/v1/studio/backdrop", json=body)).status, 409)
            edit.assert_called_once_with("http://engine", b"abc", "pearl", 0)

    async def test_make_it_real(self):
        with patch("studio.api.make_real", return_value=(b"candidate", 42)) as edit:
            request = await self.client.post("/v1/studio/backdrop", json={"portrait_b64": "YWJj", "real": True})
            self.assertEqual((await request.json())["seed"], 42)
            edit.assert_called_once_with("http://engine", b"abc", 0)
