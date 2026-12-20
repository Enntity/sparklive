# SPDX-License-Identifier: Apache-2.0
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from studio.guided import configure
from studio.guided.assembly import write_movie
from studio.guided.pipeline import run
from studio.guided.reference import select_frame
from studio.motions import MotionForgeManager


def cli(*args):
    parser = argparse.ArgumentParser()
    configure(parser)
    return parser.parse_args(list(map(str, args)))


@pytest.mark.parametrize("method", ["video", "vae"])
def test_reference_preserves_original_and_applies_crop_once(tmp_path, method):
    source = tmp_path / "original"
    source.mkdir()
    output = tmp_path / "derived"
    manifest = {"home": "input.png", "framing": {"faceCrop": [0.5, 0, 1, 1]}}
    (source / "manifest.json").write_text(json.dumps(manifest))
    (source / "voice.wav").write_bytes(b"sound")
    target = np.repeat((np.indices((512, 512)).sum(0) // 32 % 2 * 128 + 60).astype("u1")[:, :, None], 3, 2)
    Image.fromarray(np.hstack((target * 0, target))).save(source / "input.png")
    args = ["reference", "--pack", source, "--output", output]
    if method == "video":
        clip = tmp_path / "listen.mp4"
        write_movie(clip, [target] * 24)
        run(cli(*args, "--video", clip))
    else:
        def roundtrip(command, *, check):
            assert command[-1] == "reference" and check
            work = Path(command[2])
            np.testing.assert_array_equal(np.fromfile(work / "portrait.rgb", "u1"), target.ravel())
            (target + 1).tofile(work / "reference.rgb")

        with patch("studio.guided.reference.subprocess.run", side_effect=roundtrip):
            run(cli(*args, "--ltx-pack", "pack"))
    updated = json.loads((output / "manifest.json").read_text())
    assert updated["studio_reference"]["method"] == method
    if method == "video":
        assert 8 <= updated["studio_reference"]["frame"] <= 11
    assert updated["framing"]["faceCrop"] == [0, 0, 1, 1]
    assert (output / "voice.wav").read_bytes() == b"sound"
    assert json.loads((source / "manifest.json").read_text()) == manifest
    assert (source / "input.png").read_bytes() == (output / "input.png").read_bytes()
    assert np.abs(np.asarray(Image.open(output / updated["home"]), float) - target).mean() < 3
    with pytest.raises(ValueError, match="original portrait"):
        run(cli("reference", "--pack", output, "--output", tmp_path / "again", "--ltx-pack", "p"))


def test_reference_rejects_short_clip_and_unrelated_video(tmp_path):
    image = np.zeros((512, 512, 3), "u1")
    for size, value in [(20, 0), (24, 255)]:
        clip = tmp_path / f"take-{size}.mp4"
        write_movie(clip, [image + value] * size)
        with pytest.raises(ValueError, match="interior"):
            select_frame(clip, image)


def test_audition_keeps_rejected_first_take(tmp_path):
    manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")
    home, trial = tmp_path / "portrait.png", tmp_path / "idle-warm.mp4"
    home.write_bytes(b"portrait")

    def request(url, payload=None, timeout=None):
        if url.endswith("/health"):
            return {"capabilities": {"motion_forge": True}}
        trial.write_bytes(b"video")
        return {"decoupled_return": True, "latent_b64": "AA=="}

    with (
        patch("studio.motions._http_json", side_effect=request) as http,
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", return_value={"frames": 120}),
        patch("studio.motions.motion_miss", return_value="too still"),
        patch("studio.motions.add_bank_clip") as install,
    ):
        result = manager.film_source_motion(home, trial, 12919, audition=True)
    assert not result["ok"] and http.call_count == 2
    take, = result["review"]["takes"]
    assert take["missed"] == "too still" and take["seed"] == 12919
    assert trial.read_bytes() == b"video"
    install.assert_not_called()


def test_audition_options(tmp_path):
    args = ["prepare", "--pack", "source", "--work", tmp_path, "--audition"]
    with pytest.raises(SystemExit):
        cli(*args, "--clips", "laugh")
    with pytest.raises(ValueError, match="Audition seed"):
        run(cli(*args, "--seed", 0))


def test_audition_cannot_finish_or_resume(tmp_path):
    from studio.guided.models import digest

    idle = tmp_path / "idle-warm.mp4"
    home = tmp_path / "home.raw"
    manifest = tmp_path / "input/manifest.json"
    manifest.parent.mkdir()
    idle.write_bytes(b"take")
    home.write_bytes(b"home")
    manifest.write_bytes(b"{}")
    job = {
        "version": 3, "audition": True, "clips": ["idle-warm", "nod"],
        "filmed": {"idle-warm": {"sha256": digest(idle)}},
        "home_sha256": digest(home), "manifest_sha256": digest(manifest), "prompts": {},
    }
    (tmp_path / "prepared.json").write_text(json.dumps(job))
    with pytest.raises(ValueError, match="preview only"):
        run(cli("finish", "--work", tmp_path, "--output", tmp_path / "release"))
    with pytest.raises(ValueError, match="cannot be resumed"):
        run(cli("render", "--work", tmp_path, "--ltx-pack", "ltx", "--resume"))
