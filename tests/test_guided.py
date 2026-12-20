# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the offline recipe. No models or portraits required."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import pytest

from studio.guided import DEFAULTS, IDLES, configure
from studio.guided.assembly import (
    aligned,
    can_reuse,
    check_joins,
    decoded,
    review,
    write_movie,
)
from studio.guided.models import verify
from studio.guided.movement import motion
from studio.guided.pipeline import run


def test_default_recipe():
    parser = argparse.ArgumentParser()
    configure(parser)
    args = parser.parse_args(
        ["prepare", "--pack", "source", "--work", "new", "--models", "models", "--prompt", "p.glit"]
    )
    assert args.clips == DEFAULTS
    for name in DEFAULTS:
        a = motion(name)
        assert a.shape == (121 if name in IDLES else 89, 8)
        np.testing.assert_allclose(a[[0, -1]], 0, atol=1e-7)
        if name in IDLES:
            assert np.ptp(a[:, 3]) > 3
            assert np.ptp(a[:, 4]) > 3
            assert 5.5 < np.ptp(a[:, 4] + a[:, 6] - 0.53 * a[:, 1]) <= 6.66
            # Weight and breath have different timing. A new portrait gets
            # a distinct performance but the same portrait and seed repeat.
            assert abs(np.corrcoef(a[:, 3], a[:, 4])[0, 1]) < 0.9
            assert not np.allclose(a, motion(name, 12917))
            np.testing.assert_array_equal(a, motion(name, 0))
            assert abs(a[:, 3].argmax() - np.argmax(abs(a[:, 2]))) > 4
    assert motion("nod")[:, 0].max() > 12
    assert np.ptp(motion("head-shake")[:, 1]) > 30
    with pytest.raises(ValueError):
        motion("missing")


def test_keeps_beat_and_returns_to_portrait():
    home = np.zeros((4, 4, 3), np.uint8)
    for n, expected in ((89, 96), (121, 120), (96, 96), (123, 144)):
        frames = np.broadcast_to(np.arange(n, dtype="u1")[:, None, None, None], (n, *home.shape))
        result = np.stack(list(aligned(frames, home)))
        assert len(result) == expected
        assert not result[[0, -1]].any()
        before = max(expected - n, 0) // 2
        np.testing.assert_array_equal(result[before + 30 : before + 60], frames[30:60])
    with pytest.raises(ValueError):
        list(aligned(frames[:20], home))


def test_cross_clip_join_checks_different_anchors():
    dark = np.zeros((3, 3, 3), np.uint8)
    light = dark + 24
    with pytest.raises(ValueError, match="a to b"):
        check_joins({"a": (dark, dark), "b": (light, light)})
    assert len(check_joins({"a": (dark, dark), "b": (dark, dark)})["a"]) == 2


def test_reuse_and_frozen_clip_gate(tmp_path):
    path = tmp_path / "test.mp4"
    home = np.full((512, 512, 3), 127, np.uint8)
    write_movie(path, (home for _ in range(48)))
    frames = list(decoded(path))
    assert can_reuse(path, frames, home)
    assert not can_reuse(path, frames, home - 80)
    with pytest.raises(ValueError, match="Motion check"):
        review(path, {"id": "idle-warm", "one_shot": False, "is_base_idle": True}, True)


def test_reject_damaged_models_without_network(tmp_path):
    (tmp_path / "depth.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        verify(tmp_path)


def test_reject_stale_render_before_invoking_native(tmp_path):
    job = {"version": 2, "clips": ["unknown"]}
    (tmp_path / "prepared.json").write_text(json.dumps(job))
    with patch("subprocess.run") as renderer, pytest.raises(ValueError, match="changed"):
        run(argparse.Namespace(guided_action="render", work=tmp_path))
    renderer.assert_not_called()


def test_only_failed_takes_are_retried_and_valid_takes_resume(tmp_path):
    from studio.guided.pipeline import render

    job = {"clips": ["idle-warm", "idle-warm-b", "nod"], "seed": 234}
    args = argparse.Namespace(work=tmp_path, renderer="renderer", ltx_pack="pack", resume=False, attempts=2)
    calls = []

    def generate(argv, check):
        calls.append(argv[5:])
        for name in argv[5:]:
            (tmp_path / (name + ".rgb")).write_text(argv[3])

    def check(work, name):
        if name == "idle-warm-b" and (work / (name + ".rgb")).read_text() == "234":
            raise ValueError("camera motion")

    with (
        patch("studio.guided.pipeline.validate_take", side_effect=check),
        patch("subprocess.run", side_effect=generate),
    ):
        render(args, job)
        assert calls == [["idle-warm", "idle-warm-b"], ["nod"], ["idle-warm-b"]]
        before = (tmp_path / "takes.json").read_text()
        args.resume = True
        render(args, job)
        assert len(calls) == 3
        assert (tmp_path / "takes.json").read_text() == before
        assert (tmp_path / "rendered.json").exists()
