# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the offline recipe. No models or portraits required."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from studio.guided import DEFAULTS, GESTURES, IDLES, configure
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
    for name in IDLES:
        with pytest.raises(ValueError, match="Unknown gesture"):
            motion(name)
    for name in GESTURES:
        a = motion(name)
        assert a.shape == (89, 3)
        np.testing.assert_allclose(a[[0, -1]], 0, atol=1e-7)
    assert motion("nod")[:, 0].max() > 12
    assert np.ptp(motion("head-shake")[:, 1]) > 30
    with pytest.raises(ValueError):
        motion("missing")


def test_keeps_beat_and_returns_to_portrait():
    home = np.zeros((32, 32, 3), np.uint8)
    for n, expected in ((89, 96), (121, 120), (96, 96), (123, 144)):
        # A real return, not a ramp ending 122 levels away from home.
        t = np.arange(n)
        values = np.minimum(t, n - t).astype("u1")
        frames = np.broadcast_to(values[:, None, None, None], (n, *home.shape))
        result = np.stack(list(aligned(frames, home)))
        assert len(result) == expected
        assert not result[0].any()
        np.testing.assert_array_equal(result[-1], frames[-2 if n == 121 else -1])
        before = max(expected - n, 0) // 2
        np.testing.assert_array_equal(result[before + 30 : before + 60], frames[30:60])
    with pytest.raises(ValueError):
        list(aligned(frames[:20], home))


def test_cross_clip_join_checks_different_anchors():
    dark = np.zeros((3, 3, 3), np.uint8)
    light = dark + 24
    with pytest.raises(ValueError, match="a to b"):
        check_joins({"a": (dark, dark), "b": (light, light)})
    with pytest.raises(ValueError, match="a to b"):
        check_joins({"a": (dark, dark), "b": (dark + 1, dark + 1)})
    assert len(check_joins({"a": (dark, dark), "b": (dark, dark)})["a"]) == 2


def test_reuse_and_frozen_clip_gate(tmp_path):
    path = tmp_path / "test.mp4"
    home = np.full((512, 512, 3), 127, np.uint8)
    write_movie(path, (home for _ in range(48)))
    frames = list(decoded(path))
    assert not can_reuse(path, frames, home)
    assert not can_reuse(path, frames, home - 80)
    with pytest.raises(ValueError, match="Motion check"):
        review(path, {"id": "idle-warm", "one_shot": False, "is_base_idle": True})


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

    job = {"clips": ["idle-warm", "head-shake", "nod"], "seed": 234}
    args = argparse.Namespace(work=tmp_path, renderer="renderer", ltx_pack="pack", resume=False, attempts=2)
    calls = []

    def generate(argv, check):
        calls.append(argv[5:])
        for name in argv[5:]:
            (tmp_path / (name + ".rgb")).write_text(argv[3])

    def check(work, name):
        if name == "head-shake" and (work / (name + ".rgb")).read_text() == "234":
            raise ValueError("camera motion")

    with (
        patch("studio.guided.pipeline.validate_take", side_effect=check),
        patch("subprocess.run", side_effect=generate),
    ):
        render(args, job)
        assert calls == [["head-shake", "nod"], ["head-shake"]]
        before = (tmp_path / "takes.json").read_text()
        args.resume = True
        render(args, job)
        assert len(calls) == 2
        assert (tmp_path / "takes.json").read_text() == before
        assert (tmp_path / "rendered.json").exists()
        (tmp_path / "nod.rgb").unlink()
        render(args, job)
        assert calls[2:] == [["nod"]]
        assert json.loads((tmp_path / "takes.json").read_text())["head-shake"] == json.loads(before)["head-shake"]


def test_offline_idle_uses_studio_without_installing_or_changing_the_active_bank(tmp_path, monkeypatch):
    from studio.motions import MotionForgeManager

    monkeypatch.setenv("SPARKLIVE_ENGINE_AVATARS_DIR", "/deployed")
    calls = []
    home = tmp_path / "portrait.png"
    home.write_bytes(b"portrait")
    trial = tmp_path / "idle-warm.mp4"
    review_log = []

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"motion_forge": True}}
        calls.append(payload)
        trial.write_bytes(b"video")
        return {
            "decoupled_return": True,
            "latent_b64": "AA==",
            "total_frames": payload["frames"],
            "gesture_frames": payload["gesture_frames"],
            "return_frames": 87,
            "bookend_frame": 84,
        }

    forge = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")
    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", side_effect=[{"frames": 120}, {"frames": 144}]),
        patch("studio.motions.motion_miss", side_effect=["held its framing", ""]),
        patch("studio.motions.add_bank_clip") as install,
    ):
        result = forge.film_source_motion(home, trial, 331, on_review=review_log.append)
        install.assert_not_called()
    assert not result["compiled"]
    assert [take["seed"] for take in review_log] == [331, 332]
    assert review_log == result["review"]["takes"]
    for body in calls:
        assert body["bank_latents"] and not body["enqueue"]
        assert body["image_path"] == str(home)
        assert body["decoupled_return"] and body["bookend_frame"] == 84
    with pytest.raises(ValueError):
        forge.film_source_motion(home, trial, 331)


@pytest.mark.parametrize("accent,keep,bridge,frames", [(False, 137, 79, 249), (True, 65, 55, 185)])
def test_studio_records_adaptive_cut_and_validates_output(tmp_path, accent, keep, bridge, frames):
    from studio.motions import MotionForgeManager, _validate_adaptive_cut

    home = tmp_path / "portrait.png"
    home.write_bytes(b"portrait")
    output = tmp_path / ("laugh.mp4" if accent else "idle-warm.mp4")
    response = dict(
        total_frames=keep + bridge, gesture_frames=keep, return_frames=bridge,
        bookend_frame=bridge - 3, performance_frames=frames, return_attempts=2,
        latent_b64="AA==", decoupled_return=True,
    )

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"motion_forge": True, "adaptive_cut": True}}
        assert payload["adaptive_cut"] and not payload["enqueue"]
        assert not {"bookend_frame", "frames", "gesture_frames", "pass_latents"}.intersection(payload)
        output.write_bytes(b"video")
        return response

    manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")
    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", return_value={"frames": keep + bridge}),
        patch("studio.motions.motion_miss", return_value=""),
    ):
        take, = manager.film_source_motion(home, output, 133)["review"]["takes"]
    assert (take["free_frames"], take["return_frames"]) == (keep, bridge)
    assert take["return_attempts"] == 2 and take["performance_frames"] == frames
    for key in ("performance_frames", "bookend_frame", "return_attempts",
                "return_frames", "gesture_frames", "total_frames"):
        with pytest.raises(RuntimeError, match="chosen cut"):
            _validate_adaptive_cut({**response, key: 0}, accent, keep + bridge)
    with pytest.raises(RuntimeError, match="chosen cut"):
        _validate_adaptive_cut(response, accent, keep + bridge - 24)


def test_adaptive_cut_retry_shortens_the_performance_without_fixing_the_cut(tmp_path):
    from studio.motions import MotionForgeManager

    home = tmp_path / "portrait.png"
    home.write_bytes(b"portrait")
    output = tmp_path / "idle-warm.mp4"
    calls = []

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"motion_forge": True, "adaptive_cut": True}}
        calls.append(payload)
        assert payload["adaptive_cut"] and "gesture_frames" not in payload
        output.write_bytes(b"video")
        compact = len(calls) == 3
        return dict(
            total_frames=144 if compact else 216, performance_frames=105 if compact else 249,
            gesture_frames=65 if compact else 137, return_frames=79, bookend_frame=76,
            return_attempts=1, latent_b64="AA==", decoupled_return=True,
        )

    manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")
    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", side_effect=[{"frames": n} for n in (216, 216, 144)]),
        patch("studio.motions.motion_miss", side_effect=["zoom", "zoom", ""]),
    ):
        manager.film_source_motion(home, output, 11)
    assert [req.get("pass_latents") for req in calls] == [None, None, 14]


def test_offline_rest_uses_spare_attempts_without_repeating_seeds(tmp_path):
    from pathlib import Path
    from studio.motions import MotionForgeManager, REST_TAKES

    home = tmp_path / "home.png"
    home.write_bytes(b"portrait")
    manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")
    seeds = []
    spare = []

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"motion_forge": True}}
        seeds.append(payload["seed"])
        Path(payload["export_mp4_path"]).write_bytes(b"test")
        return dict(decoupled_return=True, latent_b64="AA==", total_frames=payload["frames"],
                    gesture_frames=payload["gesture_frames"], return_frames=87, bookend_frame=84)

    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", side_effect=lambda _: {"frames": 120 if len(seeds) == 1 or len(seeds) % 2 == 0 else 144}),
        patch("studio.motions.motion_miss", side_effect=["", *(["zoom"] * REST_TAKES), ""]),
    ):
        manager.film_source_motion(home, tmp_path / "idle-warm.mp4", 129, spare_rest_seeds=spare)
        assert spare == [130, 131, 132]
        manager.film_source_motion(home, tmp_path / "idle-warm-b.mp4", 129, spare_rest_seeds=spare)
    assert seeds == [129, 133, 134, 135, 136, 130]
    assert spare == [131, 132]
    assert len(set(seeds + spare)) == 2 * REST_TAKES


def test_prepared_idle_cannot_change_before_finish(tmp_path):
    from studio.guided.models import digest

    path = tmp_path / "idle-warm.mp4"
    path.write_bytes(b"filmed")
    job = {"version": 3, "clips": ["idle-warm"], "filmed": {"idle-warm": {"sha256": digest(path)}}}
    (tmp_path / "prepared.json").write_text(json.dumps(job))
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="changed"):
        run(argparse.Namespace(guided_action="finish", work=tmp_path))


def test_source_idle_reviews_actual_files_without_an_intermediate_encode(tmp_path):
    from studio.guided.assembly import generated_entry, process

    pixels = np.full((24, 512, 512, 3), 127, dtype=np.uint8)
    for i in range(len(pixels)):
        pixels[i] += min(i, len(pixels) - i) * 3
    src = tmp_path / "source.mp4"
    dst = tmp_path / "done.mp4"
    with (
        patch("studio.guided.assembly.can_reuse", return_value=False),
        patch("studio.guided.assembly.check_edges", return_value=(40, 40, (pixels[0], pixels[-1]))),
        patch("studio.guided.assembly.review", return_value={"frames": 24}) as inspect,
        patch("studio.guided.assembly.write_movie", wraps=write_movie) as encode,
    ):
        process(generated_entry("idle-warm"), pixels, pixels[0], dst, True, src)
    assert [call.args[0] for call in inspect.call_args_list] == [src, dst]
    encode.assert_called_once()


def test_partial_rebuild_keeps_studio_take_history_in_the_source():
    from studio.guided.assembly import generated_entry
    from studio.source_pack import clip_metadata, source_clips

    takes = [{"seed": 321, "missed": "held its framing"}, {"seed": 322, "missed": ""}]
    entry = generated_entry("idle-warm", {"takes": takes})
    saved = next(source_clips(json.loads(json.dumps({"clips": [entry]}))))
    assert saved["review"]["takes"] == takes
    assert "review" not in clip_metadata(saved)
    assert "review" not in generated_entry("nod")


def test_face_can_fail_before_a_matching_last_frame():
    from studio.motion_review import motion_miss

    q = dict(seam_db=48, residual=0.12, face_return=0.01, zoom=0.01, held=False, motion=0.03, posture=0.04)
    for name in ("laugh", "smile"):
        assert not motion_miss(q, one_shot=True, clip_id=name)
        for change in (dict(residual=0.37), dict(face_return=0.027), dict(zoom=0.08)):
            assert motion_miss({**q, **change}, one_shot=True, clip_id=name)
    assert not motion_miss({**q, "residual": 0.37}, one_shot=True, clip_id="wave")


def test_studio_laugh_returns_in_two_passes(tmp_path):
    from studio.motions import MotionForgeManager

    home = tmp_path / "portrait.png"
    home.touch()
    clip = tmp_path / "laugh.mp4"

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"motion_forge": True}}
        assert payload["frames"] == 120 and payload["gesture_frames"] == 57
        assert payload["pass_latents"] == 10 and payload["bookend_frame"] == 60
        assert payload["decoupled_return"] and payload["tail_blend_frames"] == 10
        clip.write_bytes(b"movie")
        return dict(
            latent_b64="AA==",
            decoupled_return=True,
            total_frames=120,
            gesture_frames=57,
            return_frames=63,
            bookend_frame=60,
        )

    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", return_value={"frames": 120}),
        patch("studio.motions.motion_miss", side_effect=["settled", ""]),
    ):
        result = MotionForgeManager(
            "http://example.invalid", tmp_path, tmp_path / "banks"
        ).film_source_motion(home, clip, 123)
    assert [t["seed"] for t in result["review"]["takes"]] == [123, 124]


def test_export_and_install_selected_studio_pack(tmp_path, monkeypatch, capsys):
    import subprocess
    import sys
    from zipfile import ZipFile
    from studio.guided.bundle import export
    from studio.builder import adopt_shipped_avatars

    monkeypatch.delenv("SPARKLIVE_RUNTIME_BINDINGS", raising=False)
    folder = tmp_path / "pack"
    src = folder / "source"
    banks = folder / "banks"
    src.mkdir(parents=True)
    banks.mkdir()
    (folder / "preview.mp4").write_bytes(b"preview")
    (folder / "review.json").write_text(json.dumps({"accepted": {"nod": {"after": {"frames": 96}}}}))
    (src / "manifest.json").write_text(
        json.dumps(dict(entityId="test", home="crop.png", clips=[dict(id="nod", video="nod.mp4")]))
    )
    (src / "crop.png").write_bytes(b"portrait")
    (src / "nod.mp4").write_bytes(b"nod")
    (src / "private.txt").write_bytes(b"discard")
    (banks / "test_wander_manifest.json").write_text(
        json.dumps(dict(entity="test", clips=[dict(id="nod", num_frames_25fps=96)], pack_tier="core"))
    )
    (banks / "test_wander_bank.safetensors").write_bytes(b"latents")
    export([folder], tmp_path / "media.zip")
    assert "test has no persona" in capsys.readouterr().out
    minds = tmp_path / "profiles.json"
    for invalid in ({}, {"test": {"persona": "  "}}, {"other": {"persona": "unrelated"}}):
        minds.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="Missing persona for test"):
            export([folder], tmp_path / "invalid.zip", minds)
        assert not (tmp_path / "invalid.zip").exists()
    minds.write_text(
        json.dumps(
            {"test": {"persona": "Loves poetry", "private": "discard"}, "other": {"persona": "discard"}}
        )
    )
    out = tmp_path / "out.zip"
    export([folder], out, minds)
    with ZipFile(out) as archive:
        assert not any(b"discard" in archive.read(file) for file in archive.namelist())
        archive.extractall(tmp_path / "box")
    from studio.guided.extend import extend
    from studio.guided.install import verify as verify_export
    original = tmp_path / "box/test-avatar"
    candidate = tmp_path / "review"
    with pytest.raises(ValueError, match="additional"):
        extend(original, candidate, ["nod"], "http://unused")
    with pytest.raises(ValueError, match="additional"):
        extend(original, candidate, ["lookup-phone", "lookup-phone"], "http://unused")
    with pytest.raises(ValueError, match="outside"):
        extend(original, original / "nested", ["lookup-phone"], "http://unused")
    assert not candidate.exists()
    verify_export("test", original.parent)
    state = tmp_path / "state"
    cli = [sys.executable, str(tmp_path / "box/install.py"), "--state-dir", str(state)]
    subprocess.run([*cli, "--check", "all"], check=True)
    assert not state.exists()
    pins = state / "runtime-identities"
    pins.mkdir(parents=True)
    pin = pins / "test.pin"
    pin.touch()
    assert subprocess.run([*cli, "all"]).returncode
    pin.unlink()
    subprocess.run([*cli, "test"], check=True)
    assert json.loads((state / "minds.json").read_text())["test"]["persona"] == "Loves poetry"
    assert (state / "avatars/test-avatar/identity/home.png").read_bytes() == b"portrait"
    adopt_shipped_avatars(state / "avatars", tmp_path / "assets/banks")
    assert (tmp_path / "assets/banks/test_wander_bank.safetensors").read_bytes() == b"latents"
    assert subprocess.run([*cli, "all"]).returncode
    (tmp_path / "box/test-avatar/nod.mp4").write_bytes(b"bad")
    assert subprocess.run([*cli, "--check", "all"]).returncode


def test_only_a_weak_nod_changes_guide(tmp_path):
    from studio.guided.pipeline import render
    from studio.guided.models import digest
    from studio.motion_review import WEAK_NOD

    assert motion("nod", emphatic=True)[:, 0].max() > motion("nod")[:, 0].max()
    guide = tmp_path / "nod-clear.latent"
    guide.write_bytes(b"stronger")
    job = {"clips": ["nod", "head-shake"], "seed": 3, "clear_nod": digest(guide)}
    args = argparse.Namespace(work=tmp_path, renderer="render", ltx_pack="pack", resume=False, attempts=2)
    calls = []

    def generate(argv, check):
        calls.append(argv[5:])
        for name in argv[5:]:
            (tmp_path / (name + ".rgb")).write_text(name)

    with (
        patch("subprocess.run", side_effect=generate),
        patch("studio.guided.pipeline.validate_take", side_effect=[ValueError(WEAK_NOD), None, None]),
    ):
        render(args, job)
    assert calls == [["nod", "head-shake"], ["nod-clear"]]
    assert (tmp_path / "nod.rgb").read_text() == "nod-clear"
    assert json.loads((tmp_path / "takes.json").read_text())["nod"][-1]["guide"] == "nod-clear"


def test_directed_timing_trims_the_quiet_tail_only():
    home = np.full((32, 32, 3), 110, np.uint8)
    frames = np.stack([home + min(i, max(0, 72 - i)) for i in range(89)])
    result = np.stack(list(aligned(frames, home, directed=True)))
    assert len(result) == 72
    np.testing.assert_array_equal(result[4:69], frames[4:69])


def test_studio_removes_short_holds_and_rejects_unrelated_faces():
    from studio.transitions import still_steps
    from studio.guided.assembly import check_edges

    home = np.full((32, 32, 3), 80, dtype=np.uint8)
    frames = np.stack([home + max(0, min(i - 3, 90 - i)) * 3 for i in range(96)])
    assert still_steps(frames) == 3 and still_steps(frames[::-1]) == 5
    with pytest.raises(ValueError, match="Paused"):
        check_edges(frames, home)
    result = np.stack(list(aligned(frames, home, imported=True)))
    assert len(result) == 96
    assert not still_steps(result) and not still_steps(result[::-1])
    np.testing.assert_array_equal(result[30:60], frames[30:60])
    frames[-10:] = 254
    with pytest.raises(ValueError, match="Face detail"):
        list(aligned(frames, home))


def test_studio_uses_clean_endpoint_and_retries_a_failed_return(tmp_path):
    from studio.motions import MotionForgeManager

    home = tmp_path / "portrait.png"
    home.touch()
    output = tmp_path / "idle-warm.mp4"

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"adaptive_cut": True, "studio_landing": True}}
        assert payload["adaptive_cut"] and payload["tail_blend_frames"] == 0
        output.write_bytes(b"clip")
        return dict(
            total_frames=216, performance_frames=249, gesture_frames=137, return_frames=79,
            bookend_frame=87, return_attempts=2, latent_b64="AA==", decoupled_return=True,
        )

    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", return_value={"frames": 216, "seam_db": 40}),
        patch("studio.motions.motion_miss", return_value=""),
        patch("studio.guided.assembly.finish_take", side_effect=[ValueError("Paused at the portrait"), 28]),
    ):
        result = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks").film_source_motion(
            home, output, 123
        )
    first, second = result["review"]["takes"]
    assert first["missed"] == "Paused at the portrait"
    assert not second["missed"] and second["raw_endpoint_db"] == 28


def test_a_film_is_looked_at_beside_the_picture_it_starts_from(tmp_path):
    import io

    from PIL import Image
    from studio.motions import _moments

    write_movie(tmp_path / "film.mp4", [np.full((512, 512, 3), 3 * i, np.uint8) for i in range(71)])
    look = lambda **how: np.asarray(Image.open(io.BytesIO(_moments(tmp_path / "film.mp4", **how))).convert("L"), float)[128]
    np.testing.assert_allclose(look()[128::256], [30, 60, 90, 120, 150, 180], atol=4)
    apart = look(first=True)
    assert apart[128] < 4 and apart[268] == 255
    np.testing.assert_array_equal(apart[280:], look())


def test_a_film_goes_through_a_second_pose_in_the_same_framing(tmp_path):
    import base64, io

    from PIL import Image
    from studio.motions import LEAN_TRIES, MotionForgeManager

    def png(picture):
        out = io.BytesIO()
        Image.fromarray(picture).save(out, "PNG")
        return out.getvalue()

    y, x = np.mgrid[0:160, 0:160].astype("f") - 79.5
    figure = lambda x, y: np.repeat(np.clip(40 + 170 * np.exp(-(x**2 + (y + 20) ** 2) / 700) + 120 * np.exp(-(x**2 + (y - 70) ** 2) / 2500)
                                            + 20 * np.sin(x / 9) * np.sin(y / 7), 0, 255).astype("u1")[..., None], 3, axis=2)
    leaned = png(np.where((y < 16)[..., None], figure(x - 12, y), figure(x, y)))
    zoomed_in = png(figure(x / 1.12, y / 1.12))
    home = tmp_path / "portrait.png"
    home.write_bytes(png(figure(x, y)))
    output = tmp_path / "idle-warm.mp4"

    def film(paintings, misses=(), **capability):
        output.unlink(missing_ok=True)
        asked, filmed = [], []

        def request(url, payload=None, timeout=None, begun=None):
            if url.endswith("/health"):
                return {"capabilities": {"adaptive_cut": True, "studio_landing": True, **capability}}
            if url.endswith("/v1/images/edits"):
                asked.append(payload["prompt"])
                return {"data": [{"b64_json": base64.b64encode(paintings[min(len(asked), len(paintings)) - 1]).decode()}]}
            filmed.append(payload)
            output.write_bytes(b"clip")
            frames = 105 if payload.get("pass_latents") else 249
            return dict(total_frames=120, performance_frames=frames, gesture_frames=33 if frames == 105 else 65, return_frames=87,
                        bookend_frame=95, return_attempts=1, latent_b64="AA==", decoupled_return=True)

        with (
            patch("studio.motions._http_json", side_effect=request),
            patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
            patch("studio.motions.clip_quality", return_value={"frames": 120, "seam_db": 40}),
            patch("studio.motions.motion_miss", side_effect=[*misses, *[""] * 4]),
            patch("studio.motions._validate_adaptive_cut"),
            patch("studio.guided.assembly.finish_take", return_value=28),
        ):
            MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks").film_source_motion(home, output, 123)
        return asked, filmed

    same = home.read_bytes()
    asked, [take] = film([same, zoomed_in, leaned], posed_cut=True)  # nobody moved, then the camera did
    assert len(set(asked)) == 3
    pose = output.with_suffix(".pose.png")
    assert take["pose_path"] == str(pose) and pose.read_bytes() == leaned and take["pose_frame"] == 40 and take["pass_latents"] == 14
    asked, [take] = film([same], posed_cut=True)
    assert len(asked) == LEAN_TRIES and "pose_path" not in take
    asked, takes = film([leaned], ["held its framing"] * 3, posed_cut=True)
    assert len(set(asked)) == len(takes) == 4 and all(take["adaptive_cut"] and take["pose_path"] for take in takes)
    assert film([leaned])[0] == []  # an engine from before


def test_in_a_dream_an_avatar_rests_on_films_of_it_there(tmp_path):
    import base64

    from studio.motions import SCENE_RESTS, MotionForgeManager

    studio, filmed, kept, over = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks"), [], 0, 99
    lost = set()

    def paint(seen, home, which, mood, pose, scene):
        assert home.read_bytes() == b"there" and seen == str(home) and scene == "dream-1"
        pose.write_bytes(b"leaned %d" % which)
        return which != 1  # nothing came of this one

    def request(url, payload=None, timeout=None):
        nonlocal kept
        if payload is None:
            return {"image_b64": base64.b64encode(b"there").decode()}
        if len(filmed) >= over:
            raise RuntimeError("that scene is over")
        if url.endswith("/stage"):
            assert payload == {"scene": "dream-1"}
            return {"ok": True, "rests": kept}
        # Another film can follow it.
        assert payload["scene"] == "dream-1" and not payload["now"] and not payload["one_shot"] and payload["frames"] % 24 == 0
        filmed.append((Path(payload["pose_path"]).read_bytes(), payload["pose_frame"], payload["prompt"]))
        if len(filmed) - 1 in lost:
            raise RuntimeError("it made way for another picture or film")
        kept += 1
        return {"ok": True}

    def dream(had, ends=99, loses=()):
        nonlocal kept, over
        kept, over = had, ends
        lost.clear()
        lost.update(loses)
        filmed.clear()
        painted.reset_mock()
        studio.rest_in("nova", "dream-1")
        return [film[1] for film in filmed]

    frames = [frame for _, frame in SCENE_RESTS]
    with patch("studio.motions._http_json", side_effect=request), patch("studio.motions.ensure_ltx_prompt", side_effect=lambda _, words: words[:20]), \
            patch.object(studio, "_paint_lean", side_effect=paint) as painted:
        assert dream(had=0) == frames
        assert [film[0] for film in filmed[:2]] == [b"leaned 0", b"leaned 2"] and len({words for *_, words in filmed}) == 3
        first = [*filmed]
        # It gives way to whatever the avatar is asked for, and is filmed again after that.
        assert dream(had=0, loses=(0, 2)) == [frames[0], *frames[:2], *frames[1:]]
        assert dream(had=0, loses=range(99))[:3] == frames[:1] * 3 and len(filmed) < 3 * len(frames)
        assert dream(had=len(frames) - 1) == frames[-1:]
        assert dream(had=len(frames)) == [] and not painted.called  # when it dreams this again
        assert dream(had=0, ends=2) == frames[:2] and painted.call_count == 3
        assert dream(had=0, ends=0) == [] and not painted.called  # nobody is there to see any
    assert not list(tmp_path.rglob("*.png"))
    # Its directions are read when the service starts, not on a call.
    with patch("studio.motions.ensure_ltx_prompt") as read:
        studio.read_rests()
    assert {asked.args[1][:20] for asked in read.call_args_list} >= {words for *_, words in first}


@pytest.mark.parametrize("speaks,has,fails,mouths,gets", [
    (True, False, 0, ["open"], True), (True, False, 1, ["closed", "open"], True), (True, False, 99, [], False),
    (True, True, 0, [], False), (True, None, 0, [], False), (False, False, 0, [], False)])
def test_in_a_dream_a_drawn_mouth_opens_too(tmp_path, speaks, has, fails, mouths, gets):
    import base64

    from studio.motions import TALKING, MotionForgeManager

    studio, given, asked, mouths = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks"), [], [], [*mouths]
    if speaks:
        (tmp_path / "nova-avatar" / "identity" / "faces" / TALKING).mkdir(parents=True)
    home, face = tmp_path / "home.png", tmp_path / "pose.png"
    home.write_bytes(b"there")

    def request(url, payload=None, timeout=None):
        if url.endswith("/v1/images/edits"):
            asked.append(payload)
            assert payload["scene"] == "dream-1" and payload["now"] and payload["image_path"] == str(home)
            if len(asked) <= fails:
                raise RuntimeError("it made way for another picture or film")
            return {"data": [{"b64_json": base64.b64encode(b"mid word").decode()}]}
        if "face_path" not in payload:
            return {"ok": True, "rests": 0, **({} if has is None else {"face": has})}
        given.append((payload["scene"], Path(payload["face_path"]).read_bytes()))
        return {"ok": True, "face": True}

    with patch("studio.motions._http_json", side_effect=request), patch("studio.motions._face_drift", return_value=0), \
            patch.object(studio, "_look", side_effect=lambda *_: {"choice": mouths.pop(0), "confidence": .9}):
        studio._speak_in("nova", "dream-1", home, face)
    assert given == ([("dream-1", b"mid word")] if gets else []) and not mouths
    assert bool(asked) == (speaks and has is False) and len(asked) < 9


def test_browser_compiles_the_reviewed_frames(tmp_path):
    from studio.motions import MotionForgeManager, find_standard_motion

    home = tmp_path / "example-avatar" / "identity" / "home.png"
    home.parent.mkdir(parents=True)
    home.touch()
    output = tmp_path / "idle-warm.mp4"

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"adaptive_cut": True, "studio_landing": True}}
        assert payload["tail_blend_frames"] == 0
        output.write_bytes(b"raw")
        return dict(
            total_frames=216, performance_frames=249, gesture_frames=137, return_frames=79,
            bookend_frame=87, return_attempts=2, latent_b64="AA==", decoupled_return=True,
        )

    def correct(path, portrait):
        assert portrait == home
        path.write_bytes(b"corrected")
        return 28

    def decode(path, box):
        assert path.read_bytes() == b"corrected"
        return "pixels", 8.64

    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", return_value={"frames": 216, "seam_db": 40}),
        patch("studio.motions.motion_miss", return_value=""),
        patch("studio.motions.bank_takes_clips", return_value=True),
        patch("studio.guided.assembly.finish_take", side_effect=correct),
        patch("tools.build_wander_bank.decode_mp4_exact_25fps", side_effect=decode),
        patch("tools.build_wander_bank.native_clip", return_value=("BF16", [128, 45, 16, 16], b"new")) as encode,
        patch("studio.motions.add_bank_clip") as add,
    ):
        manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")
        manager._film_take("example", find_standard_motion("idle-warm"), trial=output, seed=123, engine="ltx25")
    encode.assert_called_once_with("http://example.invalid", "pixels", portrait=home)
    assert add.call_args.args[-1] == b"new"


def test_repair_existing_only_uses_no_models_or_renderer(tmp_path):
    import hashlib
    from PIL import Image
    from studio.guided.assembly import generated_entry

    src = tmp_path / "source"
    src.mkdir()
    home = np.full((512, 512, 3), 96, np.uint8)
    Image.fromarray(home).save(src / "home.png")
    entry = {**generated_entry("idle-warm"), "video": "a.mp4"}
    manifest = dict(entityId="demo", home="home.png", framing={"faceCrop": [0, 0, 1, 1]}, clips=[entry])
    (src / "manifest.json").write_text(json.dumps(manifest))
    movie = src / "a.mp4"
    # Leave codec-level holds on each side of a moving middle section.
    write_movie(movie, (home + max(0, min(i - 2, 93 - i)) * 2 for i in range(96)))
    before = hashlib.sha256(movie.read_bytes()).digest()
    parser = argparse.ArgumentParser()
    configure(parser)

    def repair(source, output):
        args = parser.parse_args(["repair", "--pack", str(source), "--output", str(output), "--source-only"])
        with patch("studio.guided.assembly.review", return_value={"frames": 96}):
            run(args)
        return json.loads((output / "review.json").read_text())["accepted"]["idle-warm"]

    first = repair(src, tmp_path / "one")
    assert not first["reused"]
    assert first["home_db"] >= 35
    assert hashlib.sha256(movie.read_bytes()).digest() == before
    assert repair(tmp_path / "one/source.tar.gz", tmp_path / "two")["reused"]


def test_longer_return_checks_all_extra_steps_and_does_not_accept_a_bad_entry():
    from studio.guided.assembly import AbruptReturn, check_edges

    home = np.full((32, 32, 3), 100, np.uint8)
    # The last three intervals pass. The fourth is a jump.
    values = [0, 1, 2, 3, 4, 5, 6, 15, 4, 3, 2, 1]
    clip = [home + value for value in values]
    check_edges(clip, home)
    with pytest.raises(AbruptReturn):
        check_edges(clip, home, landing_span=6)
    clip[1] = home + 12
    with pytest.raises(ValueError) as exc:
        check_edges(clip, home, landing_span=6)
    assert not isinstance(exc.value, AbruptReturn)


def test_shared_home_checks_the_actual_final_step_and_rejects_a_color_flash():
    from studio.guided.assembly import AbruptReturn, check_edges

    home = np.full((32, 32, 3), 100, dtype=np.uint8)
    clip = [home + i for i in (0, 1, 2, 3, 4, 5, 6, 3, 2, 1)]
    # The preceding sample is moving, and may differ in chroma at the seam.
    clip[-1] = home + np.array([7, 0, -6], dtype=np.int16)
    clip[-1] = clip[-1].astype("u1")
    _, edge, (opening, last) = check_edges(clip, home)
    assert opening is home and last is clip[-1] and 31 <= edge < 35
    # A larger change can be almost invisible in luma. Check full RGB too.
    clip[-1] = (home + np.array([12, -4, -8])).astype("u1")
    with pytest.raises(AbruptReturn, match="misses the portrait"):
        check_edges(clip, home)


def test_clean_native_take_keeps_all_movement_including_the_approach_to_home():
    home = np.full((32, 32, 3), 100, np.uint8)
    clip = np.stack([home + min(i, 96 - i) for i in range(96)])
    standard = np.stack(list(aligned(clip, home)))
    extended = np.stack(list(aligned(clip, home, landing_span=6)))
    assert len(extended) == len(standard) == len(clip)
    np.testing.assert_array_equal(standard, clip)
    np.testing.assert_array_equal(extended, clip)


def test_extend_verified_bundle_without_replacing_old_motion(tmp_path):
    import hashlib
    from studio.builder import _read_safetensors, _write_safetensors
    from studio.guided.extend import extend
    from studio.guided.install import verify as verify_export
    from studio.motions import MotionForgeManager

    original = tmp_path / "test-avatar"
    bank = original / "bank"
    bank.mkdir(parents=True)
    (original / "identity").mkdir()
    (original / "identity/home.png").write_bytes(b"portrait")
    (original / "manifest.json").write_text(json.dumps(dict(
        entityId="test", slug="test", name="Test", persona="Loves poetry",
        pack_tier="full", clips=[dict(id="nod", video="nod.mp4")])))
    (original / "nod.mp4").write_bytes(b"nod")
    (bank / "test_wander_manifest.json").write_text(json.dumps(
        dict(entity="test", clips=[dict(id="nod")], pack_tier="full")))
    tensor = ("BF16", [128, 5, 16, 16], bytes(128 * 5 * 16 * 16 * 2))
    _write_safetensors(bank / "test_wander_bank.safetensors", {"clip.nod": tensor})
    index = {f.relative_to(original).as_posix(): dict(bytes=f.stat().st_size,
             sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in original.rglob("*") if f.is_file()}
    (original / "sparkle.json").write_text(json.dumps(dict(
        name="test-avatar", arch="sparklive-avatar", files=index)))

    def take(self, slug, spec, *, trial, source_home, **kwargs):
        assert source_home.read_bytes() == b"portrait"
        assert not source_home.is_relative_to(original)
        trial.write_bytes(b"filmed")
        return dict(ok=True, compiled=False, frames=24)

    output = tmp_path / "review"
    with (
        patch.object(MotionForgeManager, "_film_take", take),
        patch("tools.build_wander_bank.decode_mp4_exact_25fps", return_value=(range(24), 1)),
        patch("tools.build_wander_bank.native_clip", return_value=tensor),
    ):
        result = extend(original, output, ["lookup-phone", "lookup-scroll", "idle-curious"], "http://unused")
    verify_export("test", tmp_path)
    verify_export("test", output)
    tensors = _read_safetensors(result / "bank/test_wander_bank.safetensors")
    assert set(tensors) == {"clip.nod", "clip.lookup-phone", "clip.lookup-scroll", "clip.idle-curious"}
    assert tensors["clip.nod"] == tensor
    info = json.loads((result / "bank/test_wander_manifest.json").read_bytes())
    assert info["pack_tier"] == "full"
    assert info["idle_mood_families"] == {"curious": ["curious"]}
    assert not (original / "clips").exists()


def test_idle_families_preserve_anchors_and_explicit_choices():
    from studio.source_pack import idle_families
    clips = [
        dict(mood="warm", bookended=True, is_base_idle=True),
        dict(mood="smile", bookended=True),
        dict(mood="awake", bookended=True, anchor_mood="awake"),
        dict(mood="think", bookended=True),
        dict(mood="laugh", bookended=True, one_shot=True),
    ]
    manifest = {"idleMoodFamilies": {"think": ["think"]}}
    assert idle_families(manifest, clips) == {
        "neutral": ["warm"], "smile": ["smile", "warm"],
        "awake": ["awake"], "think": ["think"],
    }
    assert list(manifest["idleMoodFamilies"]) == ["think"]


def test_preview_plays_the_shared_home_once_without_morphing():
    from studio.transitions import matched_reel
    import cv2 as cv

    base = cv.GaussianBlur(np.random.default_rng(4).integers(0, 255, (512, 512, 3), dtype=np.uint8), (9, 9), 2)
    def at(x):
        return np.roll(base, x, axis=1)

    first = [at(-3), at(-1)]
    second = [at(15 + i) for i in range(14)]
    report = []
    reel = list(matched_reel([("a", first), ("b", second)], iter, report, home=base))
    assert len(reel) == len(first) + len(second)
    np.testing.assert_array_equal(reel, [base, first[-1], base, *second[1:]])
    assert report[0]["from"] == "a" and report[0]["to"] == "b"
    assert report[0]["shared_home"] and not report[0]["matched"]
    assert report[0]["entry_acceleration"] == report[0]["raw_acceleration"]


def test_longer_landing_failure_uses_original_source_without_rerender():
    from studio.guided import assembly

    home = np.full((32, 32, 3), 100, np.uint8)
    frames = np.stack([home + min(i, 96 - i) for i in range(96)])
    with patch.object(assembly, "finish_edges", return_value=([], 8)), \
         patch.object(assembly, "write_movie") as write, \
         patch.object(assembly, "decoded", return_value=[]), \
         patch.object(assembly, "check_edges", side_effect=[ValueError("paused"), None]) as check:
        assembly._write_finished("test", frames, home, retry=True)
    assert check.call_args_list[0].kwargs["landing_span"] == 8
    assert write.call_count == 2
    np.testing.assert_array_equal(list(write.call_args.args[1]), list(aligned(frames, home)))


def test_a_return_that_waits_then_hurries_is_given_an_even_pace():
    import cv2 as cv
    from studio.transitions import _edge_cost, paced

    base = cv.GaussianBlur(np.random.default_rng(4).integers(0, 255, (512, 512, 3), dtype=np.uint8), (25, 25), 6)
    at = lambda x: cv.warpAffine(base, np.float32([[1, 0, x], [0, 1, 0]]), (512, 512), borderMode=cv.BORDER_REFLECT)
    # Out to 24 px, a long wait there, then home in six frames: what a filmed return can do.
    way = [*np.linspace(0, 24, 24), *[24] * 42, *np.linspace(20, 4, 6)]
    frames = [at(x) for x in way]
    out = paced(frames, base)
    assert len(out) == len(frames)
    np.testing.assert_array_equal(out[0], base)
    assert _edge_cost([*frames[-9:], base]) > 2 * _edge_cost([*out[-9:], base])
    away = [float(np.abs(f[::4, 32:-32:4].astype("f") - base[::4, 32:-32:4]).mean()) for f in out[-30:]]
    assert away[-1] < away[0] / 6 and all(b <= a + .5 for a, b in zip(away, away[1:]))
    # It is still moving where the next clip takes over: a full stop there reads as a pause.
    step = lambda a, b: float(np.abs(a[::4, 32:-32:4].astype("f") - b[::4, 32:-32:4]).mean())
    ends = [step(a, b) for a, b in zip(out[-24:], [*out[-23:], base])]
    assert ends[-1] > np.mean(ends) / 10


def test_an_abrupt_take_is_paced_before_another_is_filmed():
    from studio.guided import assembly

    home = np.full((512, 512, 3), 100, np.uint8)
    frames = np.stack([home] * 96)
    with patch.object(assembly, "finish_edges", return_value=([], 3)), \
         patch.object(assembly, "write_movie") as write, \
         patch.object(assembly, "aligned", return_value=[]), patch.object(assembly, "paced", return_value=["paced"]), \
         patch.object(assembly, "decoded", return_value=[]), \
         patch.object(assembly, "check_edges", side_effect=[assembly.AbruptReturn("a"), ValueError("b"), None]):
        assembly._write_finished("test", frames, home, retry=True)
    assert write.call_args.args[1] == ["paced"] and write.call_count == 3


def test_a_good_opening_is_kept_when_only_the_return_needs_its_time_back():
    from studio.guided import assembly

    home = np.full((512, 512, 3), 100, np.uint8)
    frames = np.stack([home] * 96)
    with patch.object(assembly, "finish_edges", return_value=([], 3)), \
         patch.object(assembly, "write_movie"), patch.object(assembly, "aligned", return_value=[]), \
         patch.object(assembly, "paced", return_value=[]) as paced, \
         patch.object(assembly, "decoded", return_value=[]), \
         patch.object(assembly, "check_edges", side_effect=[ValueError("a"), ValueError("b"), None]):
        assembly._write_finished("test", frames, home, retry=True)
    assert [call.kwargs.get("opening", True) for call in paced.call_args_list] == [False, True]


def test_a_portrait_full_of_fine_texture_is_judged_by_what_can_be_matched():
    from studio.guided import assembly

    home = np.full((512, 512, 3), 100, np.uint8)
    grain = np.random.default_rng(0).normal(0, 1, home.shape)
    limits = []
    for amount in (1, 7, 14):  # about 48, 31 and 25 dB from the portrait while at rest
        frames = np.stack([np.clip(home + grain * amount, 0, 255).astype(np.uint8)] * 96)
        with patch.object(assembly, "finish_edges", return_value=([], 3)), patch.object(assembly, "write_movie"), \
             patch.object(assembly, "decoded", return_value=[]), patch.object(assembly, "check_edges") as check:
            assembly._write_finished("test", frames, home, retry=True)
        limits.append(check.call_args.kwargs["limit"])
    assert limits[0] == 31 and 29.5 < limits[1] < 30.8 and limits[2] == 29
