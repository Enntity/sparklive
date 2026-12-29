# SPDX-License-Identifier: Apache-2.0
import argparse
import base64
import io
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


def png(rgb):
    Image.fromarray(rgb).save(out := io.BytesIO(), "PNG")
    return out.getvalue()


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

    def request(url, payload=None, timeout=None, begun=None):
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


def pattern():
    image = np.full((512, 512, 3), 80, "u1")
    image[100:270, 178:290] = 140
    return image


def test_calibration_ignores_even_a_perfect_return(tmp_path):
    portrait = pattern()
    clip = tmp_path / "take.mp4"
    write_movie(clip, [portrait + 100] * 33 + [portrait] * 48)
    with pytest.raises(ValueError, match="interior"):
        select_frame(clip, portrait, free_frames=33)


@pytest.mark.parametrize("case", ["fresh", "source", "already_selected", "existing_clips", "compiled"])
def test_automatic_reference_only_for_new_motion_sources(tmp_path, case):
    source = tmp_path / "source"
    source.mkdir()
    image = pattern()
    Image.fromarray(image).save(source / "input.png")
    manifest = {"home": "input.png", "framing": {"faceCrop": [0, 0, 1, 1]}}
    if case == "already_selected":
        manifest["studio_reference"] = {"method": "vae"}
    if case == "existing_clips":
        manifest["clips"] = [{"id": "existing"}]
    if case == "compiled":
        (source / "bank").mkdir()
    (source / "manifest.json").write_text(json.dumps(manifest))
    job = tmp_path / "job"
    seen = []

    def film(home, path, seed, **kwargs):
        seen.append(np.asarray(Image.open(home)))
        if kwargs.get("reference_only"):
            write_movie(path, [image + 3] * 48)
            return {"free_frames": 33, "seed": seed}
        path.write_bytes(b"accepted")
        return {"review": {"takes": [{"seed": seed}]}}

    options = ["--reference", "source"] if case == "source" else []
    with patch.object(MotionForgeManager, "film_source_motion", side_effect=film):
        run(cli("prepare", "--pack", source, "--work", job, "--clips", "idle-warm", *options))
    assert len(seen) == (2 if case == "fresh" else 1)
    assert json.loads((source / "manifest.json").read_text()) == manifest
    saved = json.loads((job / "input/manifest.json").read_text())
    if case == "fresh":
        assert saved["studio_reference"]["method"] == "video"
        assert not np.array_equal(seen[0], seen[1])
    else:
        assert saved == manifest
    np.testing.assert_array_equal(seen[-1].ravel(), np.fromfile(job / "home.raw", "u1"))
    np.testing.assert_array_equal(seen[-1], np.asarray(Image.open(job / "input" / saved["home"])))


@pytest.mark.parametrize("strays", [1, 9])
def test_a_take_that_strays_is_filmed_again(tmp_path, strays):
    from studio.guided.reference import TAKES, film_reference

    image, seeds = pattern(), []
    source = tmp_path / "input.png"
    Image.fromarray(image).save(source)

    class Manager:
        def film_source_motion(self, home, path, seed, **kwargs):
            seeds.append(seed)
            write_movie(path, [255 - image if len(seeds) <= strays else image + 3] * 48)
            return {"free_frames": 33, "seed": seed}

        def blinks(self, portrait, frame):
            return False

    find = lambda: film_reference(Manager(), tmp_path / "take", source, image[:, :, ::-1], 7)
    if strays < TAKES:
        assert find()[1]["seed"] == 8 and seeds == [7, 8]
    else:
        with pytest.raises(ValueError, match="No sharp interior frame"):
            find()
        assert seeds == [7, 8, 9]


@pytest.mark.parametrize("sees,blinks,looked", [
    (["closed", "open"], True, 2), (["closed", "closed"], False, 2), (["open"], False, 1), ([], False, 0)])
def test_a_home_frame_caught_in_a_blink_is_not_kept(tmp_path, sees, blinks, looked):
    from studio.guided.reference import film_reference

    image, seeds, asked = pattern(), [], []
    source = tmp_path / "input.png"
    Image.fromarray(image).save(source)
    manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path)

    def look(png, what, question):
        asked.append(png)
        if not sees:
            raise RuntimeError("no eyes on this engine")
        return {"choice": sees[len(asked) - 1] if len(asked) <= len(sees) else "open", "confidence": 0.9}

    def film(home, path, seed, **kwargs):
        seeds.append(seed)
        write_movie(path, [image + 3] * 48)
        return {"free_frames": 33, "seed": seed}

    with patch.object(manager, "_look", look), patch.object(manager, "film_source_motion", film):
        assert film_reference(manager, tmp_path / "take", source, image[:, :, ::-1], 7)[1]["seed"] == (8 if blinks else 7)
    assert seeds == ([7, 8] if blinks else [7])
    assert len(asked) == max(1, looked + blinks)


@pytest.mark.parametrize("last_strays", [False, True])
def test_eyes_that_look_closed_in_every_take_do_not_stop_the_build(tmp_path, last_strays):
    from studio.guided.reference import TAKES, film_reference

    image, seeds = pattern(), []
    source = tmp_path / "input.png"
    Image.fromarray(image).save(source)

    class Manager:
        def film_source_motion(self, home, path, seed, **kwargs):
            seeds.append(seed)
            write_movie(path, [255 - image if last_strays and len(seeds) == TAKES else image + 3] * 48)
            return {"free_frames": 33, "seed": seed}

        def blinks(self, portrait, frame):
            return True

    assert film_reference(Manager(), tmp_path / "take", source, image[:, :, ::-1], 7)[1]["seed"] == 7
    assert seeds == [7, 8, 9]


@pytest.mark.parametrize("mouths", [["closed"], ["open", "open", "closed"]])
def test_browser_uses_selected_pixels_on_shared_mount(tmp_path, monkeypatch, mouths):
    from studio.builder import build_avatar_pack
    from studio.guided.models import digest

    parent = tmp_path / "ava-avatar/identity"
    home = parent / "home.png"
    image = pattern()
    upload = tmp_path / "portrait.png"
    Image.fromarray(image).save(upload)
    original = digest(upload)
    parent.mkdir(parents=True)
    (parent / "original.png").write_bytes(b"of a build that was broken off")
    monkeypatch.setenv("SPARKLIVE_ENGINE_AVATARS_DIR", "/engine")
    caps = {"capabilities": {"motion_forge": True, "adaptive_cut": True, "studio_landing": True}}

    edits = []

    def request(url, payload=None, timeout=None, headers=None, begun=None):
        if url.endswith("/health"):
            return caps
        if url.endswith("/v1/systemone"):
            if "eyes" in payload["questions"]["shows"]["instructions"]:
                return {"answers": {"shows": {"choice": "open", "confidence": 0.9}}}
            return {"answers": {"shows": {"choice": mouths.pop(0), "confidence": 0.9}}}
        if url.endswith("/v1/images/edits"):  # a laughing portrait is painted at rest, and looked at again
            assert payload["image_path"].startswith("/engine/ava-avatar/identity/") and "lips closed" in payload["prompt"]
            edits.append(image + 4 * (len(edits) + 1))
            return {"data": [{"b64_json": base64.b64encode(png(edits[-1])).decode()}]}
        source = Image.open(tmp_path / Path(payload["image_path"]).relative_to("/engine")).convert("RGB")
        filmed.append(int(np.asarray(source).mean() - image.mean() + 0.5))
        assert payload["export_mp4_path"].startswith("/engine/ava-avatar/identity/")
        assert payload["image_path"].startswith("/engine/ava-avatar/identity/")
        assert not payload["enqueue"] and payload["tail_blend_frames"] == 0
        write_movie(tmp_path / Path(payload["export_mp4_path"]).relative_to("/engine"), [image + 3] * 48)
        return {"decoupled_return": True, "gesture_frames": 33, "latent_b64": "AA=="}

    anchor, filmed = [], []

    def compile_face(base, slug, name, path, banks, **kwargs):
        anchor.append(digest(path))
        (banks / f"{slug}_wander_bank.safetensors").touch()

    with (
        patch("studio.builder.compile_minimal_bank_via_glitter", side_effect=compile_face),
        patch("studio.builder._http_json", return_value=caps),
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.add_bank_clip") as install,
    ):
        result = build_avatar_pack(
            name="Ava", portrait_bytes=upload.read_bytes(), packs_root=tmp_path,
            banks_dir=tmp_path / "banks", glitter_url="http://example.invalid",
            voice_wav_bytes=b"voice", voice_codes=[[1]] * 10, register_live=False,
        )
    receipt = json.loads((Path(result.pack_dir) / "manifest.json").read_text())["studio_reference"]
    assert anchor == [digest(home)]
    assert receipt["reference_sha256"] == digest(home) != original
    assert receipt["portrait_sha256"] == digest(parent / "original.png") == original
    assert not mouths and (len(edits), filmed) in ((0, [0]), (2, [8]))
    assert not list(parent.rglob("*.mp4"))
    install.assert_not_called()


@pytest.mark.parametrize("error", [TimeoutError, ConnectionResetError])
def test_late_export_cannot_overwrite_resumed_take(tmp_path, error):
    source = tmp_path / "pack"
    source.mkdir()
    Image.fromarray(pattern()).save(source / "input.png")
    (source / "manifest.json").write_text(json.dumps({"home": "input.png"}))
    job = tmp_path / "job"
    exports = []

    def film(home, path, seed, **kwargs):
        exports.append(path)
        if len(exports) == 1:
            path.write_bytes(b"partial")
            raise error()
        path.write_bytes(b"good")
        return {"review": {"takes": [{"seed": seed, "missed": ""}]}}

    args = ["prepare", "--pack", source, "--work", job, "--clips", "laugh"]
    with patch.object(MotionForgeManager, "film_source_motion", side_effect=film):
        with pytest.raises(RuntimeError, match="filming laugh.*--resume"):
            run(cli(*args))
        assert not (job / "laugh.mp4").exists()
        run(cli(*args, "--resume"))
    assert exports[0] != exports[1]
    exports[0].parent.mkdir(exist_ok=True)
    exports[0].write_bytes(b"late")
    assert (job / "laugh.mp4").read_bytes() == b"good"


def test_resume_preserves_calibration_and_verified_motion(tmp_path):
    source = tmp_path / "pack"
    source.mkdir()
    Image.fromarray(pattern()).save(source / "input.png")
    manifest = {"home": "input.png", "framing": {"faceCrop": [0, 0, 1, 1]}}
    (source / "manifest.json").write_text(json.dumps(manifest))
    job = tmp_path / "job"
    calls = []

    def film(home, path, seed, **kwargs):
        calls.append((path.stem, seed))
        if kwargs.get("reference_only"):
            write_movie(path, [pattern() + 2] * 48)
            return {"free_frames": 33, "seed": seed}
        if len(calls) == 3:
            path.write_bytes(b"rejected")
            kwargs["on_review"]({"seed": seed, "missed": "held its framing"})
            raise RuntimeError("no take of laugh")
        path.write_bytes(b"good")
        return {"review": {"takes": [{"seed": seed, "missed": ""}]}}

    args = ["prepare", "--seed", 42, "--pack", source, "--work", job, "--clips", "idle-warm", "laugh"]
    with patch.object(MotionForgeManager, "film_source_motion", side_effect=film):
        with pytest.raises(RuntimeError, match="no take"):
            run(cli(*args))
        assert not (job / "prepared.json").exists()
        with pytest.raises(ValueError, match="inputs changed"):
            run(cli(*args, "--resume", "--seed", 77))
        (job / "idle-warm.mp4").write_bytes(b"other")
        with pytest.raises(ValueError, match="Completed take"):
            run(cli(*args, "--resume"))
        (job / "idle-warm.mp4").write_bytes(b"good")
        (source / "voice.wav").write_bytes(b"new")
        with pytest.raises(ValueError, match="inputs changed"):
            run(cli(*args, "--resume"))
        (source / "voice.wav").unlink()
        run(cli(*args, "--resume"))
        with pytest.raises(ValueError, match="unfinished"):
            run(cli(*args, "--resume"))
    assert calls == [("idle-warm", 42), ("idle-warm", 42), ("laugh", 42), ("laugh", 74)]
    info = json.loads((job / "prepared.json").read_text())
    assert [take["missed"] for take in info["filmed"]["laugh"]["takes"]] == ["held its framing", ""]
    assert (job / "laugh.mp4").read_bytes() == b"good"
    assert (job / "laugh.incomplete-1.mp4").read_bytes() == b"rejected"


@pytest.mark.parametrize("miss,compact", [("held its framing", True), ("stayed quiet", True),
                                           ("moved beyond a blink", False)])
def test_early_compact_retry_depends_on_the_miss(tmp_path, miss, compact):
    home = tmp_path / "home.png"
    home.write_bytes(b"portrait")
    path = tmp_path / "idle-warm.mp4"
    calls = []

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"adaptive_cut": True, "studio_landing": True}}
        calls.append(payload)
        path.write_bytes(b"movie")
        short = "pass_latents" in payload
        return dict(
            decoupled_return=True, latent_b64="AA==", performance_frames=105 if short else 249,
            gesture_frames=65 if short else 137, total_frames=144 if short else 216,
            return_frames=79, bookend_frame=87, return_attempts=1,
        )

    def quality(*args, **kwargs):
        return {"frames": 144 if "pass_latents" in calls[-1] else 216, "seam_db": 45}

    manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")
    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", return_value="encoded"),
        patch("studio.motions.clip_quality", side_effect=quality),
        patch("studio.motions.motion_miss", side_effect=[miss, *[""] * 4]),
        patch("studio.guided.assembly.finish_take", return_value=30),
    ):
        result = manager.film_source_motion(home, path, 15)
        # The camera drifts in a long take of the next clip as well.
        path.unlink()
        manager.film_source_motion(home, path, 16, rest_history=[*result["review"]["takes"], {"missed": ""}])
    assert [call.get("pass_latents") for call in calls[:2]] == [None, 14 if compact else None]
    assert [t["missed"] for t in result["review"]["takes"]] == [miss, ""]
    assert calls[-1].get("pass_latents") == (14 if miss == "held its framing" else None)


def test_framing_fallback_survives_resume_and_matches_return(tmp_path):
    from studio.motions import _listening_direction, _LISTENING_DIRECTIONS

    # Which words keep a picture still differs from one to the next, so each finds its own.
    first, second, *others = _LISTENING_DIRECTIONS
    failures = [{"direction": first, "missed": "held its framing"}] * 2
    assert _listening_direction([]) == first
    assert _listening_direction(failures) == _listening_direction([dict(failures[0], missed="stayed quiet")]) == second
    good = [*failures, {"direction": second, "missed": ""}]
    assert _listening_direction(good) == _listening_direction([*good, dict(failures[0], direction=second)]) == second
    assert _listening_direction([*good, *[dict(failures[0], direction=second)] * 3]) == others[0]
    assert _listening_direction([dict(failures[0], direction=d) for d in _LISTENING_DIRECTIONS]) == first
    home = tmp_path / "home.png"
    home.write_bytes(b"portrait")
    manager = MotionForgeManager("http://example.invalid", tmp_path, tmp_path / "banks")

    def request(url, payload=None, timeout=None, begun=None):
        if url.endswith("/health"):
            return {"capabilities": {"adaptive_cut": True, "studio_landing": True}}
        assert payload["prompt"] == payload["return_prompt"] == "second"
        Path(payload["export_mp4_path"]).write_bytes(b"video")
        assert "adaptive_cut" not in payload and payload["decoupled_return"]
        assert payload["pass_latents"] == 10 and payload["tail_blend_frames"] == 0
        assert payload["gesture_frames"] == 41 and payload["bookend_frame"] == 63
        return dict(decoupled_return=True, latent_b64="AA==", gesture_frames=41,
                    total_frames=96, return_frames=55, bookend_frame=63)

    def encode(base, text, **kwargs):
        return {first: "first", second: "second"}[text]

    with (
        patch("studio.motions._http_json", side_effect=request),
        patch("studio.motions.ensure_ltx_prompt", side_effect=encode),
        patch("studio.motions.clip_quality", return_value={"frames": 96, "seam_db": 48}),
        patch("studio.motions.motion_miss", return_value=""),
        patch("studio.guided.assembly.finish_take", return_value=30),
    ):
        take = manager.film_source_motion(home, tmp_path / "idle-warm-b.mp4", 19, rest_history=failures)
    assert take["review"]["takes"][0]["direction"] == second


def test_failed_short_returns_revisit_the_proven_adaptive_direction():
    from studio.motions import _listening_plan, _LISTENING_DIRECTIONS, REST_TAKES

    _, webcam, locked, *_ = _LISTENING_DIRECTIONS
    accepted = {"direction": locked, "missed": ""}
    miss = {"direction": webcam, "missed": "held its framing", "short_bridge": True}
    failed = [miss] * REST_TAKES
    assert _listening_plan(failed)[1:] == (True, False)
    history = [accepted, *failed]
    for _ in range(REST_TAKES):
        assert _listening_plan(history) == (locked, False, True)
        history.append({"direction": locked, "missed": "held its framing"})
    assert _listening_plan(history)[1:] == (True, False)
    assert _listening_plan([accepted, dict(accepted, short_bridge=True), *failed])[1:] == (True, False)
