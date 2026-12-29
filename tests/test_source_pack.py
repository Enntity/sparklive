# SPDX-License-Identifier: Apache-2.0
"""The public Tier 2 download is also the compatibility fixture."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio.motions import MotionForgeManager
from studio.source_pack import (
    clip_metadata, face_crop, home_image, pack_file, read_manifest, resolve_pack_dir, source_videos, voice_registers,
)

EXAMPLE = ROOT / "examples" / "studio-pack"


class SourcePack(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = EXAMPLE / "nova.tar"
        self.pack = resolve_pack_dir(self.archive, self.root)
        self.manifest = read_manifest(self.pack)
        self.legacy = json.loads((EXAMPLE / "manifest.legacy.json").read_text())

    def check(self, pack, *args):
        return subprocess.run(
            [sys.executable, "-S", str(ROOT / "tools/compile_entity_pack.py"), "--check", "--pack", str(pack), *args],
            capture_output=True, text=True, cwd=self.root,
        )

    def test_download_and_both_public_manifests_agree(self):
        self.assertEqual((self.pack / "manifest.json").read_bytes(), (EXAMPLE / "manifest.json").read_bytes())
        self.assertEqual(home_image(self.pack, self.manifest, "").read_bytes(), (EXAMPLE / "nova.png").read_bytes())
        self.assertEqual(face_crop(self.manifest, ""), (0, 0, 1, 1))
        videos = source_videos(self.pack, self.manifest)
        self.assertEqual(videos, source_videos(self.pack, self.legacy))
        self.assertEqual([c["id"] for c, _ in videos], ["idle-warm", "nod"])
        self.assertTrue(videos[0][0]["is_base_idle"])
        self.assertTrue(videos[1][0]["one_shot"])
        self.assertTrue(all(c["bookended"] for c, _ in videos))
        voice = self.manifest["voice"]
        with wave.open(str(self.pack / voice["refAudio"])) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels()), (44100, 1))
            self.assertTrue(5 <= wav.getnframes() / wav.getframerate() <= 15)
        self.assertTrue(voice["refText"].strip())

    def test_motion_comes_home(self):
        import av
        import numpy as np
        from PIL import Image

        with Image.open(self.pack / self.manifest["home"]) as portrait:
            home = np.array(portrait.convert("RGB"), dtype=np.int16)
        bookend = None
        for (clip, path), count in zip(source_videos(self.pack, self.manifest), [96, 48]):
            with self.subTest(clip=clip["id"]), av.open(str(path)) as video:
                self.assertEqual(video.streams.video[0].average_rate, 25)
                frames = 0
                changed = False
                for frame in video.decode(video=0):
                    rgb = frame.to_ndarray(format="rgb24")
                    if bookend is None:
                        bookend = rgb
                        # YUV to RGB rounding differs slightly between FFmpeg builds.
                        self.assertLess(np.abs(home - bookend).mean(), 2)
                    if frames == 0:
                        np.testing.assert_array_equal(rgb, bookend)
                    changed |= not np.array_equal(rgb, bookend)
                    frames += 1
                self.assertEqual(frames, count)
                self.assertTrue(changed)
                np.testing.assert_array_equal(rgb, bookend)

    def test_check_needs_no_site_packages_or_model_weights(self):
        result = self.check(self.archive)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 clips, voice=yes", result.stdout)
        (self.pack / "manifest.json").write_text(json.dumps(self.legacy))
        self.assertEqual(self.check(self.pack).stdout, result.stdout)
        self.assertIn("0 clips", self.check(self.pack, "--skip-videos").stdout)

    def test_both_formats_get_the_same_read_only_motion_review(self):
        def review(pack):
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/compile_entity_pack.py"), "--check-motion", "--pack", str(pack)],
                capture_output=True, text=True, cwd=self.root,
            )
            return result.returncode, [json.loads(line) for line in result.stdout.splitlines()]

        code, clips = review(self.archive)
        self.assertEqual(code, 0, clips)
        self.assertEqual([r["id"] for r in clips if r["ok"]], ["idle-warm", "nod"])
        (self.pack / "manifest.json").write_text(json.dumps(self.legacy))
        self.assertEqual(review(self.pack), (code, clips))
        # Substituting an actual moving idle under the name "nod" must fail.
        idle = self.pack / "clips/idle-warm.mp4"
        nod = self.pack / "clips/nod.mp4"
        nod.write_bytes(idle.read_bytes())
        code, clips = review(self.pack)
        self.assertNotEqual(code, 0)
        self.assertIn("chin", clips[1]["missed"])
        self.assertEqual(nod.read_bytes(), idle.read_bytes())

    def test_mixed_sections_avoid_duplicates_and_preserve_explicit_false(self):
        current = self.manifest["clips"][0]
        current.update(oneShot=True, playback_style="", playbackStyle="performance")
        mixed = dict(self.legacy, clips=[current])
        mixed["idle"][0]["video"] = "obsolete.mp4"
        mixed["emotions"][0]["playbackStyle"] = "performance"
        (idle, _), (nod, _) = source_videos(self.pack, mixed)
        self.assertFalse(idle["one_shot"])
        self.assertEqual(idle["playback_style"], "")
        self.assertEqual(nod["playback_style"], "performance")
        self.assertTrue(nod["one_shot"])
        self.assertFalse(clip_metadata({"id": "a", "isBaseIdle": True, "is_base_idle": False})["is_base_idle"])

    def test_studio_edit_and_delete_do_not_revive_a_legacy_clip(self):
        manager = MotionForgeManager("", self.root, self.root / "banks")
        manifest = self.pack / "manifest.json"
        self.legacy["emotions"][0]["direction"] = "Nod very slowly."
        manifest.write_text(json.dumps(self.legacy))
        self.assertEqual(manager._directions("nova")["nod"], "Nod very slowly.")
        manager._update_pack_manifest_clip("nova", "nod", {"category": "gesture", "direction": "Nod twice."})
        self.assertEqual(manager._directions("nova")["nod"], "Nod twice.")
        self.assertEqual(len(source_videos(self.pack, read_manifest(self.pack))), 2)
        manager._update_pack_manifest_clip("nova", "nod", None)
        remaining = read_manifest(self.pack)
        self.assertEqual(remaining["idle"], self.legacy["idle"])
        self.assertEqual([c["id"] for c, _ in source_videos(self.pack, remaining)], ["idle-warm"])

    def test_minimal_legacy_home_and_missing_media(self):
        manifest = self.pack / "manifest.json"
        manifest.write_text(json.dumps({"assets": {"base": "identity/home.png"}}))
        self.assertIn("0 clips, voice=no", self.check(self.pack).stdout)
        manifest.write_text(json.dumps(self.manifest))
        (self.pack / "clips/nod.mp4").unlink()
        result = self.check(self.pack)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("clips/nod.mp4", result.stderr)

    def test_register_audio_stays_in_pack_after_moving_an_old_export(self):
        folder = self.pack / "voice/registers"
        folder.mkdir()
        seed = self.pack / "voice/reference.wav"
        (folder / "bright.wav").write_bytes(seed.read_bytes())
        path = folder / "registers.json"
        for warm, bright in [
            ("../reference.wav", "bright.wav"),
            ("/old/voice/reference.wav", "/old/voice/registers/bright.wav"),
        ]:
            path.write_text(json.dumps({"registers": {"warm": {"wav": warm}, "bright": {"wav": bright}}}))
            registers = voice_registers(self.pack)["registers"]
            self.assertEqual(registers["warm"]["wav"], seed.resolve())
            self.assertEqual(registers["bright"]["wav"], (folder / "bright.wav").resolve())
        path.write_text(json.dumps({"registers": {"warm": {"wav": "../../../outside.wav"}}}))
        self.assertIn("outside pack", self.check(self.pack).stderr)

    def test_invalid_playback_and_incomplete_voice_are_reported(self):
        manifest = self.pack / "manifest.json"
        self.manifest["clips"][0]["is_base_idle"] = "false"
        manifest.write_text(json.dumps(self.manifest))
        self.assertIn("is_base_idle must be a boolean", self.check(self.pack).stderr)
        del self.legacy["voice"]["refText"]
        manifest.write_text(json.dumps(self.legacy))
        self.assertIn("voice.refText", self.check(self.pack).stderr)

    def test_root_archive_and_ambiguous_archive(self):
        path = self.root / "root.tar"
        with tarfile.open(path, "w") as archive:
            archive.add(self.pack, arcname=".")
        self.assertIn("2 clips", self.check(path).stdout)
        with tarfile.open(path, "a") as archive:
            archive.add(self.pack / "manifest.json", arcname="another/manifest.json")
        self.assertIn("Expected one manifest.json", self.check(path).stderr)

    def test_only_pack_files_and_regular_members(self):
        for name in ("../outside", "/outside"):
            with self.assertRaises(ValueError):
                pack_file(self.pack, name)
        for name, kind in (("../outside", tarfile.REGTYPE), ("link", tarfile.SYMTYPE)):
            path = self.root / "bad.tar"
            with tarfile.open(path, "w") as archive:
                item = tarfile.TarInfo(name)
                item.type = kind
                archive.addfile(item)
            self.assertIn("Unsupported archive member", self.check(path).stderr)
