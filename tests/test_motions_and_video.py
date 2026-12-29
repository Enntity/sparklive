# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for SparkLive auto-forge motion catalog, Studio SSE UX, and video composers."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
import unittest.mock
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio.api import mount_studio_routes  # noqa: E402
from studio.motions import REST_TAKES, STANDARD_MOTION_CATALOG, canon_motion_id  # noqa: E402


# The HTTP fixture returns placeholder bytes. Real decoded motion is exercised
# separately below. Only this fixture gets a simulated good verdict.
GOOD_TAKE = {
    "frames": 96, "motion": 0.017, "reach": 0.2, "zoom": 0.01, "residual": 0.08,
    "tilt": 0.01, "landing_offset": 0.01,
    "held": False, "head_travel": 0.01, "seam_db": 44, "posture": 0.02, "dip": 0.035, "sway": 0.03, "turn": 0.03, "vertical": 0.04,
}
TINY_MP4 = bytes.fromhex("00000018667479706d703432") + b"\x00" * 2048
TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _png(rgb: tuple[int, int, int]) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), rgb).save(buf, "PNG")
    return buf.getvalue()


PORTRAIT_PNG, EDITED_PNG = _png((9, 9, 9)), _png((200, 10, 10))


def _clip_latents(cid: str, frames: int) -> bytes:
    """What the mock engine returns for a filmed clip: five latents per 24 frames, told apart by id."""
    return bytes([sum(cid.encode()) % 251]) * (128 * 5 * (frames // 24) * 16 * 16 * 2)


class MotionAndVideoInterfaceTests(AioHTTPTestCase):
    async def get_application(self):
        from studio.motions import clip_quality

        def judge(path):
            return GOOD_TAKE.copy() if path.is_file() and path.read_bytes() == TINY_MP4 else clip_quality(path)

        patcher = unittest.mock.patch("studio.motions.clip_quality", judge)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._tmp = tempfile.TemporaryDirectory(prefix="sparklive-motions-test-")
        self.tmp_root = Path(self._tmp.name)
        self.packs_dir = self.tmp_root / "avatars"
        self.banks_dir = self.tmp_root / "banks"
        self.web_root = REPO_ROOT / "web"

        # Seed minimal avatar pack (`nova`)
        pack = self.packs_dir / "nova-avatar"
        (pack / "identity").mkdir(parents=True, exist_ok=True)
        (pack / "identity" / "home.png").write_bytes(TINY_PNG)
        (pack / "manifest.json").write_text(
            json.dumps({"schema_version": 2, "slug": "nova", "name": "Nova", "pack_tier": "minimal"}),
            encoding="utf-8",
        )

        # Mock Glitter server with resident FlashHead + LTX-2.5 + Qwen-Image
        self.forged_clips: dict[str, dict] = {}
        self.glitter_requests: list[tuple[str, dict]] = []
        self.engine_compiles = True  # the engine has the encoder that turns a filmed clip into bank latents
        self.stage: dict = {}  # what the engine says of its stage in /health, beyond the fixed part
        self.on_direct = None  # what a direction does to the stage
        self.during_forge = None  # something to do while a clip is being filmed
        self.paintings: list[bytes] = []
        self.takes_that_cut = 0
        self.streams, self.film_fails = True, False  # shows a film while it is made
        self.cut_to_size: list[bytes] = []  # the part of a painting that shows the avatar as large as at home
        self.filmed_through = b""
        self.scene_shows = 0  # how many times filming is turned away for a scene
        self.paints = True
        self.ideas = ""  # what the engine's mind says an avatar would do with its hands
        self.chat_preempted = 0
        self.film = b"\x80" * 48  # four moments of two pixels by two
        self.looks: list[str] = []  # what the engine's own eyes make of the next takes; "yes" after that
        self.sure = 0.9

        mock_glitter = web.Application()

        async def mock_health(_req):
            return web.json_response(
                {
                    "ok": True,
                    "entity": "nova",
                    "available_entities": ["nova"],
                    "state": "idle",
                    "capabilities": {
                        "tts": True,
                        "video": True,
                        "image_gen": True,
                        "video_gen": True,
                        "ltx_video": True,
                        "motion_forge": True,
                        "scene_compile": True,
                    },
                    **self.stage,
                }
            )

        async def mock_ltx_prompts(_req):
            return web.json_response(
                {
                    "ok": True,
                    "active_prompt": "std_idle_warm",
                    "prompts": [s["prompt_key"] for s in STANDARD_MOTION_CATALOG if "prompt_key" in s]
                    + ["std_return_home"],
                }
            )

        async def mock_encode_prompt(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/live/encode_prompt", body))
            return web.json_response({"ok": True, "name": f"dyn_{abs(hash(body['prompt'])) % 9999}"})

        async def mock_motion_clips(_req):
            std = []
            missing = []
            for s in STANDARD_MOTION_CATALOG:
                ready = s["id"] in self.forged_clips
                if not ready:
                    missing.append(s["id"])
                std.append(
                    {
                        "id": s["id"],
                        "title": s["title"],
                        "category": s["category"],
                        "mood": s["mood"],
                        "status": "ready" if ready else "missing",
                        "source": "dynamic_pack" if ready else "none",
                    }
                )
            return web.json_response(
                {
                    "ok": True,
                    "entity": "nova",
                    "motion_forge": True,
                    "ltx_video": True,
                    "standard": std,
                    "missing_standard": missing,
                    "bank": {"ok": True, "clips": []},
                    "dynamic": {"ok": True, "clips": list(self.forged_clips.values())},
                }
            )

        async def mock_forge(req):
            body = await req.json()
            if self.scene_shows:
                self.scene_shows -= 1
                return web.json_response({"ok": False, "scene_showing": True, "error": "a scene is showing"}, status=409)
            self.glitter_requests.append(("/v1/live/forge_gesture", body))
            cid = canon_motion_id(body.get("id") or body.get("gesture") or "")
            if self.during_forge:
                await self.during_forge()
            mp4_out = body.get("export_mp4_path")
            if mp4_out:
                p = Path(mp4_out)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(TINY_MP4)
            self.forged_clips[cid] = {
                "id": cid,
                "entity": "nova",
                "category": body.get("category", "gesture"),
                "mood": body.get("mood", "warm"),
                "one_shot": bool(body.get("one_shot", True)),
                "duration_s": 2.88,
                "prompt": body.get("prompt", ""),
            }
            frames = int(body.get("frames") or 72)
            if body.get("live_take"):
                self.forged_clips.pop(cid)
                look = {"preview_size": [8, 2], "preview_rgb_b64": base64.b64encode(self.film).decode("ascii")}
                self.takes_that_cut -= 1
                self.filmed_through = Path(body["pose_path"]).read_bytes() if body.get("pose_path") else b""
                went = {"ok": True, "id": cid, "live_take": True, "total_frames": 96, "cuts": self.takes_that_cut >= 0, **look}
                if not (body.get("stream") and self.streams):
                    return web.json_response(went)
                if self.film_fails:
                    went = {"ok": False, "error": "the scene changed"}
                return web.Response(text="".join(json.dumps(line) + "\n" for line in ({"ok": True, "on_screen": True, "id": cid}, went)))
            if body.get("keep_take") and not self.engine_compiles:
                return web.json_response({"ok": False, "error": "this engine has no clip encoder"}, status=400)
            compiled = {}
            if (body.get("bank_latents") or body.get("keep_take")) and self.engine_compiles:
                self.forged_clips.pop(cid)  # compiled for the bank: the engine keeps no raw copy
                compiled = {
                    "latent_b64": base64.b64encode(_clip_latents(cid, frames)).decode("ascii"),
                    "latent_shape": [128, 5 * (frames // 24), 16, 16],
                    "latent_dtype": "BF16",
                }
            return web.json_response(
                {
                    "ok": True,
                    "id": cid,
                    "total_frames": frames,
                    "gesture_frames": body.get("gesture_frames"),
                    "bookend_frame": body.get("bookend_frame"),
                    "duration_s": frames / 25,
                    "bookend_psnr_db": 46.2,
                    "mp4_path": mp4_out or "",
                    "mp4_bytes": len(TINY_MP4),
                    "b64_mp4": base64.b64encode(TINY_MP4).decode("ascii"),
                    **compiled,
                }
            )

        async def mock_direct(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/live/direct", body))
            if self.on_direct:
                self.on_direct(body)
            return web.json_response({"ok": True})

        async def mock_look(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/systemone", body))
            choice = self.looks.pop(0) if self.looks else "yes"
            return web.json_response({"ok": True, "answers": {"shows": {"choice": choice, "confidence": self.sure}}})

        async def mock_chat(req):
            body = await req.json()
            self.chat_headers = req.headers
            if self.chat_preempted:
                self.chat_preempted -= 1
                return web.json_response({"error": {"code": "INTERACTIVE_PRIORITY"}}, status=503)
            self.glitter_requests.append(("/v1/chat/completions", body))
            return web.json_response({"choices": [{"message": {"content": self.ideas if isinstance(self.ideas, str) else self.ideas.pop(0)}}]})

        async def mock_render_avatar(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/live/render_avatar_video", body))
            return web.json_response(
                {
                    "ok": True,
                    "engine": "glitter-flashhead-ltx25",
                    "frames": 75,
                    "duration_s": 3.0,
                    "data": [{"b64_json": base64.b64encode(TINY_MP4).decode("ascii")}],
                }
            )

        async def mock_images_edits(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/images/edits", body))
            if not self.paints:
                return web.json_response({"ok": False, "error": "not loaded"}, status=503)
            painted = self.paintings.pop(0) if self.paintings else EDITED_PNG
            return web.json_response(
                {"ok": True, "data": [{"b64_json": base64.b64encode(p).decode("ascii")} for p in (painted, *self.cut_to_size)]}
            )

        async def mock_images_gen(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/images/generations", body))
            return web.json_response(
                {"ok": True, "data": [{"b64_json": base64.b64encode(TINY_PNG).decode("ascii")}]}
            )

        async def mock_videos_gen(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/videos/generations", body))
            return web.json_response(
                {
                    "ok": True,
                    "model": "ltx25",
                    "frames": 120,
                    "duration_s": 4.8,
                    "data": [{"b64_json": base64.b64encode(TINY_MP4).decode("ascii")}],
                }
            )

        self.registered: list[dict] = []

        async def mock_encode_anchor(req):
            rgb = await req.read()
            assert len(rgb) == 512 * 512 * 3
            lat = base64.b64encode(rgb[:1] * (128 * 5 * 16 * 16 * 2)).decode("ascii")
            return web.json_response({"ok": True, "latent_b64": lat, "shape": [128, 5, 16, 16], "dtype": "BF16"})

        async def mock_register(req):
            self.registered.append(await req.json())
            return web.json_response({"ok": True})

        async def mock_switch(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/live/switch", body))
            self.stage["entity"] = body["entity"]
            return web.json_response({"ok": True})

        mock_glitter.router.add_post("/v1/live/switch", mock_switch)
        mock_glitter.router.add_post("/v1/live/encode_anchor", mock_encode_anchor)
        mock_glitter.router.add_post("/v1/live/register_entity", mock_register)
        mock_glitter.router.add_get("/health", mock_health)
        mock_glitter.router.add_get("/v1/live/ltx_prompts", mock_ltx_prompts)
        mock_glitter.router.add_post("/v1/live/encode_prompt", mock_encode_prompt)
        mock_glitter.router.add_get("/v1/live/motion_clips", mock_motion_clips)
        mock_glitter.router.add_post("/v1/live/forge_gesture", mock_forge)
        mock_glitter.router.add_post("/v1/live/direct", mock_direct)
        mock_glitter.router.add_post("/v1/systemone", mock_look)
        mock_glitter.router.add_post("/v1/chat/completions", mock_chat)
        mock_glitter.router.add_post("/v1/live/render_avatar_video", mock_render_avatar)
        mock_glitter.router.add_post("/v1/images/edits", mock_images_edits)
        mock_glitter.router.add_post("/v1/images/generations", mock_images_gen)
        mock_glitter.router.add_post("/v1/videos/generations", mock_videos_gen)

        self.glitter_server = TestServer(mock_glitter)
        await self.glitter_server.start_server()
        self.engine_url = str(self.glitter_server.make_url("")).rstrip("/")

        self.live_viewers_active = False
        app = web.Application()
        mount_studio_routes(
            app,
            engine_url=self.engine_url,
            web_root=self.web_root,
            packs_root=self.packs_dir,
            banks_dir=self.banks_dir,
            is_live_active=lambda: self.live_viewers_active,
        )
        return app

    async def tearDownAsync(self):
        await super().tearDownAsync()
        await self.glitter_server.close()
        self._tmp.cleanup()

    async def test_an_idle_is_a_forward_performance_that_comes_home(self):
        async with self.client.post(
            "/v1/studio/motions/ensure",
            json={"entity": "nova", "clips": ["idle-warm", "idle-curious", "nod"], "background": False},
        ) as r:
            self.assertTrue((await r.json())["ok"])
        filmed = {b["id"]: b for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"}
        encoded = {b["prompt"] for path, b in self.glitter_requests if path == "/v1/live/encode_prompt"}

        # a free performance, then a bridge back to the portrait and a landing on it; never a loop
        for cid in ("idle-warm", "idle-curious"):
            clip = filmed[cid]
            self.assertEqual((clip["decoupled_return"], clip["bookend_home"], clip["bookend_settle"]), (True, True, False))
            self.assertEqual(clip["tail_blend_frames"], 10)
            self.assertFalse(clip["one_shot"])
            # a mood is an excursion from the portrait, not a different still
            self.assertTrue(clip["image_path"].endswith("identity/home.png"))
        # Both run for 4.8 s. Rest gives more time to the return.
        accent, rest = filmed["idle-curious"], filmed["idle-warm"]
        self.assertEqual((accent["frames"], accent["gesture_frames"]), (120, 73))
        self.assertNotIn("pass_latents", accent)
        self.assertEqual((rest["frames"], rest["gesture_frames"], rest["pass_latents"]), (120, 33, 14))
        self.assertEqual([p for p, _ in self.glitter_requests if p == "/v1/images/edits"], [])
        # each idle is directed in its own words; the camera is described, never a zoom to avoid
        directions = [t for t in encoded if "Static" in t]
        self.assertEqual(len(directions), 3)
        self.assertTrue(any("nods yes once" in t for t in directions))
        self.assertFalse(any("zoom" in t.lower() for t in directions))
        self.assertNotEqual(filmed["idle-warm"]["prompt"], filmed["idle-curious"]["prompt"])
        self.assertTrue(filmed["idle-warm"]["prompt"].startswith("dyn_"))
        # The listening nod has a short free beat and a dedicated return.
        self.assertTrue(filmed["nod"]["bookend_home"])
        nod = filmed["nod"]
        self.assertEqual((nod["frames"], nod["gesture_frames"], nod["bookend_frame"]), (48, 17, 31))
        self.assertTrue(nod["decoupled_return"])
        self.assertFalse(nod["bookend_settle"])
        self.assertEqual(filmed["nod"]["tail_blend_frames"], 10)
        # every clip is brought onto the portrait's tones, so the light does not change between clips
        self.assertTrue(all(body["match_portrait_tone"] for body in filmed.values()))

    async def test_every_mood_with_an_idle_is_one_the_bank_names(self):
        from studio.builder import IDLE_MOODS, _read_safetensors
        from studio.motions import STANDARD_MOTION_CATALOG

        filmed = {c["mood"] for c in STANDARD_MOTION_CATALOG if c["category"] == "idle"}
        self.assertEqual(filmed - {"warm", "soft", "angry", "upset"}, set(IDLE_MOODS))
        # and every one of those faces is the portrait itself
        bank, manifest = await self._build_nova_bank()
        self.assertEqual(set(json.loads(manifest.read_text())["anchors"]), {"neutral", "warm", *IDLE_MOODS})
        tensors = _read_safetensors(bank)
        self.assertEqual({tensors[f"anchor.{m}"][2] for m in IDLE_MOODS}, {tensors["anchor.neutral"][2]})

    async def test_an_avatar_has_a_face_for_each_mood_and_rests_concerned_when_things_are_sad(self):
        from studio.builder import _read_safetensors
        from studio.motions import FACES, STANDARD_MOTION_CATALOG

        bank, manifest = await self._build_nova_bank()
        seen = list(FACES)
        self.assertEqual(seen[0], "soft")
        painted = [_png((30 + i, 9, 9)) for i in range(len(seen) + 1)]
        # The first painting moved the head, the second still smiles. Neither is used.
        self.paintings = [EDITED_PNG, *painted]
        self.looks = ["smile", *seen]
        filmed = await self._film("idle-soft", "idle-soft-b")
        faces = self.packs_dir / "nova-avatar" / "identity" / "faces"
        self.assertEqual({p.stem: p.read_bytes() for p in faces.iterdir()}, dict(zip(seen, painted[1:])))
        paints = [b for p, b in self.glitter_requests if p == "/v1/images/edits"]
        self.assertEqual(len(paints), len(seen) + 2)  # once for the avatar, not once a clip
        # Each is judged beside the portrait. On a face that is stern anyway, concern shows in no other way.
        looks = [b for p, b in self.glitter_requests if p == "/v1/systemone" and "angry" in b["questions"]["shows"].get("criteria", {})]
        self.assertEqual(len(looks), len(seen) + 1)
        # Hurt looks much like concern, so it is no choice against it.
        self.assertNotIn("upset", looks[0]["questions"]["shows"]["criteria"])
        from io import BytesIO

        from PIL import Image

        both = Image.open(BytesIO(base64.b64decode(looks[-1]["images"][0].split(",")[1])))
        self.assertGreater(both.width, 2 * both.height)
        self.assertEqual(both.getpixel((both.width - 9, 9)), (30 + len(seen), 9, 9))
        self.assertTrue(all(b["image_path"].endswith("identity/home.png") and "now" not in b for b in paints))
        # It rests on clips that start and end on the concerned face, and no smile is asked for in them.
        for clip in filmed.values():
            self.assertTrue(clip["image_path"].endswith("identity/faces/soft.png"))
            self.assertNotIn("smile", clip["prompt"])
        tensors, meta = _read_safetensors(bank), json.loads(manifest.read_text())
        self.assertEqual({k[5:] for k in tensors if k.startswith("face.")}, set(FACES))
        self.assertEqual(tensors["anchor.soft"], tensors["face.soft"])
        self.assertEqual(len(tensors["color.soft"][2]), 512 * 512 * 3)
        clips = {c["id"]: c for c in meta["clips"]}
        self.assertEqual([(c["mood"], c["anchor_mood"], c["is_base_idle"]) for c in clips.values()], [("soft", "soft", True)] * 2)
        self.assertEqual(meta["idle_mood_families"]["soft"], ["soft"])
        # Every other mood only speaks with its face, and rests as before.
        self.assertEqual(tensors["anchor.curious"], tensors["anchor.neutral"])
        self.assertEqual(meta["idle_mood_families"]["curious"], ["curious", "warm"])
        own = json.loads((self.packs_dir / "nova-avatar" / "manifest.json").read_text())["clips"]
        self.assertEqual([c["anchor_mood"] for c in own], ["soft", "soft"])
        self.assertEqual({s["id"] for s in STANDARD_MOTION_CATALOG if s.get("home")}, {"idle-soft", "idle-soft-b", "idle-angry", "idle-upset"})
        # An avatar made before there was a mood gets the face it lacks, and keeps the ones it has.
        (faces / "angry.png").unlink()
        self.paintings, self.looks = [_png((45, 9, 9))], ["angry"]
        await self._film("idle-angry")
        self.assertEqual((faces / "angry.png").read_bytes(), _png((45, 9, 9)))
        self.assertEqual((faces / "soft.png").read_bytes(), painted[1])

    async def _give_speech(self):
        from studio.api import MOTION_MANAGER_KEY

        return await asyncio.to_thread(self.app[MOTION_MANAGER_KEY].give_speech, "nova")

    async def test_a_mouth_that_is_one_drawn_line_speaks_from_paintings_of_it_open(self):
        from studio.builder import IDLE_MOODS, _read_safetensors
        from studio.motions import FACES, find_standard_motion

        bank, manifest = await self._build_nova_bank()
        before = _read_safetensors(bank)
        # The first painting kept the mouth shut, and nothing shows amusement in the middle of a word.
        tries = [_png((30 + i, 9, 9)) for i in range(len(FACES) + 2 + 7)]
        self.paintings = list(tries)
        self.looks = ["line", "closed", "open", "open", *["closed"] * 8, *["open"] * (len(FACES) - 2)]
        self.assertTrue(await self._give_speech())
        paints = [b for p, b in self.glitter_requests if p == "/v1/images/edits"]
        self.assertEqual(len(paints), len(tries))
        self.assertTrue(all("in the middle of saying a word" in b["prompt"] for b in paints))
        self.assertIn("sad eyebrows", paints[2]["prompt"])
        self.assertFalse(any("lips closed" in b["prompt"] or "lips pressed" in b["prompt"] or "{" in b["prompt"] for b in paints))
        # Every mood has a face to speak with, and the one that could not be painted has the usual one.
        after = _read_safetensors(bank)
        faces = {k[5:]: v for k, v in after.items() if k.startswith("face.")}
        self.assertEqual(set(faces), {"neutral", "warm", *FACES, *IDLE_MOODS})
        self.assertEqual(faces["smile"], faces["neutral"])
        self.assertNotEqual(faces["soft"], faces["neutral"])
        # It rests as before.
        self.assertEqual({k: v for k, v in after.items() if not k.startswith("face.")}, before)
        kept = self.packs_dir / "nova-avatar" / "identity" / "faces" / "talking"
        self.assertEqual({p.stem for p in kept.iterdir()}, {"neutral", *FACES} - {"smile"})
        self.assertEqual((self.packs_dir / "nova-avatar" / "bank" / bank.name).read_bytes(), bank.read_bytes())

        # Concerned, it rests with its lips together and speaks with them apart. No other mood is painted again.
        self.paintings, self.looks = [_png((46, 9, 9))], ["soft"]
        self.glitter_requests.clear()
        await self._film("idle-soft")
        self.assertEqual(len([1 for p, _ in self.glitter_requests if p == "/v1/images/edits"]), 1)
        rests = _read_safetensors(bank)
        self.assertEqual({k: v for k, v in rests.items() if k.startswith("face.")}, {f"face.{m}": v for m, v in faces.items()})
        self.assertNotIn(rests["anchor.soft"], (faces["soft"], before["anchor.neutral"]))

    async def test_lips_and_mouths_nobody_is_sure_of_are_left_alone(self):
        bank, _ = await self._build_nova_bank()
        before = bank.read_bytes()
        for seen, sure in (("lips", 0.9), ("other", 0.9), ("line", 0.55)):
            self.looks, self.sure = [seen], sure
            self.assertFalse(await self._give_speech())
        self.assertEqual(bank.read_bytes(), before)
        self.assertFalse([1 for p, _ in self.glitter_requests if p == "/v1/images/edits"])

    async def test_a_mouth_that_no_painting_opens_changes_nothing(self):
        bank, _ = await self._build_nova_bank()
        before = bank.read_bytes()
        self.paintings, self.looks = [_png((30, 9, 9))] * 8, ["line", *["closed"] * 8]
        with self.assertRaisesRegex(RuntimeError, "mouth open"):
            await self._give_speech()
        self.assertEqual(bank.read_bytes(), before)

    async def test_an_avatar_whose_concern_cannot_be_painted_goes_without(self):
        bank, manifest = await self._build_nova_bank()
        before = bank.read_bytes()
        self.paints = False
        async with self.client.post("/v1/studio/motions/ensure",
                                    json={"entity": "nova", "clips": ["idle-soft"], "background": False}) as r:
            self.assertFalse((await r.json())["ok"])
        self.assertEqual(bank.read_bytes(), before)
        self.assertEqual(json.loads(manifest.read_text())["clips"], [])

    async def _build_nova_bank(self):
        from studio.builder import compile_minimal_bank_via_glitter

        home = self.packs_dir / "nova-avatar" / "identity" / "home.png"
        home.write_bytes(PORTRAIT_PNG)
        return await asyncio.get_running_loop().run_in_executor(
            None, compile_minimal_bank_via_glitter, self.engine_url, "nova", "Nova", home, self.banks_dir
        )

    async def _film(self, *clips):
        async with self.client.post(
            "/v1/studio/motions/ensure", json={"entity": "nova", "clips": list(clips), "background": False}
        ) as r:
            self.assertTrue((await r.json())["ok"])
        return {b["id"]: b for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"}

    async def test_a_filmed_clip_is_compiled_into_the_avatars_bank(self):
        from studio.builder import IDLE_MOODS, _read_safetensors

        bank, manifest = await self._build_nova_bank()
        filmed = await self._film(
            "idle-warm", "idle-warm-b", "idle-breath", "idle-curious", "idle-think", "idle-smile", "nod", "smile"
        )
        # the smile gesture shares its name with the smile mood, which the bank must keep: it stays as filmed
        self.assertEqual([cid for cid, body in filmed.items() if not body.get("bank_latents")], ["smile"])
        self.assertIn("smile", self.forged_clips)

        tensors = _read_safetensors(bank)
        # the bank keeps its faces and gains each clip as latents, the form hand-made packs use
        self.assertEqual(tensors["anchor.curious"][2], tensors["anchor.neutral"][2])
        self.assertEqual(tensors["clip.idle-warm"], ("BF16", [128, 25, 16, 16], _clip_latents("idle-warm", 120)))
        easy = filmed["idle-warm-b"]
        self.assertEqual((easy["frames"], easy["gesture_frames"], easy["pass_latents"], easy["bookend_frame"]),
                         (120, 33, 14, 84))
        self.assertEqual(tensors["clip.idle-warm-b"], ("BF16", [128, 25, 16, 16], _clip_latents("idle-warm-b", 120)))
        self.assertEqual(tensors["clip.idle-breath"], ("BF16", [128, 25, 16, 16], _clip_latents("idle-breath", 120)))
        self.assertEqual(tensors["clip.nod"], ("BF16", [128, 10, 16, 16], _clip_latents("nod", 48)))
        meta = json.loads(manifest.read_text())
        clips = {c["id"]: c for c in meta["clips"]}
        self.assertEqual({k for k in tensors if k.startswith("clip.")}, {f"clip.{cid}" for cid in clips})
        warm = clips["idle-warm"]
        self.assertEqual((warm["mood"], warm["one_shot"], warm["is_base_idle"], warm["bookended"]), ("warm", False, True, True))
        self.assertEqual((warm["num_frames_25fps"], warm["num_latents"], warm["num_chunks"]), (120, 25, 5))
        # a clip to rest on stays near the portrait, so the engine may leave it part-way for a
        # gesture or a change of mood; a gesture is left as the engine plays gestures
        self.assertEqual(warm["anchor_mood"], "neutral")
        self.assertNotIn("playback_style", warm)
        self.assertNotIn("playback_style", clips["nod"])
        # an accent is a performance: the engine plays it to its end, where it comes home
        self.assertEqual(clips["idle-breath"]["playback_style"], "performance")
        # she rests on the quiet clips; a move a viewer would know again, a mood's own included, is an accent
        self.assertEqual({cid for cid, c in clips.items() if c["is_base_idle"]}, {"idle-warm", "idle-warm-b"})
        self.assertEqual((clips["idle-curious"]["mood"], clips["idle-curious"]["playback_style"]), ("curious", "performance"))
        # a gesture is asked for by its own name
        self.assertEqual((clips["nod"]["mood"], clips["nod"]["one_shot"], clips["nod"]["is_base_idle"]), ("nod", True, False))
        # every mood rests on the warm clips
        self.assertEqual(meta["idle_mood_families"], {"neutral": ["warm"], **{m: [m, "warm"] for m in IDLE_MOODS}})
        # the engine is given the new bank once, when the filming is over, and nobody is moved off stage
        self.assertEqual(len(self.registered), 1)
        self.assertEqual((self.registered[0]["entity"], self.registered[0]["switch_to"]), ("nova", False))
        self.assertTrue(self.registered[0]["bank_path"].endswith("nova_wander_bank.safetensors"))

        # filming a clip again replaces it
        self.forged_clips.clear()
        async with self.client.post(
            "/v1/studio/motions/ensure",
            json={"entity": "nova", "clips": ["idle-warm"], "background": False, "force": True},
        ) as r:
            self.assertTrue((await r.json())["ok"])
        again = json.loads(manifest.read_text())
        self.assertEqual([c["id"] for c in again["clips"]].count("idle-warm"), 1)
        self.assertEqual(sorted(c["id"] for c in again["clips"]), sorted(clips))

    async def test_a_hand_made_pack_keeps_its_bank(self):
        bank, manifest = await self._build_nova_bank()
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "pack_tier": "full"}))
        before = bank.read_bytes(), manifest.read_bytes()
        filmed = await self._film("idle-warm")
        # the clip stays with the engine as filmed, as it always has for these packs
        self.assertFalse(filmed["idle-warm"].get("bank_latents"))
        self.assertEqual((bank.read_bytes(), manifest.read_bytes()), before)
        self.assertEqual(self.registered, [])

    async def test_a_finished_pack_takes_new_moves_and_keeps_the_clips_it_came_with(self):
        from studio.builder import _read_safetensors

        bank, manifest = await self._build_nova_bank()
        await self._film("nod")
        pack = self.packs_dir / "nova-avatar"
        for file in (manifest, pack / "manifest.json"):
            file.write_text(json.dumps({**json.loads(file.read_text()), "pack_tier": "full", "chunked_bookends": True}))
        nod = _read_safetensors(bank)["clip.nod"]
        self.glitter_requests.clear()
        async with self.client.post("/v1/studio/motions/ensure", json={
            "entity": "nova", "clips": ["thumbs-up", "nod", "idle-warm"], "background": False, "force": True,
        }) as r:
            self.assertTrue((await r.json())["ok"])
        filmed = {b["id"]: b for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"}
        self.assertEqual([cid for cid, b in filmed.items() if b.get("bank_latents") or b.get("keep_take")], ["new-take"])
        meta = json.loads(manifest.read_text())
        self.assertEqual((meta["pack_tier"], [c["id"] for c in meta["clips"]]), ("full", ["nod", "thumbs-up"]))
        self.assertEqual(_read_safetensors(bank)["clip.nod"], nod)
        # the avatar's own folder carries what the engine plays, so a copy of it brings the new move
        for file in (bank, manifest):
            self.assertEqual((pack / "bank" / file.name).read_bytes(), file.read_bytes())
        # a move added here can be taken out again; one the pack came with cannot
        for cid, status in (("nod", 404), ("thumbs-up", 200)):
            async with self.client.delete(f"/v1/studio/motions/nova/{cid}") as r:
                self.assertEqual(r.status, status)
        self.assertEqual([c["id"] for c in json.loads(manifest.read_text())["clips"]], ["nod"])
        self.assertFalse((pack / "clips" / "thumbs-up.mp4").exists())
        self.assertEqual((pack / "bank" / bank.name).read_bytes(), bank.read_bytes())

    async def test_an_avatar_learns_the_gestures_it_is_asked_for_and_forgets_the_oldest(self):
        from studio import motions
        from studio.api import MOTION_MANAGER_KEY

        bank, manifest = await self._build_nova_bank()
        await self._film("nod")
        manager = self.app[MOTION_MANAGER_KEY]
        shown = []
        learn = lambda name, words="": asyncio.to_thread(manager.learn, "nova", name, words, lambda cid: shown.append(cid))
        filmed = lambda: [b["id"] for path, b in self.glitter_requests if path == "/v1/live/forge_gesture" and b.get("live_take")]
        self.glitter_requests.clear()
        with patch.object(motions, "GESTURES_KEPT", 2):
            self.assertTrue(await learn("Blow a Kiss", "Blow a kiss toward the camera."))
            self.assertTrue(await learn("blow a kiss"))
            self.assertTrue(await learn("nod"))
            self.assertEqual(shown, ["blow-a-kiss", "blow-a-kiss", "nod"])
            self.assertEqual(filmed(), ["blow-a-kiss"])  # once: afterwards it is the avatar's own
            pack = json.loads((self.packs_dir / "nova-avatar" / "manifest.json").read_text())
            self.assertEqual(pack["clips"][-1]["prompt"], "Blow a kiss toward the camera.")
            await learn("salute", "Give a crisp salute.")
            for age, cid in ((90, "nod"), (60, "blow-a-kiss"), (30, "salute")):
                then = time.time() - age
                os.utime(self.packs_dir / "nova-avatar" / "clips" / f"{cid}.mp4", (then, then))
            await learn("blow a kiss")  # used again, so the salute is now the oldest
            await learn("thumbs-up")  # a standard move, and the avatar's for good
            await learn("bow", "Bow politely.")
        self.assertEqual([c["id"] for c in json.loads(manifest.read_text())["clips"]],
                         ["nod", "blow-a-kiss", "thumbs-up", "bow"])
        self.assertFalse((self.packs_dir / "nova-avatar" / "clips" / "salute.mp4").exists())
        self.glitter_requests.clear()
        # A film that cuts to the gesture is not one to keep. Another through the same painting would cut too.
        self.takes_that_cut = 1
        self.assertFalse(await learn("fold-arms", "Fold both arms."))
        self.assertEqual((filmed(), shown[-1]), (["fold-arms"], "fold-arms"))  # seen all the same
        self.assertNotIn("fold-arms", [c["id"] for c in json.loads(manifest.read_text())["clips"]])
        self.glitter_requests.clear()
        # How an avatar rests, and its moods, are not gestures to be learned in passing.
        shown.clear()
        self.assertFalse(await learn("idle-warm", "Stare."))
        self.assertTrue(await learn("smile"))
        self.assertEqual((shown, filmed()), (["smile"], []))

    async def test_an_avatar_loses_a_gesture_that_is_not_like_it(self):
        from studio.api import MOTION_MANAGER_KEY

        _, manifest = await self._build_nova_bank()
        await self._film("nod")
        manager, shown = self.app[MOTION_MANAGER_KEY], []
        learn = lambda name, scene="": asyncio.to_thread(manager.learn, "nova", name, "Do it.", shown.append, scene)
        forget = lambda name: asyncio.to_thread(manager.forget, "nova", name)
        has = lambda: [c["id"] for c in json.loads(manifest.read_text())["clips"]]
        filmed = lambda: [b["id"] for path, b in self.glitter_requests if path == "/v1/live/forge_gesture" and b.get("live_take")]
        # "That is not me", said while it is still being filmed: it is not kept.
        made = asyncio.create_task(learn("Bow"))
        await asyncio.sleep(.02)
        self.assertTrue(await forget("bow"))
        self.assertTrue(await made)
        self.assertEqual((shown, has()), (["bow"], ["nod"]))
        self.assertFalse((self.packs_dir / "nova-avatar" / "clips" / "bow.mp4").exists())
        self.assertFalse(await forget("nod"))  # it came with this one
        self.assertEqual(has(), ["nod"])
        self.assertTrue(await forget("never made"))
        # Nor does a dream play its own film of it again.
        await learn("bow", "dream-0a1")
        self.assertTrue(await forget("bow"))
        self.glitter_requests.clear()
        await learn("bow", "dream-0a1")
        self.assertEqual(filmed(), ["dream-0a1-bow"])

    async def test_an_avatar_keeps_the_dreams_it_goes_back_to(self):
        from studio import motions

        manager, assets = motions.MotionForgeManager(engine_url="", packs_root=self.packs_dir, banks_dir=self.banks_dir), self.packs_dir.parent / "assets"
        scenes = assets / "scene_cache"
        scenes.mkdir(parents=True)
        for age, name in enumerate(("nova_dream-new", "nova_dream-beach", "nova_dream-old", "nova-two_dream-hers", "nova_portrait")):
            for file in (scenes / f"{name}.png{end}" for end in ("", ".prompt", ".rests", ".face")):
                file.write_bytes(b"x")
                os.utime(file, (time.time() - 60 * (age + 1),) * 2)
        left = lambda: sorted(file.name for file in scenes.iterdir())
        with patch.dict(os.environ, {"SPARKLIVE_ASSETS_DIR": str(assets)}), patch.object(motions, "DREAMS_KEPT", 2):
            manager.dreamt("nova", "dream-old")  # gone back to, so the beach is the oldest now
        self.assertEqual(left(), sorted(f"{name}{end}" for end in (".png", ".png.prompt", ".png.rests", ".png.face")
                                        for name in ("nova_dream-new", "nova_dream-old", "nova-two_dream-hers", "nova_portrait")))
        with patch.dict(os.environ, {"SPARKLIVE_ASSETS_DIR": ""}):
            manager.dreamt("nova", "dream-old")  # the engine's files are not to be seen from here
        with patch.dict(os.environ, {"SPARKLIVE_ASSETS_DIR": str(assets)}):
            manager.remove_avatar("nova")  # and an avatar that goes takes its dreams along
        self.assertEqual(left(), [f"{name}{end}" for name in ("nova-two_dream-hers", "nova_portrait") for end in (".png", ".png.face", ".png.prompt", ".png.rests")])

    async def test_a_pack_says_how_its_avatar_comes_across(self):
        from bridge.call_contract import Registry
        from gateway.pack_sync import compute_pack_digest
        from studio.api import MOTION_MANAGER_KEY

        await self._build_nova_bank()
        manager, pack = self.app[MOTION_MANAGER_KEY], self.packs_dir / "nova-avatar"
        kept = lambda: json.loads((pack / "manifest.json").read_text())
        before = kept()
        self.assertEqual(manager.inspect_entity_motions("nova")["manner"], {})
        self.assertEqual(manager.find_manner("nova", ""), {})  # nothing to write it from
        self.ideas = "I would rather not."
        with self.assertRaises(ValueError):  # and is asked again
            await asyncio.to_thread(manager.find_manner, "nova", "You sing sea shanties.")
        self.assertEqual(kept(), before)
        self.ideas = '{"like": "a retired pirate", "surprises": "often", "pause": "never", "talk": "You growl."}'
        manner = {"like": "a retired pirate", "talk": "You growl.", "surprises": 60, "pause": 0}
        with tempfile.TemporaryDirectory() as state, patch.dict("os.environ", {"SPARKLIVE_RUNTIME_BINDINGS": ""}):
            manager.registry = Registry(state)
            manager.registry.enroll("nova", "lite", "session-nova", ["node"], digest=compute_pack_digest(pack)[0])
            try:
                self.assertEqual(await asyncio.to_thread(manager.find_manner, "nova", "You sing sea shanties."), manner)
                manager.registry.approved("nova", pack)  # as it is now
            finally:
                manager.registry = None
        self.assertEqual({**kept(), "manner": None}, {**before, "manner": None})
        self.assertEqual(manager.inspect_entity_motions("nova")["manner"], manner)
        self.glitter_requests.clear()
        self.assertEqual(await asyncio.to_thread(manager.find_manner, "nova", "You sing sea shanties."), manner)
        self.assertEqual(self.glitter_requests, [])  # once
        self.ideas = '{"like": "a shy nurse", "talk": "You whisper."}'
        self.assertEqual((await asyncio.to_thread(manager.find_manner, "nova", "You are a nurse now."))["like"], "a shy nurse")
        # What somebody wrote themselves stays, whoever the avatar becomes.
        mine = {"like": "a close friend", "pause": 4}
        self.assertEqual(await asyncio.to_thread(manager.find_manner, "nova", "You are a nurse now.", {**mine, "mood": "x"}), mine)
        self.assertEqual((await asyncio.to_thread(manager.find_manner, "nova", "You are a cook now."), kept()["manner"]), (mine, mine))
        # A film would take the engine from the mind, so it waits for the one that is on.
        self.glitter_requests.clear()
        with manager._filming:
            asked = asyncio.create_task(asyncio.to_thread(manager.find_manner, "nova", "You are a cook now.", {}))
            await asyncio.sleep(.1)
            self.assertEqual(self.glitter_requests, [])
        self.assertEqual((await asked)["like"], "a shy nurse")
        await asyncio.to_thread(manager.find_manner, "nova", "You are a cook now.", mine)
        # An empty one gives it back to the mind, which needs a persona for it.
        self.assertEqual(await asyncio.to_thread(manager.find_manner, "nova", " ", {}), mine)
        self.assertEqual((await asyncio.to_thread(manager.find_manner, "nova", "You are a cook now.", {}))["like"], "a shy nurse")

    async def test_a_gesture_asked_for_twice_is_filmed_once(self):
        from studio import motions
        from studio.api import MOTION_MANAGER_KEY

        await self._build_nova_bank()
        manager, shown = self.app[MOTION_MANAGER_KEY], []
        self.glitter_requests.clear()
        first = asyncio.create_task(asyncio.to_thread(manager.learn, "nova", "Strumming a toy guitar", "The person strums it.", shown.append))
        await asyncio.sleep(.02)
        again = asyncio.create_task(asyncio.to_thread(manager.learn, "nova", "strumming a toy guitar", "Strum.", shown.append))
        self.assertEqual(await asyncio.gather(first, again), [True, True])
        self.assertEqual(shown, ["strumming-a-toy-guitar"] * 2)
        self.assertEqual(len([1 for p, b in self.glitter_requests if p == "/v1/live/forge_gesture" and b.get("live_take") and not b.get("keep_take")]), 1)
        # Somebody who waits for it gets to see it without a look at it. Nobody waits to hear whether it is kept, and unseen it is not.
        with patch.object(motions, "_ask", side_effect=RuntimeError("HTTP 503: fg_busy")) as look:
            for name, show, work in (("Ringing a toy bell", None, "rings a bell"), ("Ring a toy bell", shown.append, "")):
                self.assertFalse(await asyncio.to_thread(manager._film_for_call, "nova", motions.canon_motion_id(name), "The person rings it.", show, work=work))
                self.assertEqual({c.args[2] for c in look.call_args_list}, {2.0, 20.0} if show else {20.0})
                look.reset_mock()
        self.assertEqual(shown[2:], ["ring-a-toy-bell"])

    async def test_an_avatar_without_work_gets_the_standard_clips_for_it(self):
        from studio import motions
        from studio.api import MOTION_MANAGER_KEY

        _, manifest = await self._build_nova_bank()
        manager = self.app[MOTION_MANAGER_KEY]
        work = {cid: spec["work"] for cid, spec in motions._CATALOG_BY_ID.items() if spec.get("work")}
        self.glitter_requests.clear()
        self.assertEqual(await asyncio.to_thread(manager.give_work, "nova"), list(work))
        self.assertNotIn("/v1/chat/completions", [p for p, _ in self.glitter_requests])  # nothing is thought up
        # Whoever works is not smiling into the camera.
        self.assertTrue(all("absorbed, lips closed." in b["prompt"] for p, b in self.glitter_requests if p == "/v1/images/edits"))
        self.assertEqual(manager._work("nova"), work)
        # They stay, however many gestures it learns on calls, and are filmed once.
        with patch.object(motions, "GESTURES_KEPT", 1):
            for name in ("salute", "bow"):
                await asyncio.to_thread(manager.learn, "nova", name, "Do it.", lambda *_: None)
        self.assertEqual([c["id"] for c in json.loads(manifest.read_text())["clips"]], [*work, "bow"])
        self.assertEqual(await asyncio.to_thread(manager.give_work, "nova"), [])

    async def test_a_pack_with_work_of_its_own_gets_no_other(self):
        from studio.api import MOTION_MANAGER_KEY

        await self._build_nova_bank()
        manager = self.app[MOTION_MANAGER_KEY]
        with patch.object(manager, "_work", lambda slug: {"loupe": "turns a loupe"}):
            self.assertEqual(await asyncio.to_thread(manager.give_work, "nova"), [])

    async def test_filming_everything_an_avatar_lacks_includes_its_work(self):
        from studio.api import MOTION_MANAGER_KEY

        await self._build_nova_bank()
        manager = self.app[MOTION_MANAGER_KEY]
        select = manager._select_specs
        with patch.object(manager, "_select_specs",  # it has every standard clip
                          lambda *a, **k: select(*a, **k) if k.get("custom_clips") else []):
            self.assertTrue((await manager.ensure_standard_motions("nova", background=False))["ok"])
            self.assertTrue(manager._work("nova"))
            self.assertTrue((await manager.ensure_standard_motions("nova", background=False))["already_complete"])

    async def test_a_new_gesture_is_looked_at_then_shown_then_saved(self):
        from studio.api import MOTION_MANAGER_KEY

        _, manifest = await self._build_nova_bank()
        manager = self.app[MOTION_MANAGER_KEY]
        order = []
        learn = lambda name, words: asyncio.to_thread(
            manager.learn, "nova", name, words, lambda cid: self.glitter_requests.append(("shown", {"id": cid})))
        names = {"/v1/images/edits": "paint", "/v1/systemone": "look", "/v1/live/encode_prompt": "read"}
        steps = lambda: ["film" if b.get("live_take") else "save" if b.get("keep_take") else names.get(path, path)
                         for path, b in self.glitter_requests]
        bank = lambda: [c["id"] for c in json.loads(manifest.read_text())["clips"]]
        self.glitter_requests.clear()
        self.assertTrue(await learn("salute", "Hand to brow."))
        # Its pose is painted and looked at before it is filmed, which takes the longest. The film is on screen while
        # it is made, and looked at afterwards.
        self.assertEqual(steps(), ["read", "paint", "look", "film", "shown", "look", "save"])
        paint, look, film = (b for _, b in self.glitter_requests[1:4])
        self.assertIn("salute gesture at its height: Hand to brow. ", paint["prompt"])
        self.assertEqual((paint["image_path"], paint["now"], film["stream"]), (film["image_path"], True, True))
        self.assertFalse(Path(film["pose_path"]).exists())
        # Up, there, and home again, each with room to get there, or things come and go in a single frame.
        # And in about three seconds, made in one pass, or the hands hang there without moving.
        self.assertLess(film["home_frame"], film["frames"])
        self.assertLessEqual(24, film["home_frame"] - film["pose_frame"])
        self.assertLessEqual(24, film["pose_frame"])
        self.assertEqual(film["frames"], 72)
        self.assertLess(film["frames"], 8 * film["pass_latents"] - 6)
        self.assertEqual(film["frames"] % 24, 0)  # a bank plays blocks of 24
        self.assertEqual([film[k] for k in ("decoupled_return", "bookend_home", "bookend_settle")], [False, True, False])
        kept = self.glitter_requests[-1][1]
        self.assertEqual((kept["bookend_settle"], kept["image_path"]), (True, film["image_path"]))
        self.assertRegex(self.glitter_requests[0][1]["prompt"], "from below.* Salute: Hand to brow. .* back down")
        self.assertNotIn("return_prompt", film)  # the same words to the end, or it can cut to another picture
        self.assertIn("salute", json.dumps(look["questions"]))
        self.assertFalse(look["remember"])
        self.assertEqual(bank(), ["salute"])

        # A picture of something else is painted again.
        self.glitter_requests.clear()
        self.looks = ["nothing", "yes"]
        self.assertTrue(await learn("bow", "Bow politely."))
        self.assertEqual(steps(), ["read", "paint", "look", "paint", "look", "film", "shown", "look", "save"])
        self.assertNotEqual(*[b["seed"] for p, b in self.glitter_requests if p == "/v1/images/edits"])

        # A film that lost the gesture on its way through a good picture is not one to keep. Any moment of it will do.
        for seen, kept in ((["nothing"] * 3 + ["yes"], True), (["something_else"] * 4, False)):
            self.glitter_requests.clear()
            self.looks = ["yes", *seen]
            self.assertEqual(await learn("curtsy" if kept else "heart", "Both hands."), kept)
            # Nobody waits for that look.
            self.assertEqual(steps(), ["read", "paint", "look", "film", "shown", *["look"] * 4, *["save"] * kept])

        # Some gestures no picture shows. The film goes through the last one, and may show it.
        self.glitter_requests.clear()
        self.looks = ["nothing", "nothing", "yes"]
        self.assertTrue(await learn("shimmy", "Shake the shoulders."))
        self.assertEqual(steps(), ["read", "paint", "look", "paint", "look", "film", "shown", "look", "save"])
        self.assertIn("pose_path", next(b for _, b in self.glitter_requests if b.get("live_take")))

        # A painting from further away is cut to the avatar's own size, unless what it does is then out of the picture.
        self.cut_to_size = [_png((9, 9, 30))]
        for sees, looks, through in ((["yes"], 1, True), (["nothing", "yes"], 2, False)):
            self.glitter_requests.clear()
            self.looks = [*sees, "yes"]
            self.assertTrue(await learn("play-guitar", "Strum a guitar."))
            self.assertEqual(steps(), ["read", "paint", *["look"] * looks, "film", "shown", "look", "save"])
            self.assertTrue(self.glitter_requests[1][1]["same_size"])
            self.assertEqual(self.filmed_through == self.cut_to_size[0], through)
            await asyncio.to_thread(manager.remove_clip, "nova", "play-guitar")
        self.cut_to_size = []

        # What never comes out right is seen, and forgotten: asked for again, it is filmed again.
        self.glitter_requests.clear()
        self.looks = ["nothing"] * 6
        self.assertFalse(await learn("peace", "Two fingers up."))
        self.assertEqual(steps()[-6:], ["film", "shown", *["look"] * 4])
        self.assertEqual(bank(), ["salute", "bow", "curtsy", "shimmy"])
        self.forged_clips["peace"] = {"id": "peace", "entity": "nova"}
        self.glitter_requests.clear()
        self.assertTrue(await learn("peace", "Two fingers up."))
        self.assertEqual(steps(), ["read", "paint", "look", "film", "shown", "look", "save"])

        # A film can break off with its beginning on screen, and an engine from before shows only whole ones.
        self.glitter_requests.clear()
        self.film_fails = True
        with self.assertRaisesRegex(RuntimeError, "the scene changed"):
            await learn("tip-a-hat", "Tip a hat.")
        self.assertEqual(steps()[-2:], ["film", "shown"])
        self.streams = self.film_fails = False
        self.assertTrue(await learn("tip-a-hat", "Tip a hat."))
        self.assertEqual(steps()[-4:], ["film", "shown", "look", "save"])
        self.streams = True
        await asyncio.to_thread(manager.remove_clip, "nova", "tip-a-hat")

        # In a dream it is painted and filmed from the dreamt picture, and it stays there: the bank is her own look.
        self.glitter_requests.clear()
        dreamt = lambda: asyncio.to_thread(manager.learn, "nova", "salute", "Hand to brow.", lambda cid: self.glitter_requests.append(
            ("shown", {"id": cid})), "dream-1a2b")
        self.assertTrue(await dreamt())
        self.assertEqual(steps(), ["read", "paint", "look", "film", "shown", "look"])
        paint, film, shown = (self.glitter_requests[i][1] for i in (1, 3, 4))
        self.assertTrue(paint["on_stage"])
        self.assertFalse({"image_path"} & {*paint, *film})
        self.assertEqual((film["id"], shown["id"]), ("dream-1a2b-salute",) * 2)
        self.assertEqual(bank(), ["salute", "bow", "curtsy", "shimmy", "peace"])
        self.forged_clips["dream-1a2b-salute"] = {"id": "dream-1a2b-salute", "entity": "nova"}
        self.glitter_requests.clear()
        self.assertTrue(await dreamt())
        self.assertEqual(steps(), ["shown"])  # the engine still has it
        self.looks = ["nothing"] * 6
        wave = lambda: asyncio.to_thread(manager.learn, "nova", "wave", "Wave.", lambda *_: None, "dream-1a2b")
        self.assertFalse(await wave())
        self.forged_clips["dream-1a2b-wave"] = {"id": "dream-1a2b-wave", "entity": "nova"}
        self.glitter_requests.clear()
        self.assertTrue(await wave())
        self.assertIn("film", steps())  # what it has there was not the gesture

        # An engine that paints no pictures films from the words too.
        self.glitter_requests.clear()
        self.paints = False
        self.assertTrue(await learn("nod-off", "Doze."))
        self.assertEqual(steps(), ["read", "paint", "film", "shown", "look", "save"])
        self.assertNotIn("pose_path", next(b for _, b in self.glitter_requests if b.get("live_take")))

    async def test_a_registered_avatar_learns_gestures_and_keeps_what_was_approved(self):
        from bridge.call_contract import Registry
        from gateway.pack_sync import compute_pack_digest
        from studio.api import MOTION_MANAGER_KEY
        from studio.motions import FACES, find_standard_motion

        _, manifest = await self._build_nova_bank()
        await self._film("nod")
        pack = self.packs_dir / "nova-avatar"
        with tempfile.TemporaryDirectory() as state:
            registry = Registry(state)
            registry.enroll("nova", "lite", "session-nova", ["node"], digest=compute_pack_digest(pack)[0])
            manager = self.app[MOTION_MANAGER_KEY]
            manager.registry = registry
            try:
                shown = []
                learn = lambda: asyncio.to_thread(manager.learn, "nova", "bow", "Bow politely.", lambda cid: shown.append(cid))
                self.assertTrue(await learn())
                # It can be given faces for its moods, and somewhere to rest that none of its own clips use.
                self.paintings, self.looks = [_png((30, 9, 9))] * len(FACES), list(FACES)
                self.assertTrue((await asyncio.to_thread(
                    manager.forge_single_motion_sync, "nova", dict(find_standard_motion("idle-soft"))))["compiled"])
                with self.assertRaises(ValueError):
                    await asyncio.to_thread(manager.forge_single_motion_sync, "nova", {"id": "nod", "prompt": "Nod."})
                self.assertEqual(manager.remove_clip("nova", "nod")["status"], 409)
                self.assertEqual((await asyncio.to_thread(manager.remove_clip, "nova", "bow"))["status"], 200)
                # Nothing but the gesture is approved with it: not another voice, nor what no bank can hold.
                voice = self.banks_dir / "nova_voice_ref.json"
                approved = voice.read_bytes() if voice.is_file() else b"{}"
                (pack / "bank").mkdir(exist_ok=True)
                (pack / "bank" / voice.name).write_bytes(approved)
                registry._repin("nova", pack)
                voice.write_text('{"voice": "someone else"}')
                with self.assertRaisesRegex(ValueError, "not the approved one"):
                    await learn()
                voice.write_bytes(approved)
                self.engine_compiles = False
                with self.assertRaisesRegex(RuntimeError, "no clip encoder"):
                    await learn()
                self.assertEqual(shown, ["bow"] * 3)  # the caller saw it each time, whatever became of the film
                self.assertFalse((pack / "clips" / "bow.mp4").exists())
            finally:
                manager.registry = None
            self.assertEqual(Registry(state).bound["nova"].digest, compute_pack_digest(pack)[0])
        self.assertEqual([c["id"] for c in json.loads(manifest.read_text())["clips"]], ["nod", "idle-soft"])

    async def test_an_engine_that_cannot_compile_keeps_the_clip_as_filmed(self):
        bank, manifest = await self._build_nova_bank()
        before = bank.read_bytes()
        self.engine_compiles = False
        await self._film("idle-warm")
        self.assertEqual(bank.read_bytes(), before)
        self.assertEqual(json.loads(manifest.read_text())["clips"], [])
        self.assertIn("idle-warm", self.forged_clips)

    async def _film_idle_with_takes(self, verdicts, expect_ok=True, clip="idle-warm"):
        from unittest import mock

        import studio.motions as motions

        verdicts = iter(verdicts)
        judge = lambda _path: {
            **GOOD_TAKE,
            **dict(zip(("residual", "motion", "reach", "zoom"), next(verdicts))),
        }
        with mock.patch.object(motions, "clip_quality", judge):
            async with self.client.post(
                "/v1/studio/motions/ensure", json={"entity": "nova", "clips": [clip], "background": False}
            ) as r:
                self.filming = await r.json()
                self.assertEqual(self.filming["ok"], expect_ok)
        return [b["seed"] for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"]

    async def test_a_bank_goes_without_an_idle_that_never_comes_home(self):
        bank, manifest = await self._build_nova_bank()
        seeds = await self._film_idle_with_takes(
            [(0.45, 0.015), (0.40, 0.015), (0.30, 0.015)], expect_ok=False, clip="idle-breath"
        )
        self.assertEqual(len(seeds), 3)  # no fourth filming: there is nothing to keep
        self.assertEqual([e["id"] for e in self.filming["errors"]], ["idle-breath"])
        # the studio says why, with the closest take's distance from the portrait
        self.assertIn("came back to the portrait", self.filming["errors"][0]["error"])
        self.assertIn("0.30", self.filming["errors"][0]["error"])
        self.assertEqual(json.loads(manifest.read_text())["clips"], [])
        self.assertNotIn("idle-breath", self.forged_clips)
        async with self.client.get("/v1/studio/clip/nova/idle-breath.mp4") as r:
            self.assertEqual(r.status, 404)

    async def test_an_idle_that_does_not_come_home_is_filmed_again(self):
        seeds = await self._film_idle_with_takes([(0.45, 0.015), (0.10, 0.015)])
        self.assertEqual(len(seeds), 2)
        self.assertNotEqual(seeds[0], seeds[1])

    async def test_a_rest_clip_that_makes_a_move_of_its_own_is_filmed_again(self):
        # it comes home and it moves, but it goes far from the portrait on the way: a viewer would know it again
        seeds = await self._film_idle_with_takes([(0.10, 0.015, 0.40), (0.10, 0.015, 0.20)])
        self.assertEqual(len(seeds), 2)

    async def test_an_accent_may_make_its_move(self):
        # a lean towards the camera reads as a little zoom (0.03): fine in an accent
        seeds = await self._film_idle_with_takes([(0.10, 0.015, 0.40, 0.03)], clip="idle-breath")
        self.assertEqual(len(seeds), 1)

    async def test_a_take_whose_camera_pushes_in_is_filmed_again(self):
        # the video model sometimes pushes its camera in, 6-7%, and pulls back as the clip comes
        # home. The clips of hand-made packs stay under 3%, and so does a clip to rest on.
        seeds = await self._film_idle_with_takes([(0.10, 0.015, 0.20, 0.036), (0.10, 0.015, 0.20, 0.012)])
        self.assertEqual(len(seeds), 2)
        self.glitter_requests.clear()
        seeds = await self._film_idle_with_takes(
            [(0.10, 0.015, 0.40, 0.065), (0.10, 0.015, 0.40, 0.03)], clip="idle-breath"
        )
        self.assertEqual(len(seeds), 2)

    async def test_even_the_last_retry_has_a_free_performance_and_its_own_return(self):
        await self._build_nova_bank()
        await self._film_idle_with_takes([(0.30, 0.015)] * (REST_TAKES - 2) + [(0.08, 0.003), (0.08, 0.012)])
        takes = [b for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"]
        self.assertEqual([b["frames"] for b in takes], [120, 144, 120, 144])
        self.assertTrue(all(s["decoupled"] for s in STANDARD_MOTION_CATALOG))
        for take in takes:
            self.assertTrue(take["decoupled_return"] and take["bookend_home"])
            self.assertEqual((take["frames"] - take["gesture_frames"], take["bookend_frame"]), (87, 84))
            self.assertEqual(take["pass_latents"], 14)
            self.assertTrue(take["return_prompt"])
            self.assertLess(take["gesture_frames"], take["frames"])

    async def test_repeated_camera_push_keeps_listening_with_fresh_seeds(self):
        await self._build_nova_bank()
        camera = {**GOOD_TAKE, "zoom": 0.06}
        with unittest.mock.patch("studio.motions.clip_quality", side_effect=[camera, camera, GOOD_TAKE]):
            await self._stream(clips=["idle-warm"], force=True, seed=12345)
        takes = [b for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"]
        self.assertEqual([b["seed"] for b in takes], [12345, 12346, 12347])
        for take in takes:
            self.assertEqual(take["prompt"], takes[0]["prompt"])
            self.assertEqual(take["return_prompt"], take["prompt"])
            self.assertFalse(take["one_shot"])
            self.assertTrue(take["decoupled_return"])

    async def test_a_film_to_idle_on_is_seen_to_idle(self):
        # The numbers of a take are fine with a cartoon that scratches its ear, or a stranger's hand at the edge.
        await self._build_nova_bank()
        # Nobody turns their back on a caller. A gesture has to be the one it is named for, but a nod is too small to
        # tell from stills, and measured instead.
        for clip, looks, taken in (("idle-warm", ["hands", "other", "yes", "away", "yes", "yes"], 4), ("nod", ["other", "hands", "yes"], 2),
                                   ("laugh", ["hands", "yes", "nothing", "other", "hands", "yes", "yes"], 3)):
            self.glitter_requests.clear()
            self.looks, self.sure = looks, 0.5
            with unittest.mock.patch("studio.motions._moments", return_value=b"png"):
                await self._stream(clips=[clip], force=True)
            self.assertEqual(self.looks, [])
            self.assertEqual(len([1 for path, _ in self.glitter_requests if path == "/v1/live/forge_gesture"]), taken)

    async def test_a_new_avatar_gets_its_hand_gestures_filmed_as_on_a_call(self):
        from studio.motions import CALL_FILM

        _, manifest = await self._build_nova_bank()
        self.looks = ["nothing", "nothing"] + ["nothing"] * 6  # no painting and no moment of the first film show it
        events = await self._stream(clips=["wave", "lookup-phone", "nod"], force=True, directions={"wave": "Wave with both hands."})
        self.assertTrue(events[-1]["ok"], events)
        asked = [b for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"]
        films = [b for b in asked if b.get("live_take")]
        self.assertEqual(len(films), 3)  # two of the wave, one with the phone
        for film in films:
            self.assertEqual({k: film[k] for k in CALL_FILM}, CALL_FILM)
            self.assertTrue(film["pose_path"] and film["image_path"].endswith("nova-avatar/identity/home.png"))
            self.assertFalse(film["now"] or film["stream"])  # nobody waits for it
            # Whoever is on the stage meanwhile must not take it for a gesture of theirs.
            self.assertNotIn(film["id"], ("wave", "lookup-phone"))
        self.assertIn("both hands", next(b["prompt"] for p, b in self.glitter_requests if p == "/v1/images/edits"))
        # What only moves the head or the face is no picture to paint.
        self.assertEqual([b["id"] for b in asked if not b.get("live_take") and not b.get("keep_take")], ["nod"])
        self.assertEqual([(e["id"], e["take"], e["missed"]) for e in events if e["type"] == "clip_take"],
                         [("wave", 1, ""), ("wave", 2, "showed the gesture"), ("lookup-phone", 1, ""), ("nod", 1, "")])
        done = {e["id"]: e for e in events if e["type"] == "clip_done"}
        self.assertTrue(done["wave"]["url"] and done["wave"]["bytes"] and done["wave"]["duration_s"])
        clips = {c["id"]: c for c in json.loads(manifest.read_text())["clips"]}
        self.assertEqual(set(clips), {"wave", "lookup-phone", "nod"})
        self.assertFalse(any(c.get("added") for c in clips.values()))  # they are the avatar's for good
        written = {c["id"]: c for c in json.loads((self.packs_dir / "nova-avatar/manifest.json").read_text())["clips"]}
        self.assertEqual(written["wave"]["direction"], "Wave with both hands.")
        self.assertEqual(written["lookup-phone"]["work"], "looks something up on a phone")

    async def test_a_hand_gesture_no_film_shows_leaves_the_one_before(self):
        bank, manifest = await self._build_nova_bank()
        await self._film("wave")
        files = [bank, manifest, self.packs_dir / "nova-avatar/clips/wave.mp4", self.packs_dir / "nova-avatar/manifest.json"]
        before = [p.read_bytes() for p in files]
        self.looks = ["nothing"] * 100
        events = await self._stream(clips=["wave"], force=True)
        self.assertIn("showed the gesture", events[-1]["errors"][0]["error"])
        self.assertEqual([p.read_bytes() for p in files], before)
        self.looks = []
        async with self.client.get("/v1/studio/motions/nova") as r:
            self.assertEqual(next(c["status"] for c in (await r.json())["standard"] if c["id"] == "wave"), "ready")

    async def test_the_words_that_kept_a_portrait_still_are_used_for_its_next_clip(self):
        from studio.api import MOTION_MANAGER_KEY

        await self._build_nova_bank()
        manager = self.app[MOTION_MANAGER_KEY]
        moved, still = {**GOOD_TAKE, "zoom": 0.06}, GOOD_TAKE
        with unittest.mock.patch("studio.motions.clip_quality", side_effect=[moved, still, still]):
            await self._stream(clips=["idle-warm", "idle-warm-b"], force=True)
        self.assertEqual([t["missed"] for t in manager._rests["nova"]], ["held its framing", "", ""])
        self.assertTrue(manager.remove_avatar("nova"))
        self.assertEqual(manager._rests, {})

    async def test_the_studio_says_when_no_take_held_its_framing(self):
        _, manifest = await self._build_nova_bank()
        await self._film_idle_with_takes([(0.10, 0.015, 0.20, 0.06)] * REST_TAKES, expect_ok=False, clip="idle-warm-c")
        self.assertIn("held its framing", self.filming["errors"][0]["error"])

    def test_clip_quality_measures_a_zoom_apart_from_a_move(self):
        import av
        import numpy as np

        from studio.motions import clip_quality

        yy, xx = np.mgrid[0:160, 0:160].astype(np.float32) - 79.5

        def film(name, poses, still_below=160):  # each pose: (scale, shift in pixels)
            path = Path(self.packs_dir) / name
            with av.open(str(path), "w") as out:
                stream = out.add_stream("mpeg4", rate=25)
                stream.width = stream.height = 160
                stream.pix_fmt = "yuv420p"
                stream.bit_rate = 4_000_000
                for scale, dx in poses:
                    x, y = (np.where(yy + 79.5 < still_below, moved, held) for moved, held in (((xx - dx) / scale, xx), (yy / scale, yy)))
                    face = 110 * np.exp(-(x**2 + (y + 10) ** 2) / 900) + 60 * np.exp(-((x - 30) ** 2 + (y - 45) ** 2) / 500)
                    img = np.clip(40 + face + 25 * np.sin(x / 9) * np.sin(y / 7), 0, 255).astype(np.uint8)
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(np.repeat(img[:, :, None], 3, axis=2), format="rgb24")))
                out.mux(stream.encode())
            return clip_quality(path)

        ramp = [min(i, 59 - i) / 30 for i in range(60)]  # out and back
        pushed = film("pushed.mp4", [(1 + 0.06 * r, 0.0) for r in ramp])
        swayed = film("swayed.mp4", [(1.0, 4.0 * r) for r in ramp])
        self.assertAlmostEqual(pushed["zoom"], 0.06, delta=0.012)
        self.assertLess(swayed["zoom"], 0.008)
        # a nod: the head grows, and the shoulders stay
        self.assertLess(film("nodded.mp4", [(1 + 0.06 * r, 0.0) for r in ramp], still_below=96)["zoom"], 0.015)

    async def test_a_bank_goes_without_a_rest_clip_that_never_stays_quiet(self):
        _, manifest = await self._build_nova_bank()
        # Even after exhausting the rest budget, keep the bank unchanged.
        seeds = await self._film_idle_with_takes([(0.10, 0.015, 0.40)] * REST_TAKES, expect_ok=False, clip="idle-warm-c")
        self.assertEqual(len(seeds), REST_TAKES)
        self.assertIn("stayed quiet", self.filming["errors"][0]["error"])
        self.assertEqual(json.loads(manifest.read_text())["clips"], [])

    def test_an_avatar_rests_on_several_quiet_clips_filmed_from_one_direction(self):
        from studio.motions import STANDARD_MOTION_CATALOG

        idles = [c for c in STANDARD_MOTION_CATALOG if c["category"] == "idle"]
        rest = [c for c in idles if c["is_base_idle"]]
        self.assertGreaterEqual(len(rest), 4)
        self.assertEqual({c["mood"] for c in rest}, {"warm", "soft", "angry", "upset"})
        self.assertEqual(len({c["prompt"] for c in rest if c["mood"] == "warm"}), 1)
        # the moves a viewer would know again are accents: three warm ones, and each mood's own
        accents = {c["id"]: c["mood"] for c in idles if not c["is_base_idle"]}
        self.assertEqual({cid for cid, mood in accents.items() if mood == "warm"}, {"idle-breath", "idle-shrug", "idle-fidget"})
        self.assertEqual({mood for mood in accents.values()} - {"warm"}, {"curious", "think", "smug", "smile", "amped"})

    async def test_a_gesture_that_ends_with_its_hands_up_is_filmed_again(self):
        # a gesture is still settling when its landing starts (0.3 is fine), and need not move much;
        # one that is nowhere near the portrait would land as a dissolve
        _, manifest = await self._build_nova_bank()
        seeds = await self._film_idle_with_takes([(0.70, 0.05), (0.30, 0.004)], clip="nod")
        self.assertEqual(len(seeds), 2)
        self.assertEqual([c["id"] for c in json.loads(manifest.read_text())["clips"]], ["nod"])

    async def test_a_bank_goes_without_a_gesture_that_never_comes_home(self):
        _, manifest = await self._build_nova_bank()
        await self._film_idle_with_takes([(0.70, 0.05), (0.75, 0.05), (0.60, 0.05)], expect_ok=False, clip="head-shake")
        self.assertEqual(json.loads(manifest.read_text())["clips"], [])

    async def test_even_an_uncompiled_take_that_failed_review_is_not_published(self):
        seeds = await self._film_idle_with_takes(
            [(0.45, 0.015), (0.05, 0.001), (0.30, 0.015)], expect_ok=False, clip="idle-breath"
        )
        self.assertEqual(len(seeds), 3)
        self.assertFalse((self.packs_dir / "nova-avatar/clips/idle-breath.mp4").exists())

    async def test_wrong_gesture_retries_and_explains_the_accepted_take(self):
        await self._build_nova_bank()
        sideways = {**GOOD_TAKE, "sway": 0.062, "dip": 0.012}
        with unittest.mock.patch("studio.motions.clip_quality", side_effect=[sideways, GOOD_TAKE]):
            events = await self._stream(clips=["nod"], force=True, seed=844)
        event = next(e for e in events if e["type"] == "clip_done")
        self.assertTrue(event["ok"])
        first, second = event["review"]["takes"]
        self.assertIn("chin", first["missed"])
        self.assertEqual(second["missed"], "")
        self.assertEqual(first["prompt"], second["prompt"])
        self.assertEqual(first["direction"], second["direction"])
        self.assertIn("nods yes once", first["direction"])
        encoded = [b["prompt"] for path, b in self.glitter_requests if path == "/v1/live/encode_prompt"]
        self.assertEqual(encoded, [first["direction"]])
        self.assertEqual(second["seed"], first["seed"] + 1)
        for take in (first, second):
            self.assertEqual((take["free_frames"], take["bookend_frame"]), (17, 31))
        manifest = json.loads((self.packs_dir / "nova-avatar/manifest.json").read_text())
        stored = next(c for c in manifest["clips"] if c["id"] == "nod")
        self.assertEqual(stored["review"], event["review"])

    async def test_failed_review_preserves_the_video_and_bank(self):
        bank, manifest = await self._build_nova_bank()
        await self._film("nod")
        video = self.packs_dir / "nova-avatar/clips/nod.mp4"
        files = [video, bank, manifest, self.packs_dir / "nova-avatar/manifest.json"]
        original = [p.read_bytes() for p in files]
        for result in (None, {**GOOD_TAKE, "dip": 0}, {**GOOD_TAKE, "seam_db": 22}):
            with unittest.mock.patch("studio.motions.clip_quality", return_value=result):
                events = await self._stream(clips=["nod"], force=True)
            self.assertFalse(next(e for e in events if e["type"] == "clip_done")["ok"])
            self.assertFalse(events[-1]["ok"])
            self.assertEqual(events[-1]["errors"][0]["id"], "nod")
            self.assertEqual([p.read_bytes() for p in files], original)

    async def test_retries_honor_author_direction_and_engine_must_honor_the_request(self):
        await self._build_nova_bank()
        side = {**GOOD_TAKE, "dip": 0}
        with unittest.mock.patch("studio.motions.clip_quality", side_effect=[side, side, GOOD_TAKE]):
            events = await self._stream(clips=["nod"], force=True, directions={"nod": "Nod softly twice."})
        takes = next(e for e in events if e["type"] == "clip_done")["review"]["takes"]
        self.assertEqual(len(takes), 3)
        self.assertEqual(len({t["prompt"] for t in takes}), 1)
        self.assertEqual({t["direction"] for t in takes}, {"Nod softly twice."})
        for path, body in self.glitter_requests:
            if path == "/v1/live/forge_gesture":
                self.assertNotIn("gesture_frames", body)

        import studio.motions as motions
        original = motions._http_json
        for substitution in (
            {"decoupled_return": False}, {"prompt": "wrong"}, {"return_frames": 0},
            {"total_frames": 96}, {"gesture_frames": 57}, {"return_frames": 39}, {"bookend_frame": 39},
        ):
            def substitute(url, *args, **kwargs):
                result = original(url, *args, **kwargs)
                if url.endswith("/forge_gesture"):
                    result.update(substitution)
                return result

            with unittest.mock.patch.object(motions, "_http_json", substitute):
                events = await self._stream(clips=["nod"], force=True)
            self.assertFalse(events[-1]["ok"])
            self.assertIn("engine", events[-1]["errors"][0]["error"])

    def test_clip_quality_tells_a_clip_that_comes_home_from_one_that_does_not(self):
        import av
        import numpy as np

        from studio.motions import clip_is_natural, clip_quality

        def film(path, offsets, dark=1, drift=0):
            with av.open(str(path), "w") as out:
                stream = out.add_stream("mpeg4", rate=25)
                stream.width = stream.height = 160
                stream.pix_fmt = "yuv420p"
                for dx in offsets:
                    img = np.full((160, 160, 3), 40, np.uint8)
                    img[50:110, 50 + dx : 110 + dx] = 220
                    img = img // dark + (drift if dx else 0)
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(img.astype(np.uint8), format="rgb24")))
                out.mux(stream.encode())
            return clip_quality(path)

        out_and_back = film(self.packs_dir / "home.mp4", [round(20 * np.sin(np.pi * min(i, 30) / 30)) for i in range(40)])
        never_back = film(self.packs_dir / "away.mp4", [i for i in range(40)])
        held = film(self.packs_dir / "held.mp4", [0] * 40)
        self.assertEqual(out_and_back["frames"], 40)
        self.assertTrue(clip_is_natural(out_and_back))
        self.assertFalse(clip_is_natural(never_back))
        self.assertFalse(clip_is_natural(held))
        # A black figure on a black wall: two levels brighter is home, and a move is still a move.
        dark = film(self.packs_dir / "dark.mp4", [0] + [1] * 39, dark=8, drift=2)
        self.assertLess(dark["residual"], 0.15)
        self.assertGreater(film(self.packs_dir / "dark-away.mp4", [i for i in range(40)], dark=5)["residual"], 0.15)
        self.assertIsNone(clip_quality(self.packs_dir / "missing.mp4"))

    async def _clip_rows(self):
        inv = await (await self.client.get("/v1/studio/motions/nova")).json()
        return {c["id"]: c for c in inv["standard"] + inv["custom"]}

    async def test_a_deleted_gesture_leaves_the_bank_and_the_folder_and_can_be_made_again(self):
        from studio.builder import _read_safetensors

        bank, manifest = await self._build_nova_bank()
        await self._film("idle-warm", "nod", "wave")
        pack = self.packs_dir / "nova-avatar"
        meta = json.loads((pack / "manifest.json").read_text())
        (pack / "manifest.json").write_text(json.dumps({**meta, "clips": [{"id": "nod"}, {"id": "wave"}]}))
        rows = await self._clip_rows()
        # a gesture can go; a clip the avatar rests on stays, and so does one that was never made
        self.assertEqual([rows[c]["removable"] for c in ("nod", "wave", "idle-warm", "laugh")], [True, True, False, False])

        r = await self.client.delete("/v1/studio/motions/nova/nod")
        self.assertEqual((r.status, (await r.json())["ok"]), (200, True))
        self.assertNotIn("clip.nod", _read_safetensors(bank))
        self.assertIn("clip.wave", _read_safetensors(bank))
        self.assertEqual(sorted(c["id"] for c in json.loads(manifest.read_text())["clips"]), ["idle-warm", "wave"])
        self.assertFalse((pack / "clips" / "nod.mp4").exists())
        self.assertEqual([c["id"] for c in json.loads((pack / "manifest.json").read_text())["clips"]], ["wave"])
        # the engine is given the bank without it, and nobody is moved off stage
        self.assertEqual([(g["entity"], g["switch_to"]) for g in self.registered], [("nova", False)] * 2)
        rows = await self._clip_rows()
        self.assertEqual((rows["nod"]["status"], rows["nod"]["removable"]), ("missing", False))

        again = await self.client.delete("/v1/studio/motions/nova/nod")
        self.assertEqual(again.status, 404)
        rest = await self.client.delete("/v1/studio/motions/nova/idle-warm")
        self.assertEqual(rest.status, 409)
        self.assertIn("rests on", (await rest.json())["error"])
        self.assertIn("clip.idle-warm", _read_safetensors(bank))

        await self._film("nod")
        self.assertEqual((await self._clip_rows())["nod"]["status"], "ready")
        self.assertIn("clip.nod", _read_safetensors(bank))

    async def test_a_clip_the_engine_kept_as_filmed_goes_with_its_files(self):
        """The engine holds such a clip in memory until the avatar next comes on stage: the studio
        stops listing it at once, and a starter avatar's own copy does not bring it back."""
        from studio.builder import adopt_shipped_avatars

        assets = self.tmp_root / "assets"
        pack = self.packs_dir / "nova-avatar"
        shipped = pack / "dynamic_pack" / "gestures" / "salute.glitclip"
        shipped.parent.mkdir(parents=True)
        shipped.write_bytes(b"GCLP")
        (pack / "bank").mkdir()  # an avatar that arrived whole, as the starter does
        (pack / "clips").mkdir()
        (pack / "clips" / "salute.mp4").write_bytes(TINY_MP4)
        with unittest.mock.patch.dict(os.environ, {"SPARKLIVE_ASSETS_DIR": str(assets)}):
            adopt_shipped_avatars(self.packs_dir, self.banks_dir)
            kept = assets / "scene_cache" / "dynamic_pack" / "nova" / "gestures" / "salute.glitclip"
            self.assertTrue(kept.is_file())
            self.forged_clips["salute"] = {"id": "salute", "entity": "nova", "category": "gesture", "one_shot": True}
            self.assertTrue((await self._clip_rows())["salute"]["removable"])

            r = await self.client.delete("/v1/studio/motions/nova/salute")
            self.assertEqual(r.status, 200)
            self.assertFalse(kept.exists() or shipped.exists() or (pack / "clips" / "salute.mp4").exists())
            adopt_shipped_avatars(self.packs_dir, self.banks_dir)
            self.assertFalse(kept.exists())
            self.assertIn("salute", self.forged_clips)  # the engine has no way to forget it
            self.assertNotIn("salute", await self._clip_rows())
            self.assertEqual(self.registered, [])  # no bank changed: nothing to give the engine

            # made again, it is listed again
            async with self.client.post(
                "/v1/studio/motions/ensure", json={"entity": "nova", "clips": ["salute"], "background": False}
            ) as made:
                self.assertTrue((await made.json())["ok"])
            self.assertEqual((await self._clip_rows())["salute"]["status"], "ready")

    async def test_a_clip_of_a_hand_made_pack_is_not_the_studios_to_delete(self):
        bank, manifest = await self._build_nova_bank()
        await self._film("nod")
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "pack_tier": "full"}))
        film = self.packs_dir / "nova-avatar" / "clips" / "nod.mp4"
        self.forged_clips["nod"] = {"id": "nod", "entity": "nova"}  # the engine plays it from the pack
        before = bank.read_bytes(), manifest.read_bytes()
        self.assertFalse((await self._clip_rows())["nod"]["removable"])
        r = await self.client.delete("/v1/studio/motions/nova/nod")
        self.assertEqual(r.status, 404)
        self.assertEqual((bank.read_bytes(), manifest.read_bytes()), before)
        self.assertTrue(film.is_file(), "the pack's own film of the clip stays too")
        self.assertFalse((await self._avatars())["nova"]["removable"])

    async def test_a_clip_filmed_by_the_fallback_video_model_is_recorded(self):
        from studio.api import MOTION_MANAGER_KEY

        home = self.packs_dir / "nova-avatar" / "identity" / "home.png"
        home.write_bytes(PORTRAIT_PNG)

        def engine(url, body=None, timeout=0.0):
            if url.endswith("/health"):
                return {"capabilities": {"video_gen": True}}
            Path(body["output_path"]).write_bytes(b"film")
            return {"ok": True}

        with unittest.mock.patch("studio.motions._http_json", engine):
            meta = self.app[MOTION_MANAGER_KEY]._film("nova", {"id": "nod", "title": "Nod", "category": "gesture"}, engine="wan")
        self.assertTrue(meta["ok"])
        pack = json.loads((self.packs_dir / "nova-avatar" / "manifest.json").read_text())
        self.assertEqual([c["id"] for c in pack["clips"]], ["nod"])

    async def test_a_clip_is_not_deleted_while_one_is_being_made(self):
        bank, _ = await self._build_nova_bank()
        await self._film("nod")
        answers = []

        async def meanwhile():
            answers.append(await self.client.delete("/v1/studio/motions/nova/nod"))
            answers.append(await self.client.delete("/v1/studio/avatars/nova"))

        self.during_forge = meanwhile
        await self._film("head-shake")
        self.assertEqual([a.status for a in answers], [409, 409])
        self.assertIn("being made", (await answers[0].json())["error"])
        self.assertTrue(bank.is_file())

    async def _two_avatars(self):
        """Nova, built here with a clip of each kind, and Nova_two, whose name begins with hers."""
        bank, manifest = await self._build_nova_bank()
        await self._film("nod")
        (self.banks_dir / "nova_voice_ref.json").write_text("{}")
        other = self.packs_dir / "nova_two-avatar"
        other.mkdir()
        (other / "manifest.json").write_text(json.dumps({"slug": "nova_two", "name": "Nova Two", "pack_tier": "core"}))
        for name in ("nova_two_wander_bank.safetensors", "nova_two_wander_manifest.json", "nova_two_voice_ref.json"):
            (self.banks_dir / name).write_text(json.dumps({"pack_tier": "core"}))
        self.stage["available_entities"] = ["nova", "nova_two"]
        return bank, manifest

    async def _avatars(self):
        return {a["slug"]: a for a in (await (await self.client.get("/v1/studio/avatars")).json())["avatars"]}

    async def test_a_deleted_avatar_leaves_nothing_behind(self):
        from studio.api import AVATARS_GONE_KEY

        assets = self.tmp_root / "assets"
        raw = assets / "scene_cache" / "dynamic_pack" / "nova" / "gestures" / "smile.glitclip"
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b"GCLP")
        bank, manifest = await self._two_avatars()
        self.assertEqual({s: a["removable"] for s, a in (await self._avatars()).items()}, {"nova": True, "nova_two": True})
        with unittest.mock.patch.dict(os.environ, {"SPARKLIVE_ASSETS_DIR": str(assets)}):
            r = await self.client.delete("/v1/studio/avatars/nova")
        self.assertEqual((r.status, await r.json()), (200, {"ok": True, "deleted": "nova", "on_stage": "nova_two"}))
        self.assertFalse((self.packs_dir / "nova-avatar").exists() or raw.parent.parent.exists())
        # every file of hers is gone, and none of the avatar whose name begins with hers
        self.assertEqual(
            sorted(p.name for p in self.banks_dir.iterdir()),
            ["nova_two_voice_ref.json", "nova_two_wander_bank.safetensors", "nova_two_wander_manifest.json"],
        )
        self.assertTrue((self.packs_dir / "nova_two-avatar" / "manifest.json").is_file())
        # she was on stage with nobody watching: the stage goes to an avatar who is still here
        self.assertEqual([b for path, b in self.glitter_requests if path == "/v1/live/switch"], [{"entity": "nova_two"}])
        self.assertEqual(sorted(await self._avatars()), ["nova_two"])
        # the engine cannot forget an avatar, so this box stops offering her until it restarts
        self.assertEqual(self.app[AVATARS_GONE_KEY](), {"nova"})
        self.assertEqual((await self.client.delete("/v1/studio/avatars/nova")).status, 404)

        # an avatar built again under the name is offered again
        pack = self.packs_dir / "nova-avatar"
        (pack / "identity").mkdir(parents=True)
        (pack / "manifest.json").write_text(json.dumps({"slug": "nova", "name": "Nova", "pack_tier": "minimal"}))
        await self._build_nova_bank()
        self.assertEqual(self.app[AVATARS_GONE_KEY](), set())
        self.assertEqual((await self._clip_rows())["nod"]["status"], "missing")  # and starts with no clips of the old one

    async def test_an_avatar_in_a_call_is_not_deleted(self):
        bank, _ = await self._two_avatars()
        self.live_viewers_active = True
        r = await self.client.delete("/v1/studio/avatars/nova")
        self.assertEqual(r.status, 409)
        self.assertIn("in a call", (await r.json())["error"])
        self.assertTrue(bank.is_file() and (self.packs_dir / "nova-avatar").is_dir())
        # the call is with her; another avatar may go
        self.assertEqual((await self.client.delete("/v1/studio/avatars/nova_two")).status, 200)
        self.assertEqual([path for path, _ in self.glitter_requests if path == "/v1/live/switch"], [])

    async def test_an_avatar_is_not_deleted_while_it_is_built_or_the_engine_is_silent(self):
        import threading
        import types

        bank, _ = await self._two_avatars()
        entered, finish = threading.Event(), threading.Event()

        def slow_build(**_):
            entered.set()
            finish.wait(10)
            return types.SimpleNamespace(slug="nova")

        with unittest.mock.patch("studio.api.build_avatar_pack", slow_build):
            build = asyncio.ensure_future(
                self.client.post("/v1/studio/build", json={"name": "Nova", "auto_forge_motions": False})
            )
            await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
            r = await self.client.delete("/v1/studio/avatars/nova")
            self.assertEqual(r.status, 409)
            self.assertIn("still being built", (await r.json())["error"])
            finish.set()
            self.assertEqual((await build).status, 200)

        with unittest.mock.patch("studio.api._http_json", side_effect=OSError("timed out")):
            r = await self.client.delete("/v1/studio/avatars/nova")
        self.assertEqual(r.status, 503)  # it may be busy with her in a call
        self.assertTrue(bank.is_file() and (self.packs_dir / "nova-avatar").is_dir())
        self.assertEqual((await self.client.delete("/v1/studio/avatars/nova")).status, 200)

    def test_only_a_folder_under_the_avatars_own_name_is_the_studios(self):
        from studio.builder import removed_avatars, studio_made

        made = self.packs_dir / "ada-avatar"
        other = self.packs_dir / "ada-by-hand"
        for folder, tier in ((made, {"pack_tier": "minimal"}), (other, {"pack_tier": "core"})):
            folder.mkdir()
            (folder / "manifest.json").write_text(json.dumps({"slug": "ada", **tier}))
        self.assertTrue(studio_made(made, self.banks_dir, "ada"))
        self.assertFalse(studio_made(other, self.banks_dir, "ada"))  # delete would not find this folder
        (made / "manifest.json").write_text(json.dumps({"slug": "ada"}))  # compiled by hand: no tier
        self.assertFalse(studio_made(made, self.banks_dir, "ada"))
        (made / "manifest.json").write_text(json.dumps({"slug": "ada", "pack_tier": "core"}))
        (self.banks_dir / "ada_wander_bank.safetensors").write_bytes(b"x")
        (self.banks_dir / "ada_wander_manifest.json").write_text(json.dumps({"pack_tier": "full"}))
        self.assertFalse(studio_made(made, self.banks_dir, "ada"))  # a bank compiled by hand under her folder
        for damaged in ("null", "{}", "[1, null]", "not json"):
            (self.packs_dir / ".removed.json").write_text(damaged)
            self.assertEqual(removed_avatars(self.packs_dir, self.banks_dir), set())

    async def test_an_avatar_the_studio_did_not_make_is_not_deleted(self):
        await self._two_avatars()
        hand_made = self.packs_dir / "nova_two-avatar" / "manifest.json"
        hand_made.write_text(json.dumps({"slug": "nova_two", "name": "Nova Two", "pack_tier": "full"}))
        (self.banks_dir / "orin_wander_bank.safetensors").write_bytes(b"{}")  # a bank somebody put here themselves
        self.assertEqual(
            {s: a["removable"] for s, a in (await self._avatars()).items()},
            {"nova": True, "nova_two": False, "orin": False},
        )
        for slug in ("nova_two", "orin"):
            r = await self.client.delete(f"/v1/studio/avatars/{slug}")
            self.assertEqual(r.status, 403, slug)
        self.assertEqual((await self.client.delete("/v1/studio/avatars/nobody")).status, 404)
        self.assertTrue(hand_made.is_file() and (self.banks_dir / "orin_wander_bank.safetensors").is_file())

    async def test_another_avatars_clips_are_not_counted_as_this_ones(self):
        # The engine's inventory describes whoever is on its stage ("nova" here), not the avatar asked about.
        self.forged_clips["wave"] = {}
        pack = self.packs_dir / "orin-avatar"
        (pack / "identity").mkdir(parents=True)
        (pack / "identity" / "home.png").write_bytes(TINY_PNG)
        async with self.client.get("/v1/studio/motions/nova") as r:
            self.assertNotIn("wave", (await r.json())["missing_core_ids"])
        async with self.client.get("/v1/studio/motions/orin") as r:
            self.assertIn("wave", (await r.json())["missing_core_ids"])

    async def test_auto_ensure_missing_motions_and_preview(self):
        async with self.client.get("/v1/studio/motions/nova") as r:
            self.assertEqual(r.status, 200)
            inv = await r.json()
        self.assertTrue(inv["motion_forge"])
        self.assertIn("idle-warm", inv["missing_core_ids"])
        self.assertIn("wave", inv["missing_core_ids"])

        # Auto-ensure two standard clips synchronously
        async with self.client.post(
            "/v1/studio/motions/ensure",
            json={"entity": "nova", "clips": ["idle-warm", "wave"], "background": False},
        ) as r:
            self.assertEqual(r.status, 200)
            res = await r.json()
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["forged"]), 2)

        # Verify manifest upgraded from minimal -> core and MP4 preview served cleanly
        man = json.loads((self.packs_dir / "nova-avatar" / "manifest.json").read_text())
        self.assertEqual(man["pack_tier"], "core")
        self.assertEqual({c["id"] for c in man["clips"]}, {"idle-warm", "wave"})

        async with self.client.get("/v1/studio/clip/nova/wave.mp4") as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(await r.read(), TINY_MP4)

        # Verify second ensure is a clean no-op
        async with self.client.post(
            "/v1/studio/motions/ensure",
            json={"entity": "nova", "clips": ["idle-warm", "wave"], "background": False},
        ) as r:
            res2 = await r.json()
        self.assertTrue(res2.get("already_complete"))

        # Verify preview-live directs Glitter
        async with self.client.post(
            "/v1/studio/motions/preview-live",
            json={"id": "wave", "category": "gesture"},
        ) as r:
            self.assertEqual(r.status, 200)
        direct_calls = [b for p, b in self.glitter_requests if p == "/v1/live/direct"]
        self.assertEqual(direct_calls[-1]["gesture"], "wave")

    def _directions(self) -> list[dict]:
        return [b for p, b in self.glitter_requests if p == "/v1/live/direct"]

    async def _play(self, **body) -> dict:
        async with self.client.post("/v1/studio/motions/preview-live", json=body) as r:
            self.assertEqual(r.status, 200)
            return await r.json()

    async def test_play_plays_the_clip_that_was_asked_for_whatever_its_kind(self):
        # A clip to rest on is played by name like a gesture. It used to set the avatar's mood to the
        # clip's mood instead: nothing to see for a warm clip, and a mood changed for good for the rest.
        await self._play(id="idle-shrug", category="idle", mood="warm")
        await self._play(id="idle-think", category="idle", mood="think")
        self.assertEqual([d.get("gesture") for d in self._directions()], ["idle-shrug", "idle-think"])
        self.assertFalse(any("mood" in d for d in self._directions()))
        # a mood alone is still a mood
        await self._play(category="idle", mood="think")
        self.assertEqual(self._directions()[-1].get("mood"), "think")
        self.assertNotIn("gesture", self._directions()[-1])

    async def test_play_says_whether_the_clip_started(self):
        from unittest import mock

        import studio.api as api

        # an engine that does not say what is on its stage: the answer is the one it always was
        res = await self._play(id="wave", category="gesture", wait=True)
        self.assertTrue(res["ok"])
        self.assertNotIn("playing", res)

        # the engine shows the clip: under the name asked for, or its own name for a clip it filmed
        self.stage.update(active_clip="idle-warm", state="idle")
        self.on_direct = lambda body: self.stage.update(active_clip=body["gesture"])
        res = await self._play(id="wave", category="gesture", wait=True)
        self.assertEqual((res["ok"], res["playing"]), (True, True))
        self.on_direct = lambda body: self.stage.update(active_clip="forged_" + body["gesture"])
        self.assertTrue((await self._play(id="smile", category="emotion", wait=True))["playing"])

        with mock.patch.object(api, "PLAY_ASK_EVERY", 0.05), mock.patch.object(api, "PLAY_WAIT", 0.6):
            # The engine drops, without a word, a repeat of the clip it has just played. Play asks
            # again until the engine takes it.
            self.stage.update(active_clip="idle-warm")
            asks: list[dict] = []
            self.on_direct = lambda body: (asks.append(body), len(asks) >= 3 and self.stage.update(active_clip="nod"))
            res = await self._play(id="nod", category="gesture", wait=True)
            self.assertTrue(res["playing"])
            self.assertEqual(len(asks), 3)

            # while the avatar speaks the clip waits its turn: said at once, and not asked for twice
            self.stage.update(active_clip="speech_live", state="speaking")
            asks.clear()
            self.on_direct = asks.append
            res = await self._play(id="nod", category="gesture", wait=True)
            self.assertEqual((res["ok"], res.get("playing"), res["waiting"]), (True, None, "speaking"))
            self.assertEqual(len(asks), 1)

            # a clip the engine never plays is not reported as played
            self.stage.update(active_clip="idle-warm", state="idle")
            res = await self._play(id="nod", category="gesture", wait=True)
            self.assertFalse(res["ok"])
            self.assertIn("Nod did not start", res["error"])

    async def test_play_of_a_clip_still_on_stage_waits_for_that_showing_to_end(self):
        # The engine leaves out a clip that is on its stage. Seeing it there is no proof the press
        # played it: the clip is asked for when the showing before it is over.
        self.stage.update(active_clip="nod", state="idle")
        on_stage_when_asked: list[str] = []
        self.on_direct = lambda body: (on_stage_when_asked.append(self.stage["active_clip"]), self.stage.update(active_clip="nod"))
        asyncio.get_running_loop().call_later(0.3, lambda: self.stage.update(active_clip="idle-warm"))
        res = await self._play(id="nod", category="gesture", wait=True)
        self.assertTrue(res["playing"])
        self.assertEqual(on_stage_when_asked, ["idle-warm"])

    async def _stream(self, **body) -> list[dict]:
        async with self.client.post("/v1/studio/motions/generate-stream", json={"entity": "nova", **body}) as r:
            self.assertEqual(r.status, 200)
            text = await r.text()
        return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]

    def test_no_clip_of_the_warm_mood_is_directed_to_smile(self):
        # The video model performs what a direction names. A smile named in the clips an avatar rests
        # on is held through its whole rest, and on a portrait that already smiles it turns strained.
        warm = [s for s in STANDARD_MOTION_CATALOG if s["category"] == "idle" and s["mood"] == "warm"]
        self.assertGreaterEqual(len(warm), 6)
        for spec in warm:
            self.assertNotRegex(spec["prompt"].lower(), r"smil|grin", spec["id"])

    async def test_a_clip_is_made_again_with_the_users_own_direction(self):
        from studio.motions import _CAMERA, find_standard_motion

        await self._build_nova_bank()
        await self._film("nod", "idle-curious")
        encoded = lambda: [b["prompt"] for path, b in self.glitter_requests if path == "/v1/live/encode_prompt"]
        rows = await self._clip_rows()
        standard = find_standard_motion("idle-curious")["prompt"].removesuffix(_CAMERA)
        # what the box shows before anybody directs a clip: the standard direction, without the camera line
        self.assertEqual((rows["idle-curious"]["direction"], rows["idle-curious"]["default_direction"]), (standard, standard))
        self.assertEqual(rows["nod"]["direction"], find_standard_motion("nod")["prompt"].removesuffix(_CAMERA))

        own = {"nod": "  Nods twice, slowly, with the eyes closed.  ", "idle-curious": "Looks down at notes, then back up."}
        events = await self._stream(clips=["nod", "idle-curious"], force=True, directions=own)
        self.assertEqual([e["ok"] for e in events if e["type"] == "clip_done"], [True, True])
        # a gesture is filmed from the words as written; an idle keeps the line that holds its camera still
        self.assertEqual(encoded()[-2:], ["Nods twice, slowly, with the eyes closed.", "Looks down at notes, then back up." + _CAMERA])
        rows = await self._clip_rows()
        self.assertEqual(rows["nod"]["direction"], "Nods twice, slowly, with the eyes closed.")
        self.assertEqual((rows["idle-curious"]["direction"], rows["idle-curious"]["default_direction"]), (own["idle-curious"], standard))

        # made again with nothing written, or with the standard words, a clip is the standard one again
        before = len(encoded())
        await self._stream(clips=["nod", "idle-curious"], force=True, directions={"nod": "", "idle-curious": standard})
        rows = await self._clip_rows()
        self.assertEqual(rows["nod"]["direction"], find_standard_motion("nod")["prompt"].removesuffix(_CAMERA))
        self.assertEqual(rows["idle-curious"]["direction"], standard)
        self.assertFalse([text for text in encoded()[before:] if "eyes closed" in text or "notes" in text])

    async def test_a_move_of_the_users_own_keeps_its_direction_when_made_again(self):
        await self._build_nova_bank()
        move = {"id": "salute", "title": "Salute", "category": "gesture", "prompt": "Two fingers to the brow."}
        await self._stream(custom_clips=[move], force=True)
        self.assertEqual((await self._clip_rows())["salute"]["direction"], "Two fingers to the brow.")
        await self._stream(clips=["salute"], force=True, directions={"salute": "Two fingers to the brow, then a wink."})
        row = (await self._clip_rows())["salute"]
        self.assertEqual((row["direction"], row["default_direction"]), ("Two fingers to the brow, then a wink.", ""))
        long = await self._stream(clips=["salute"], force=True, directions={"salute": "x" * 5000})
        self.assertEqual(len((await self._clip_rows())["salute"]["direction"]), 600, long)

    async def test_filming_waits_while_a_scene_is_showing(self):
        from unittest import mock

        await self._build_nova_bank()
        self.scene_shows = 2
        with mock.patch("studio.motions.SCENE_WAIT_S", 0.01):
            events = await self._stream(clips=["nod"], force=True)
        self.assertTrue(next(e for e in events if e["type"] == "clip_done")["ok"])
        self.assertEqual(self.scene_shows, 0)
        self.assertEqual(len([1 for path, _ in self.glitter_requests if path == "/v1/live/forge_gesture"]), 1)

    async def test_pending_forge_is_not_success_and_preserves_the_previous_take(self):
        from unittest import mock
        from studio import motions

        bank, manifest = await self._build_nova_bank()
        await self._stream(clips=["nod"], force=True)
        clip = self.packs_dir / "nova-avatar" / "clips" / "nod.mp4"
        before = [p.read_bytes() for p in (clip, bank, manifest)]
        original = motions._http_json

        def pending(url, *args, **kwargs):
            if url.endswith("/forge_gesture"):
                return {"ok": True, "queued": True, "already_forging": True, "ready_now": False}
            return original(url, *args, **kwargs)

        with mock.patch.object(motions, "_http_json", pending):
            events = await self._stream(clips=["nod"], force=True)
        done = next(e for e in events if e["type"] == "clip_done")
        self.assertFalse(done["ok"])
        self.assertIn("Still filming", done["error"])
        self.assertEqual([p.read_bytes() for p in (clip, bank, manifest)], before)
        self.assertFalse(list(clip.parent.glob(".take-*")))

    async def test_seeded_rest_variations_are_distinct_and_reproducible(self):
        from studio.motions import REST_TAKES

        await self._build_nova_bank()
        await self._stream(clips=["idle-warm", "idle-warm-b"], seed=827, force=True)
        await self._stream(clips=["idle-warm-b"], seed=827, force=True)
        seeds = [b["seed"] for path, b in self.glitter_requests if path == "/v1/live/forge_gesture"]
        self.assertEqual(seeds, [827, 827 + REST_TAKES, 827 + REST_TAKES])

    async def test_the_stream_says_which_take_is_being_filmed_and_why_it_films_again(self):
        from unittest import mock

        import studio.motions as motions

        move = {"id": "salute", "title": "Salute", "category": "gesture", "prompt": "Two fingers to the brow."}
        verdicts = iter([0.60, 0.50, 0.10])  # a gesture has to come home: twice it does not
        judge = lambda _path: {**GOOD_TAKE, "residual": next(verdicts)}
        with mock.patch.object(motions, "clip_quality", judge):
            events = await self._stream(custom_clips=[move], force=True)
        takes = [(e["take"], e["of"], e["missed"]) for e in events if e["type"] == "clip_take"]
        self.assertEqual(takes, [(1, 6, ""), (2, 6, "came back to the portrait"), (3, 6, "came back to the portrait")])
        self.assertTrue(all(e["id"] == "salute" for e in events if e["type"] == "clip_take"))
        types = [e["type"] for e in events]
        self.assertLess(types.index("clip_start"), types.index("clip_take"))
        self.assertTrue([e for e in events if e["type"] == "clip_done"][0]["ok"])

        # no take worth keeping: the stream says so, and why
        await self._build_nova_bank()
        self.looks = ["nothing"] * 100
        events = await self._stream(custom_clips=[{**move, "id": "bow", "title": "Bow"}], force=True)
        done = [e for e in events if e["type"] == "clip_done"][0]
        self.assertFalse(done["ok"])
        self.assertIn("no take of 'Bow' showed the gesture", done["error"])
        self.assertEqual(events[-1]["type"], "done")

    async def test_a_stream_dropped_while_a_clip_is_filmed_leaves_nothing_half_done(self):
        # The page is closed, or the request is cancelled, in the middle of a take. The filming goes on:
        # when it ends the clip is ready, not "being made" for ever, and the engine is given the bank.
        from studio.api import MOTION_MANAGER_KEY

        await self._build_nova_bank()
        filming, go_on = asyncio.Event(), asyncio.Event()

        filmed: list[int] = []

        async def hold():  # the second clip is held while it is filmed; the first is in the bank by then
            filmed.append(1)
            if len(filmed) == 2:
                filming.set()
                await go_on.wait()

        manager = self.app[MOTION_MANAGER_KEY]
        # dropped before a clip is filmed at all: nothing is left looking as if it were being made
        stream = manager.stream_generate_motions("nova", clip_ids=["wave"], force=True)
        async for ev in stream:
            if ev["type"] == "clip_start":
                break
        await stream.aclose()
        self.assertNotEqual(manager._clip_state.get("nova", {}).get("wave"), "generating")

        self.during_forge = hold
        stream = manager.stream_generate_motions("nova", clip_ids=["nod", "wave"], force=True)
        async for ev in stream:
            if ev["type"] == "clip_take" and ev["id"] == "wave":
                break
        await filming.wait()
        await stream.aclose()
        shown = len(self.registered)

        async def wave() -> dict:
            async with self.client.get("/v1/studio/motions/nova") as r:
                return next(c for c in (await r.json())["standard"] if c["id"] == "wave")

        self.assertEqual((await wave())["status"], "generating")
        self.assertEqual(len(self.registered), shown)  # not given a bank that is still being written
        go_on.set()
        for _ in range(100):
            if (await wave())["status"] != "generating" and len(self.registered) > shown:
                break
            await asyncio.sleep(0.05)
        self.assertEqual((await wave())["status"], "ready")
        self.assertEqual(len(self.registered), shown + 1)

    async def test_a_new_move_is_listed_as_being_made_while_it_is_filmed(self):
        # a page opened, or opened again, while a new move is filmed shows it being made
        seen: list[dict] = []

        async def look():
            async with self.client.get("/v1/studio/motions/nova") as r:
                seen.append(await r.json())

        self.during_forge = look
        await self._stream(
            custom_clips=[{"id": "salute", "title": "Salute", "category": "gesture", "prompt": "Two fingers to the brow."}],
            force=True,
        )
        self.assertEqual([(c["id"], c["status"]) for c in seen[0]["custom"]], [("salute", "generating")])
        async with self.client.get("/v1/studio/motions/nova") as r:
            after = await r.json()
        self.assertEqual([(c["id"], c["status"]) for c in after["custom"]], [("salute", "ready")])

    async def test_a_batch_comes_back_to_a_clip_whose_takes_all_missed(self):
        from studio.api import MOTION_MANAGER_KEY

        manager = self.app[MOTION_MANAGER_KEY]
        filmed = []

        def film(slug, spec, **_):
            filmed.append(spec["id"])
            if filmed == ["nod"] or spec["id"] == "wave":
                raise RuntimeError("no take came home")
            return {"ok": True}

        with patch.object(manager, "forge_single_motion_sync", film):
            events = await self._stream(clips=["nod", "wave", "thumbs-up"])
            self.assertEqual(filmed, ["nod", "wave", "thumbs-up", "nod", "wave"])
            self.assertEqual([(e["id"], e["ok"]) for e in events if e["type"] == "clip_done"],
                             [("thumbs-up", True), ("nod", True), ("wave", False)])
            self.assertEqual([e["id"] for e in events[-1]["errors"]], ["wave"])
            filmed.clear()
            out = await manager.ensure_standard_motions("nova", clip_ids=["nod", "wave"], background=False)
            self.assertEqual(filmed, ["nod", "wave", "nod", "wave"])
            self.assertEqual([e["id"] for e in out["errors"]], ["wave"])
            filmed.clear()
            await self._stream(clips=["wave"])  # somebody waits for this one: they decide
            self.assertEqual(filmed, ["wave"])

    async def test_studio_sse_streams_custom_and_regen_clips(self):
        async with self.client.post(
            "/v1/studio/motions/generate-stream",
            json={
                "entity": "nova",
                "custom_clips": [
                    {"id": "heart-hands", "title": "Heart Hands", "category": "gesture", "prompt": "Form a heart with hands"}
                ],
                "force": True,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            text = await r.text()
        events = [
            json.loads(line[6:])
            for line in text.splitlines()
            if line.startswith("data: ")
        ]
        types = [e["type"] for e in events]
        self.assertIn("start", types)
        self.assertIn("clip_start", types)
        self.assertIn("clip_done", types)
        self.assertEqual(types[-1], "done")
        done_clip = [e for e in events if e["type"] == "clip_done"][0]
        self.assertEqual(done_clip["id"], "heart-hands")
        self.assertTrue(done_clip["ok"])
        self.assertEqual(done_clip["url"], "/v1/studio/clip/nova/heart-hands.mp4")

    async def test_integrated_avatar_video_and_multi_ref_open_compose(self):
        # 1. Integrated FlashHead + LTX-2.5 avatar video in "home"
        async with self.client.post(
            "/v1/videos/avatar",
            json={"entity": "nova", "script": "[waves] Hey from home!", "scene": "home", "bookend": True},
        ) as r:
            self.assertEqual(r.status, 200)
            av = await r.json()
        self.assertTrue(av["ok"])
        av_req = [b for p, b in self.glitter_requests if p == "/v1/live/render_avatar_video"][-1]
        self.assertIn("home", av_req["scene_prompt"].lower())

        # 2. Open-ended multi-reference video (Qwen-Image keyframe stage -> LTX-2.5 video)
        ref_uri = "data:image/png;base64," + base64.b64encode(TINY_PNG).decode("ascii")
        async with self.client.post(
            "/v1/videos/compose",
            json={
                "entity": "nova",
                "prompt": "Full-body shot spinning on a neon rooftop",
                "references": [ref_uri],
                "aspect_ratio": "9:16",
                "script": "Look at this view!",
                "duration": 5,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            cv = await r.json()
        self.assertTrue(cv["ok"])
        self.assertTrue(cv.get("staged_keyframe"))
        edit_req = [b for p, b in self.glitter_requests if p == "/v1/images/edits"][-1]
        self.assertEqual(edit_req["width"], 480)
        self.assertEqual(edit_req["height"], 832)
        vg_req = [b for p, b in self.glitter_requests if p == "/v1/videos/generations"][-1]
        self.assertEqual(vg_req["script"], "Look at this view!")
        self.assertTrue(vg_req["image"].startswith("data:image/png;base64,"))

        # 3. Pure text-to-video (no references, no firstFrame -> Qwen-Image T2I keyframe -> LTX-2.5 I2V)
        async with self.client.post(
            "/v1/videos/compose",
            json={
                "entity": "nova",
                "prompt": "A retro arcade cabinet in a dark room, camera slowly pushing in",
                "duration": 4,
            },
        ) as r:
            self.assertEqual(r.status, 200)
            t2v = await r.json()
        self.assertTrue(t2v["ok"])
        self.assertTrue(t2v.get("staged_keyframe"))
        gen_req = [b for p, b in self.glitter_requests if p == "/v1/images/generations"][-1]
        self.assertIn("retro arcade cabinet", gen_req["prompt"])
        vg_t2v = [b for p, b in self.glitter_requests if p == "/v1/videos/generations"][-1]
        self.assertTrue(vg_t2v["image"].startswith("data:image/png;base64,"))

    async def test_a_clip_is_served_by_its_own_name_and_nothing_else_on_disk(self):
        (self.packs_dir / "nova-avatar" / "clips").mkdir(parents=True, exist_ok=True)
        (self.tmp_root / "outside.mp4").write_bytes(b"not a clip of hers")
        up = "..%2F" * 6 + str(self.tmp_root / "outside").lstrip("/").replace("/", "%2F")
        for clip in (up, "..%2F..%2F..%2Foutside"):
            async with self.client.get(f"/v1/studio/clip/nova/{clip}.mp4") as r:
                self.assertIn(r.status, (400, 404), clip)
                self.assertNotIn(b"not a clip", await r.read())

    async def test_two_requests_for_one_clip_film_it_once(self):
        from studio.motions import MotionForgeManager
        import threading

        mgr = MotionForgeManager(engine_url=self.engine_url, packs_root=self.packs_dir, banks_dir=self.banks_dir)
        started, release, filmings = threading.Event(), threading.Event(), []

        def film(slug, spec, **how):
            filmings.append(spec["id"])
            started.set()
            release.wait(5)
            return {"ok": True, "id": spec["id"], "compiled": True}

        with unittest.mock.patch.object(mgr, "_film", film):
            loop = asyncio.get_running_loop()
            first = loop.run_in_executor(None, mgr.forge_single_motion_sync, "nova", {"id": "wave"})
            await loop.run_in_executor(None, started.wait, 5)
            second = loop.run_in_executor(None, mgr.forge_single_motion_sync, "nova", {"id": "wave"})
            await asyncio.sleep(0.05)
            release.set()
            self.assertEqual(await first, await second)
            self.assertEqual(filmings, ["wave"])
            await loop.run_in_executor(None, mgr.forge_single_motion_sync, "nova", {"id": "wave"})
            self.assertEqual(filmings, ["wave", "wave"])  # asked for afresh, filmed afresh

    async def test_auto_forge_opt_in_default_and_standby_gate(self):
        from studio.api import MOTION_MANAGER_KEY
        from studio.motions import MotionForgeManager

        # 1. Auto-forge is strictly opt-in by default (SPARKLIVE_AUTO_FORGE_MOTIONS defaults to "0")
        old_env = os.environ.pop("SPARKLIVE_AUTO_FORGE_MOTIONS", None)
        try:
            mgr_default = MotionForgeManager(
                engine_url=self.engine_url, packs_root=self.packs_dir, banks_dir=self.banks_dir
            )
            self.assertFalse(mgr_default.auto_forge_enabled)

            os.environ["SPARKLIVE_AUTO_FORGE_MOTIONS"] = "1"
            mgr_optin = MotionForgeManager(
                engine_url=self.engine_url, packs_root=self.packs_dir, banks_dir=self.banks_dir
            )
            self.assertTrue(mgr_optin.auto_forge_enabled)
        finally:
            if old_env is not None:
                os.environ["SPARKLIVE_AUTO_FORGE_MOTIONS"] = old_env
            else:
                os.environ.pop("SPARKLIVE_AUTO_FORGE_MOTIONS", None)

        # 2. Background auto-forge MUST pause while any live viewer is connected and resume on standby
        mgr = self.app[MOTION_MANAGER_KEY]
        mgr.standby_poll_s = 0.03
        self.live_viewers_active = True
        try:
            async with self.client.get("/v1/studio/motions/nova") as r:
                inv = await r.json()
            self.assertFalse(inv["auto_forge_enabled"])
            self.assertTrue(inv["live_active"])

            before_forges = sum(1 for p, _ in self.glitter_requests if p == "/v1/live/forge_gesture")
            res = await mgr.ensure_standard_motions("nova", clip_ids=["nod"], background=True)
            self.assertTrue(res["ok"])
            self.assertTrue(res["background"])
            await asyncio.sleep(0.16)
            during_forges = sum(1 for p, _ in self.glitter_requests if p == "/v1/live/forge_gesture")
            self.assertEqual(during_forges, before_forges, "Must NOT forge while live viewer is active!")

            # End live call -> standby -> queued background clip forges immediately
            self.live_viewers_active = False
            task = mgr._tasks.get("nova")
            self.assertIsNotNone(task)
            out = await asyncio.wait_for(task, timeout=3.0)
            self.assertTrue(out["ok"])
            self.assertEqual(len(out["forged"]), 1)
            self.assertEqual(out["forged"][0]["id"], "nod")
        finally:
            self.live_viewers_active = False
            mgr.close()

    async def test_generate_local_motion_clips_prefers_local_ltx25(self):
        from studio.builder import generate_local_motion_clips

        home_png = self.packs_dir / "nova-avatar" / "identity" / "home.png"
        clips_dir = self.packs_dir / "nova-avatar" / "clips"
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(
            None,
            lambda: generate_local_motion_clips(
                self.engine_url,
                home_png,
                clips_dir,
                slug="nova",
                clip_ids=["idle-warm", "wave"],
                packs_root=self.packs_dir,
                banks_dir=self.banks_dir,
            ),
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["engine"], "ltx25")
        self.assertEqual(set(res["clips"].keys()), {"idle-warm", "wave"})

    async def test_batch_build_reports_a_missing_gesture_and_finishes_the_next(self):
        from studio.builder import generate_local_motion_clips

        folder = self.packs_dir / "nova-avatar"
        events = []
        with unittest.mock.patch("studio.motions.clip_quality", side_effect=[{**GOOD_TAKE, "dip": 0}] * 5 + [GOOD_TAKE]):
            result = await asyncio.to_thread(
                generate_local_motion_clips, self.engine_url, folder / "identity/home.png", folder / "clips",
                slug="nova", clip_ids=["nod", "wave"], packs_root=self.packs_dir,
                banks_dir=self.banks_dir, on_clip_event=events.append,
            )
        self.assertFalse(result["ok"])
        self.assertEqual(set(result["clips"]), {"wave"})
        self.assertEqual(result["errors"][0]["id"], "nod")
        self.assertIn("chin", next(ev for ev in events if ev["type"] == "clip_done")["error"])

    async def test_gateway_media_hub_chunk_cushion_scales_for_ltx25(self):
        from gateway.webrtc_gateway import (
            GlitterMediaHub,
            PreparedFrame,
            SPEAK_TARGET_FRAMES,
        )
        import numpy as np

        hub = GlitterMediaHub("http://127.0.0.1:8791")
        self.assertGreaterEqual(hub.frame_q.maxlen or 0, 180)
        self.assertEqual(hub._speak_target_frames(), SPEAK_TARGET_FRAMES)
        self.assertEqual(hub._idle_target_frames(), 38)  # enough idle for the first block of a reply

        hub.note_engine_chunk_frames(48, live_world=True)
        self.assertEqual(hub._speak_target_frames(), 72)
        # In a place, a reply plays over the queued pictures, so more of them are held.
        self.assertEqual(hub._idle_target_frames(), 122)
        self.assertEqual(hub._idle_low_water(), 120)

        hub.note_engine_chunk_frames(56, live_world=False)
        self.assertEqual(hub._speak_target_frames(), 80)
        self.assertEqual(hub._idle_target_frames(), 76)
        self.assertEqual(hub._idle_low_water(), 60)

        hub.note_engine_chunk_frames(64, live_world=True)
        self.assertEqual(hub._speak_target_frames(), 88)
        self.assertEqual(hub._idle_target_frames(), 122)
        self.assertEqual(hub._idle_low_water(), 120)

        # Scene transition arms deferred zero-freeze crossfade WITHOUT prematurely emptying frame_q!
        z48 = np.zeros(960, dtype=np.int16)
        hub.last_rgb = np.full((512, 512, 3), 120, dtype=np.uint8)
        hub.has_live_rgb = True
        for i in range(20):
            hub.frame_q.append(PreparedFrame(None, b"jpg", b"", (z48, z48), is_speaking=(i < 3)))
        hub.begin_scene_transition(fade_ms=320, live_world=False)
        self.assertEqual(len(hub.frame_q), 20)
        self.assertTrue(hub._trans_pending_cut)
        self.assertTrue(hub._force_scene_pull)
        self.assertAlmostEqual(hub._trans_dur, 0.32, places=3)

        # LTX speech onset keeps smooth idle frames playing until Speech Chunk 0 arrives,
        # arming deferred silent-frame drop so there is ZERO freeze AND ZERO onset lag!
        hub.frame_q.clear()
        for _ in range(40):
            hub.frame_q.append(PreparedFrame(None, b"jpg", b"", (z48, z48), is_speaking=False))
        hub.trim_idle_for_speech_onset()
        self.assertEqual(len(hub.frame_q), 40)
        self.assertTrue(hub._drop_silent_on_next_speech)

        hub.note_engine_chunk_frames(24)
        self.assertEqual(hub._speak_target_frames(), SPEAK_TARGET_FRAMES)
        self.assertEqual(hub._idle_target_frames(), 38)  # enough idle for the first block of a reply


def test_quiet_listening_can_move_detailed_hair_without_a_gesture():
    from studio.motion_review import motion_miss

    # A real slow change of angle against a detailed portrait, rounded
    # to frame fractions. The old appearance cutoffs rejected this take.
    q = {
        **GOOD_TAKE, "frames": 144, "reach": 0.516, "tilt": 0.080, "face_step_6": 0.027,
        "sway": 0.058, "landing_offset": 0.006, "face_return": 0.012, "motion": 0.031,
        "zoom": 0.016, "dip": 0.001, "turn": 0.005, "residual": 0.105,
    }
    assert not motion_miss(q, rest=True)
    for key, value in [
        ("dip", 0.022), ("turn", 0.025), ("face_return", 0.024),
        ("face_step_6", 0.04), ("landing_offset", 0.022), ("tilt", 0.10),
        ("sway", 0.08), ("motion", 0.04), ("reach", 0.63), ("frames", 72),
        ("zoom", 0.036), ("residual", 0.2), ("held", True),
    ]:
        assert motion_miss({**q, key: value}, rest=True), key


def test_long_listener_checks_the_actual_landing_and_bilateral_motion():
    from studio.motion_review import motion_miss

    q = {
        **GOOD_TAKE, "frames": 240, "reach": 0.49, "tilt": 0.08, "face_step_6": 0.039,
        "sway": 0.058, "landing_offset": 0.03, "face_return": 0.031, "motion": 0.025,
        "from_center": 0.053, "end_center": 0.004, "end_cheeks": 0.006, "face_step_p95": 0.018, "both_step_6": 0.022,
        "dip": 0.005, "turn": 0.004,
    }
    assert not motion_miss(q, rest=True)
    assert not motion_miss(q, one_shot=True, clip_id="laugh")
    assert motion_miss({**q, "end_cheeks": 0.03}, one_shot=True, clip_id="laugh")
    assert motion_miss({**q, "residual": 0.2}, one_shot=True, clip_id="laugh")
    for key, value in [
        ("from_center", 0.08), ("end_center", 0.02), ("end_cheeks", 0.03), ("face_step_p95", 0.034),
        ("both_step_6", 0.038), ("face_step_6", 0.06), ("dip", 0.026), ("turn", 0.04),
        ("held", True), ("zoom", 0.036), ("residual", 0.22),
    ]:
        assert motion_miss({**q, key: value}, rest=True), key


if __name__ == "__main__":
    unittest.main()
