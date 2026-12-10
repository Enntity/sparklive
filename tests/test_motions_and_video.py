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
import unittest

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studio.api import mount_studio_routes  # noqa: E402
from studio.motions import STANDARD_MOTION_CATALOG, canon_motion_id  # noqa: E402

TINY_MP4 = bytes.fromhex("00000018667479706d703432") + b"\x00" * 2048
TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


class MotionAndVideoInterfaceTests(AioHTTPTestCase):
    async def get_application(self):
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

        mock_glitter = web.Application()

        async def mock_health(_req):
            return web.json_response(
                {
                    "ok": True,
                    "entity": "nova",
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
                }
            )

        async def mock_ltx_prompts(_req):
            return web.json_response(
                {
                    "ok": True,
                    "active_prompt": "std_idle_warm",
                    "prompts": [s["prompt_key"] for s in STANDARD_MOTION_CATALOG] + ["std_return_home"],
                }
            )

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
            self.glitter_requests.append(("/v1/live/forge_gesture", body))
            cid = canon_motion_id(body.get("id") or body.get("gesture") or "")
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
            return web.json_response(
                {
                    "ok": True,
                    "id": cid,
                    "total_frames": 72,
                    "duration_s": 2.88,
                    "bookend_psnr_db": 46.2,
                    "mp4_path": mp4_out or "",
                    "mp4_bytes": len(TINY_MP4),
                    "b64_mp4": base64.b64encode(TINY_MP4).decode("ascii"),
                }
            )

        async def mock_direct(req):
            body = await req.json()
            self.glitter_requests.append(("/v1/live/direct", body))
            return web.json_response({"ok": True})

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
            return web.json_response(
                {"ok": True, "data": [{"b64_json": base64.b64encode(TINY_PNG).decode("ascii")}]}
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

        mock_glitter.router.add_get("/health", mock_health)
        mock_glitter.router.add_get("/v1/live/ltx_prompts", mock_ltx_prompts)
        mock_glitter.router.add_get("/v1/live/motion_clips", mock_motion_clips)
        mock_glitter.router.add_post("/v1/live/forge_gesture", mock_forge)
        mock_glitter.router.add_post("/v1/live/direct", mock_direct)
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

    async def test_gateway_media_hub_chunk_cushion_scales_for_ltx25(self):
        from gateway.webrtc_gateway import (
            GlitterMediaHub,
            IDLE_TARGET_FRAMES,
            PreparedFrame,
            SPEAK_TARGET_FRAMES,
        )
        import numpy as np

        hub = GlitterMediaHub("http://127.0.0.1:8791")
        self.assertGreaterEqual(hub.frame_q.maxlen or 0, 180)
        self.assertEqual(hub._speak_target_frames(), SPEAK_TARGET_FRAMES)
        self.assertEqual(hub._idle_target_frames(), IDLE_TARGET_FRAMES)

        hub.note_engine_chunk_frames(48, live_world=True)
        self.assertEqual(hub._speak_target_frames(), 72)
        self.assertEqual(hub._idle_target_frames(), 68)
        self.assertEqual(hub._idle_low_water(), 52)

        hub.note_engine_chunk_frames(56, live_world=False)
        self.assertEqual(hub._speak_target_frames(), 80)
        self.assertEqual(hub._idle_target_frames(), 76)
        self.assertEqual(hub._idle_low_water(), 60)

        hub.note_engine_chunk_frames(64, live_world=True)
        self.assertEqual(hub._speak_target_frames(), 88)
        self.assertEqual(hub._idle_target_frames(), 84)
        self.assertEqual(hub._idle_low_water(), 68)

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
        self.assertEqual(hub._idle_target_frames(), IDLE_TARGET_FRAMES)


if __name__ == "__main__":
    unittest.main()
