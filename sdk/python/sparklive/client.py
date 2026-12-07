# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency Python REST client for SparkLive (`:8790` gateway or `:8791` Glitter)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import urllib.request
from typing import Any


class SparkLiveClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8790", entity: str = "", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.entity = entity
        self.timeout = timeout

    def _req(self, method: str, path: str, payload: dict[str, Any] | None = None, raw_body: bytes | None = None, content_type: str = "application/json") -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        data: bytes | None = None
        if raw_body is not None:
            data = raw_body
            headers["Content-Type"] = content_type
        elif payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._req("GET", "/health")

    def speak(
        self,
        text: str,
        *,
        entity: str | None = None,
        voice_register: str = "",
        mood: str = "",
        queue: bool = True,
        reset_conversation: bool = True,
        continue_conversation: bool = False,
        temperature: float = 1.00,
        top_p: float = 0.90,
        top_k: int = 30,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": text,
            "queue": queue,
            "reset_conversation": reset_conversation,
            "continue_conversation": continue_conversation,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }
        ent = entity if entity is not None else self.entity
        if ent:
            payload["entity"] = ent
        if voice_register:
            payload["voice_register"] = voice_register
        if mood:
            payload["mood"] = mood
        return self._req("POST", "/v1/live/speak", payload)

    def direct(self, *, mood: str = "", gesture: str = "", source: str = "python-sdk") -> dict[str, Any]:
        payload: dict[str, Any] = {"source": source}
        if mood:
            payload["mood"] = mood
        if gesture:
            payload["gesture"] = gesture
        return self._req("POST", "/v1/live/direct", payload)

    def barge_in(self) -> dict[str, Any]:
        return self._req("POST", "/v1/live/barge_in", {})

    def switch_entity(self, entity: str, *, mood: str = "warm") -> dict[str, Any]:
        self.entity = entity
        return self._req("POST", "/v1/live/switch", {"entity": entity, "mood": mood})

    def show_overlay(self, image: Path | bytes, *, caption: str = "", duration_sec: float = 0.0, fade_ms: int = 450) -> dict[str, Any]:
        raw = image.read_bytes() if isinstance(image, Path) else image
        return self._req(
            "POST",
            "/v1/live/overlay",
            {
                "image_b64": base64.b64encode(raw).decode("ascii"),
                "caption": caption,
                "duration_sec": duration_sec,
                "fade_ms": fade_ms,
            },
        )

    def clear_overlay(self, *, fade_ms: int = 450) -> dict[str, Any]:
        return self._req("POST", "/v1/live/overlay/clear", {"fade_ms": fade_ms})

    def snapshot(self) -> dict[str, Any]:
        return self._req("GET", "/v1/live/snapshot")

    def transcribe(self, wav_bytes: bytes) -> dict[str, Any]:
        """Transcribe 16 kHz WAV via Glitter Parakeet (returns both `text` and zero-latency CPU `prosody`)."""
        return self._req("POST", "/v1/audio/transcriptions", raw_body=wav_bytes, content_type="audio/wav")

    def register_entity(
        self,
        entity: str,
        *,
        voice_ref: str,
        bank: str,
        manifest: str = "",
        activate: bool = True,
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            "/v1/live/register_entity",
            {
                "entity": entity,
                "voice_ref_path": voice_ref,
                "bank_path": bank,
                "manifest_path": manifest,
                "switch_to": activate,
            },
        )

    def set_bridge_config(self, **kwargs: Any) -> dict[str, Any]:
        return self._req("POST", "/v1/bridge/config", kwargs)

    def bridge_turn(self, text: str, *, attach_camera: bool = False) -> dict[str, Any]:
        return self._req("POST", "/v1/bridge/turn", {"text": text, "attach_camera": attach_camera})
