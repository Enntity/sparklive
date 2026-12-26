# SPDX-License-Identifier: Apache-2.0
"""Scoped ephemeral session-token authentication for SparkLive Gateway.

Design:
- Optional enforcement: when ``admin_token`` (``SPARKLIVE_ADMIN_TOKEN``) is empty,
  the gateway runs in backward-compatible open mode while still supporting
  ``POST /v1/live/sessions`` so Runtimes and clients use one uniform protocol.
- When ``admin_token`` is configured:
  * Admin routes (session minting/revocation, pack sync, LLM/TTS/avatar control,
    studio/mind/bridge mutations) require the admin bearer token.
  * Client media routes (``/ws/stream``, ``/offer``, ``/v1/live/portrait``,
    ``/v1/live/state``, ``/v1/live/snapshot``, ``/v1/audio/transcriptions``,
    ``/v1/systemone``, ``/v1/score``) accept either the admin token OR a valid,
    non-expired session token carrying the required scope (``stream``, ``stt``,
    ``vision``) and matching entity binding.
"""

from __future__ import annotations

import hmac
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable
from urllib.parse import quote

from aiohttp import web

VALID_SCOPES = frozenset({"stream", "stt", "vision"})
DEFAULT_SCOPES = ("stream", "stt", "vision")
MIN_TTL_SEC = 60
MAX_TTL_SEC = 86_400
DEFAULT_TTL_SEC = 3_600

SESSION_AUTH_KEY = web.AppKey("sparklive_session_auth", object) if hasattr(web, "AppKey") else "sparklive_session_auth"
AUTH_CTX_KEY = "sparklive_auth_ctx"
REQ_MANAGER_KEY = "sparklive_req_auth"  # the private port keeps its own sessions


def sanitize_slug(raw: str) -> str:
    cleaned = "".join(ch for ch in str(raw or "").strip().lower() if ch.isalnum() or ch in ("_", "-"))
    return cleaned or "default"


@dataclass(frozen=True)
class SessionRecord:
    token: str
    entity: str
    scopes: frozenset[str]
    created_at: float
    expires_at: float
    client_label: str = ""

    def is_expired(self, now: float | None = None) -> bool:
        return (time.time() if now is None else now) >= self.expires_at

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes

    def to_public_dict(self, *, include_token: bool = False) -> dict:
        expires_iso = datetime.fromtimestamp(self.expires_at, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        remaining = max(0, int(round(self.expires_at - time.time())))
        ent_q = quote(self.entity, safe="")
        data = {
            "entity": self.entity,
            "scopes": sorted(self.scopes),
            "expires_at": expires_iso,
            "expires_in_sec": remaining,
            "urls": {
                "ws": f"/ws/stream?entity={ent_q}&pcm_rate=44100&paired=1",
                "offer": "/offer",
                "stt": "/v1/audio/transcriptions",
                "vision": "/v1/systemone",
                "portrait": f"/v1/live/portrait?entity={ent_q}",
            },
        }
        if self.client_label:
            data["client"] = self.client_label
        if include_token:
            data["token"] = self.token
        else:
            data["token_prefix"] = self.token[:10]
        return data


@dataclass(frozen=True)
class AuthContext:
    role: str  # "open" | "admin" | "session"
    session: SessionRecord | None = None

    @property
    def is_admin(self) -> bool:
        return self.role in ("open", "admin")

    @property
    def entity(self) -> str | None:
        return self.session.entity if self.session is not None else None


class SessionAuthManager:
    """In-memory admin + scoped client session token manager."""

    def __init__(self, admin_token: str = "") -> None:
        self.admin_token = str(admin_token or "").strip()
        self._sessions: dict[str, SessionRecord] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.admin_token)

    def _prune(self, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        expired = [tok for tok, rec in self._sessions.items() if rec.expires_at <= ts]
        for tok in expired:
            self._sessions.pop(tok, None)

    def mint(
        self,
        *,
        entity: str,
        scopes: Iterable[str] | None = None,
        ttl_sec: int | float = DEFAULT_TTL_SEC,
        client_label: str = "",
    ) -> SessionRecord:
        self._prune()
        slug = sanitize_slug(entity)
        raw_scopes = list(DEFAULT_SCOPES) if scopes is None else [str(s).strip().lower() for s in scopes]
        clean_scopes = frozenset(s for s in raw_scopes if s in VALID_SCOPES)
        if not clean_scopes:
            raise ValueError(f"scopes must contain at least one of {sorted(VALID_SCOPES)}")
        try:
            ttl = int(round(float(ttl_sec)))
        except (TypeError, ValueError):
            ttl = DEFAULT_TTL_SEC
        ttl = max(MIN_TTL_SEC, min(MAX_TTL_SEC, ttl))
        now = time.time()
        token = f"slk_{secrets.token_urlsafe(32)}"
        rec = SessionRecord(
            token=token,
            entity=slug,
            scopes=clean_scopes,
            created_at=now,
            expires_at=now + ttl,
            client_label=str(client_label or "").strip()[:64],
        )
        self._sessions[token] = rec
        return rec

    def revoke(self, token: str) -> bool:
        self._prune()
        return self._sessions.pop(str(token or "").strip(), None) is not None

    def list_sessions(self) -> list[dict]:
        self._prune()
        return [rec.to_public_dict(include_token=False) for rec in self._sessions.values()]

    def is_admin_token(self, token: str) -> bool:
        if not self.admin_token or not token:
            return False
        return hmac.compare_digest(token, self.admin_token)

    def lookup_session(self, token: str) -> SessionRecord | None:
        if not token:
            return None
        rec = self._sessions.get(token)
        if rec is None:
            return None
        if rec.is_expired():
            self._sessions.pop(token, None)
            return None
        return rec

    def extract_token(self, req: web.Request) -> str:
        auth_hdr = (req.headers.get("Authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            tok = auth_hdr[7:].strip()
            if tok:
                return tok
        admin_hdr = (req.headers.get("X-SparkLive-Admin-Token") or "").strip()
        if admin_hdr:
            return admin_hdr
        sess_hdr = (req.headers.get("X-SparkLive-Session-Token") or "").strip()
        if sess_hdr:
            return sess_hdr
        q_tok = (req.query.get("token") or "").strip()
        if q_tok:
            return q_tok
        return ""

    def classify_route(self, method: str, path: str) -> tuple[str, str | None]:
        """Return ``(access_level, required_scope)``.

        ``access_level`` is one of ``"public"``, ``"session"``, or ``"admin"``.
        """
        m = method.upper()
        if m == "OPTIONS":
            return ("public", None)
        if m in ("GET", "HEAD") and (
            path in ("/", "/health", "/favicon.ico")
            or path.startswith("/sdk/web/")
            or path.startswith("/studio")
        ):
            return ("public", None)

        # Client-facing media & perception routes (scoped session token OR admin token)
        if path == "/ws/stream" and m == "GET":
            return ("session", "stream")
        if path == "/offer" and m == "POST":
            return ("session", "stream")
        if path in ("/v1/live/portrait", "/v1/live/state", "/v1/live/snapshot") and m in ("GET", "HEAD"):
            return ("session", "stream")
        if path == "/v1/audio/transcriptions" and m == "POST":
            return ("session", "stt")
        if path in ("/v1/systemone", "/v1/score") and m == "POST":
            return ("session", "vision")

        # Everything else under /v1/, /api/, /ws/ is admin-gated when auth is enabled.
        if path.startswith(("/v1/", "/api/", "/ws/")):
            return ("admin", None)
        return ("public", None)

    def authorize_request(self, req: web.Request) -> tuple[AuthContext | None, web.Response | None]:
        token = self.extract_token(req)
        if not self.enabled:
            # Open mode: attach session context if a valid session token was presented so entity
            # scoping can still be inspected, otherwise treat as open.
            rec = self.lookup_session(token) if token else None
            if rec is not None:
                return (AuthContext(role="session", session=rec), None)
            return (AuthContext(role="open", session=None), None)

        access, scope = self.classify_route(req.method, req.path)
        if access == "public":
            return (AuthContext(role="open", session=None), None)

        if self.is_admin_token(token):
            return (AuthContext(role="admin", session=None), None)

        if access == "admin":
            return (
                None,
                web.json_response(
                    {"ok": False, "error": "admin_auth_required"},
                    status=401,
                    headers={"WWW-Authenticate": 'Bearer realm="sparklive-admin"'},
                ),
            )

        # access == "session"
        rec = self.lookup_session(token)
        if rec is None:
            return (
                None,
                web.json_response(
                    {"ok": False, "error": "session_auth_required"},
                    status=401,
                    headers={"WWW-Authenticate": 'Bearer realm="sparklive-session"'},
                ),
            )
        if scope and not rec.has_scope(scope):
            return (
                None,
                web.json_response(
                    {"ok": False, "error": "insufficient_scope", "required_scope": scope},
                    status=403,
                ),
            )

        # Enforce entity binding on entity-parameterized GET routes (/ws/stream, /v1/live/portrait).
        req_entity = (req.query.get("entity") or "").strip().lower()
        if req_entity and sanitize_slug(req_entity) != rec.entity:
            return (
                None,
                web.json_response(
                    {
                        "ok": False,
                        "error": "entity_scope_violation",
                        "allowed_entity": rec.entity,
                        "requested_entity": sanitize_slug(req_entity),
                    },
                    status=403,
                ),
            )
        return (AuthContext(role="session", session=rec), None)


def make_auth_middleware(manager: SessionAuthManager):
    @web.middleware
    async def session_auth_middleware(req: web.Request, handler):
        ctx, err_resp = manager.authorize_request(req)
        if err_resp is not None:
            err_resp.headers.setdefault("Access-Control-Allow-Origin", "*")
            return err_resp
        req[AUTH_CTX_KEY] = ctx
        return await handler(req)

    return session_auth_middleware


def mount_session_auth_routes(app: web.Application, manager: SessionAuthManager) -> None:
    app[SESSION_AUTH_KEY] = manager

    async def create_session(req: web.Request) -> web.Response:
        try:
            body = await req.json() if req.body_exists else {}
            if not isinstance(body, dict):
                body = {}
        except Exception:
            return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
        entity = str(body.get("entity") or "").strip()
        if not entity:
            return web.json_response({"ok": False, "error": "entity is required"}, status=400)
        scopes = body.get("scopes")
        if scopes is not None and not isinstance(scopes, list):
            return web.json_response({"ok": False, "error": "scopes must be an array"}, status=400)
        ttl_sec = body.get("ttl_sec", DEFAULT_TTL_SEC)
        client_label = str(body.get("client") or "").strip()
        try:
            rec = req.get(REQ_MANAGER_KEY, manager).mint(entity=entity, scopes=scopes, ttl_sec=ttl_sec, client_label=client_label)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        return web.json_response({"ok": True, **rec.to_public_dict(include_token=True)})

    async def list_sessions(req: web.Request) -> web.Response:
        mine = req.get(REQ_MANAGER_KEY, manager)
        return web.json_response({"ok": True, "auth_enabled": mine.enabled, "sessions": mine.list_sessions()})

    async def delete_session(req: web.Request) -> web.Response:
        tok = req.match_info.get("token", "").strip()
        revoked = req.get(REQ_MANAGER_KEY, manager).revoke(tok)
        return web.json_response({"ok": True, "revoked": revoked})

    app.router.add_post("/v1/live/sessions", create_session)
    app.router.add_get("/v1/live/sessions", list_sessions)
    app.router.add_delete("/v1/live/sessions/{token}", delete_session)
