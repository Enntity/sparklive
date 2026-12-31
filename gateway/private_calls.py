# SPDX-License-Identifier: Apache-2.0
"""Opt-in private native calls. One renderer, one viewer and one pack at a time.

They can have a gateway of their own, or a second port on the one that serves the page. Both ports share
one stage: whoever is on it keeps it, and the page finds its own avatar there again after a private call.
"""
import hmac
import json
from pathlib import Path

from aiohttp import web

from bridge.call_contract import PRIVATE_CALL
from .session_auth import AUTH_CTX_KEY, REQ_MANAGER_KEY, AuthContext, sanitize_slug


def _keys(pairs):
    keys = {}
    for slug, key in pairs:
        if (not slug or sanitize_slug(slug) != slug or slug in keys or
                not isinstance(key, str) or not key.isascii() or len(key) < 32 or
                not key.isprintable() or key.strip() != key or key in keys.values()):
            raise ValueError("Invalid or duplicate private call binding")
        keys[slug] = key
    return keys


# Trusted Runtime installations only. Pack uploads, studio changes, registry
# operations and unconstrained switches are never delegated.
_MODEL = {
    "/v1/chat/completions", "/v1/chat/warm", "/v1/embeddings",
    "/v1/systemone", "/v1/score", "/v1/audio/transcriptions", "/v1/audio/speech",
    "/v1/images/generations", "/v1/images/edits",
    "/v1/videos/generations", "/v1/videos/avatar", "/v1/videos/compose",
}
_LIVE = {"/v1/live/" + route for route in (
    "direct", "gesture", "speak", "stage_speak", "commit_staged",
    "cancel_staged", "play_pcm", "barge_in", "interrupt", "mode", "perform",
    "scene", "wake", "dream", "world", "forge_gesture",
    "overlay", "overlay_video", "overlay/clear",
)} | {"/v1/scenes/compile"}
_SESSIONS = "/v1/live/sessions"
_STREAM = "/ws/stream"
_CALL = "/ws/call"
_PORTRAIT = "/v1/live/portrait"
_SNAPSHOT = "/v1/live/snapshot"


def read_keys(filename):
    return json.loads(Path(filename).read_text(), object_pairs_hook=_keys)


async def _named(req):
    """Every avatar a request to the page speaks of."""
    names = {*req.path.split("/"), *req.query.getall("entity", ()), *req.query.getall("slug", ())}
    if req.can_read_body and req.content_type == "application/json":
        try:
            data = await req.json()
        except ValueError:
            data = None
        if isinstance(data, dict):
            names.update(str(data.get(key) or "") for key in ("entity", "slug", "avatar"))
    return {sanitize_slug(name) for name in names}


async def _nobody():
    pass


def private_calls(manager, keys, select, *, port=0, page=None, on_stage=lambda: "", in_call=lambda: False, clear=_nobody):
    """Install instead of the standard web middleware on a private native gateway.

    With `port` only requests to that port are private; `page` is the middleware for the others, which
    know nothing of the private avatars. `on_stage` says which avatar is there, `in_call` whether anybody
    talks with it, and `clear` shows out those who only look."""
    if not manager.enabled or not isinstance(keys, dict) or not keys or any(
            manager.is_admin_token(key) for key in keys.values()):
        raise ValueError("Private calls require admin auth and distinct runtime keys")
    active = None
    pending = 0
    ready = False

    @web.middleware
    async def route(req, handler):
        nonlocal active, pending, ready
        path, method = req.path, req.method
        if port and req.transport.get_extra_info("sockname")[1] != port:
            if active is not None and (method not in ("GET", "HEAD") or path.startswith(("/v1/", "/ws/", "/api/"))):
                raise web.HTTPConflict(text="In a private call")
            if not keys.keys().isdisjoint(await _named(req)):
                raise web.HTTPNotFound()
            return await page(req, handler)
        req[REQ_MANAGER_KEY] = manager
        auth = req.headers.get("Authorization", "")
        slug = next((s for s, k in keys.items() if auth.isascii() and
                     hmac.compare_digest(auth, "Bearer " + k)), None)
        if path == "/health" and method == "GET":
            if slug and req.query.getall("entity", [slug]) == [slug]:
                return await handler(req)
            return web.json_response({"auth_enabled": True, "private_calls": True}, status=401)
        if slug is None:
            ctx, error = manager.authorize_request(req)
            if path == _CALL and method == "GET" and (own := manager.lookup_session(manager.extract_token(req))) \
                    and own.scopes >= {"stream", "stt"}:
                ctx, error = AuthContext(role="session", session=own), None
            if error is not None:
                return error
            # This listener is dedicated to native sessions, even the
            # administrative secret cannot open an unbound stream here.
            if ctx.session is None or path not in {
                _STREAM, _CALL, _PORTRAIT, "/v1/audio/transcriptions", "/v1/systemone", "/v1/score"
            }:
                raise web.HTTPForbidden()
            req[AUTH_CTX_KEY] = ctx
            slug = ctx.entity
        else:
            req[AUTH_CTX_KEY] = AuthContext(role="runtime")
            if method == "DELETE" and path.startswith(_SESSIONS + "/"):
                rec = manager.lookup_session(req.match_info.get("token", ""))
                if not rec or rec.entity != slug:
                    raise web.HTTPForbidden()
                return await handler(req)
            if method == "GET" and path in (_PORTRAIT, _SNAPSHOT):
                if req.query.getall("entity", [slug]) != [slug]:
                    raise web.HTTPForbidden()
                if path == _PORTRAIT:
                    if "entity" not in req.query:
                        raise web.HTTPForbidden()
                    return await handler(req)
                if active != slug or not ready:
                    raise web.HTTPConflict(text="No active private stream")
                pending += 1
                try:
                    return await handler(req)
                finally:
                    pending -= 1
            if method != "POST" or path not in _MODEL | _LIVE | {_SESSIONS}:
                raise web.HTTPForbidden()
            if path == _SESSIONS or (path in _LIVE and path != "/v1/live/play_pcm"):
                try:
                    data = await req.json() if req.can_read_body else {}
                except ValueError:
                    raise web.HTTPBadRequest()
                if not isinstance(data, dict) or data.get("entity", slug) != slug:
                    raise web.HTTPForbidden()
                if path == _SESSIONS:
                    return await handler(req)

        if slug not in keys or req.query.getall("entity", [slug]) != [slug]:
            raise web.HTTPForbidden()
        if path == _PORTRAIT:
            if "entity" not in req.query:
                raise web.HTTPForbidden()
            return await handler(req)
        if path in (_STREAM, _CALL):
            req[PRIVATE_CALL] = lambda: active == slug and manager.lookup_session(ctx.session.token) is not None
        if path == _STREAM:
            # Claim before the first await. Release even on a failed upgrade.
            if active is not None or pending or in_call():
                raise web.HTTPConflict(text="Renderer in use")
            active, before = slug, on_stage()
            try:
                await clear()
                if not await select(req.app, {"entity": slug}):
                    raise web.HTTPServiceUnavailable(text="Requested pack not ready")
                if manager.lookup_session(ctx.session.token) is None:
                    raise web.HTTPUnauthorized()
                ready = True
                return await handler(req)
            finally:
                ready = False
                try:
                    if before and before not in keys:
                        await select(req.app, {"entity": before})
                finally:
                    active = None

        if active is not None and active != slug:
            raise web.HTTPConflict(text="Renderer in use")
        if path in _LIVE or path == _CALL:
            if active != slug or not ready:
                raise web.HTTPConflict(text="No active private stream")
            if path == _CALL:
                return await handler(req)
            pending += 1
            try:
                return await handler(req)
            finally:
                pending -= 1
        return await handler(req)

    return route
