// SPDX-License-Identifier: Apache-2.0
/**
 * Multi-participant SparkLive call room + `entity@host` addressing.
 *
 * Connects 1 or 2 (extensible to N) independent avatars — on the same multi-seat
 * SparkLive host (`/s/1`, `/s/2`) or across separate SparkLive hosts — on one shared
 * AudioContext with zero-echo audio routing, live camera sharing, `caller.turn` handoffs,
 * and seamless switching between "Join call" (3-way) and "Let them talk" (observe).
 */

import { SparkLiveClient } from "./spark-live.js";

const plain = (t) => String(t || "").replace(/\[[^\]]*\]/g, "").replace(/\s+/g, " ").trim();
const cleanSlug = (s) => String(s || "").trim().toLowerCase().replace(/[^a-z0-9_-]/g, "");

/**
 * Convert a user-uploaded file into a SparkLive Canvas `show` command so every participant
 * in a CallRoom sees it immediately on the shared workspace.
 */
export function buildUploadCanvasCommand({ name = "", b64 = "", mime = "" } = {}) {
  const cleanName = String(name || "file").trim().slice(0, 80) || "file";
  const ext = (cleanName.match(/\.([a-z0-9]+)$/i)?.[1] || "").toLowerCase();
  const id =
    cleanName
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 40) || "shared-file";
  const mimeLower = String(mime || "").toLowerCase();
  const imgMimes = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", gif: "image/gif" };
  if (imgMimes[ext] || mimeLower.startsWith("image/")) {
    const resolvedMime = imgMimes[ext] || (["image/png", "image/jpeg", "image/webp", "image/gif"].includes(mimeLower) ? mimeLower : "image/png");
    if (!b64) return null;
    return { op: "show", id, kind: "image", title: cleanName, data: b64, mime: resolvedMime };
  }
  if (ext === "pdf" || mimeLower === "application/pdf") {
    if (!b64) return null;
    return { op: "show", id, kind: "pdf", title: cleanName, data: b64, mime: "application/pdf" };
  }
  if (!b64) return null;
  let text = "";
  try {
    const raw = typeof atob === "function"
      ? Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))
      : Buffer.from(b64, "base64");
    text = new TextDecoder("utf-8", { fatal: false }).decode(raw);
  } catch {
    return null;
  }
  const clipped = text.slice(0, 60000);
  if (!clipped.trim()) return null;
  return {
    op: "show",
    id,
    kind: ext === "md" ? "markdown" : "text",
    title: cleanName,
    text: clipped,
  };
}

function normalizeHostUrl(hostPart, defaultProtocol = "http:") {
  let raw = String(hostPart || "").trim().replace(/\/+$/, "");
  if (!raw) return "";
  if (!/^https?:\/\//i.test(raw)) {
    const isLocalOrPort = /^(localhost|127\.0\.0\.1|\[::1\]|\d+\.\d+\.\d+\.\d+)(:|\/|$)/i.test(raw) || /:\d+(\/|$)/.test(raw);
    const proto = isLocalOrPort ? "http://" : (defaultProtocol === "https:" ? "https://" : "https://");
    raw = proto + raw;
  }
  const u = new URL(raw);
  const path = u.pathname.replace(/\/+$/, "");
  return `${u.origin}${path && path !== "/" ? path : ""}`;
}

/**
 * Parse a SparkLive avatar address:
 *   - "vela" -> local avatar on defaultOrigin
 *   - "mira@https://spark04.tail.ts.net:8790" -> remote avatar on explicit host
 *   - "mira@localhost:18970" -> remote avatar with normalized http:// scheme
 *   - "https://spark04.example.com" -> remote host's default/active avatar
 */
export function parseAvatarAddress(raw, defaultOrigin = globalThis.location?.origin || "http://127.0.0.1:8790") {
  const input = String(raw || "").trim();
  const baseOrigin = String(defaultOrigin || "http://127.0.0.1:8790").replace(/\/+$/, "");
  if (!input) return null;

  let entity = "";
  let url = baseOrigin;
  let local = true;

  if (/^https?:\/\//i.test(input)) {
    url = normalizeHostUrl(input);
    local = url === baseOrigin;
  } else if (input.includes("@")) {
    const at = input.indexOf("@");
    entity = cleanSlug(input.slice(0, at));
    const hostPart = input.slice(at + 1).trim();
    if (!hostPart) return null;
    const defProto = /^https:/i.test(baseOrigin) ? "https:" : "http:";
    url = normalizeHostUrl(hostPart, defProto);
    local = url === baseOrigin;
  } else if (input.includes(":") || input.includes("/") || input.includes(".")) {
    const defProto = /^https:/i.test(baseOrigin) ? "https:" : "http:";
    url = normalizeHostUrl(input, defProto);
    local = url === baseOrigin;
  } else {
    entity = cleanSlug(input);
    url = baseOrigin;
    local = true;
  }

  if (!entity && local) return null;
  const address = formatAvatarAddress(entity, url, baseOrigin);
  return { entity, url, local, address };
}

export function formatAvatarAddress(entity, url, defaultOrigin = globalThis.location?.origin || "") {
  const base = String(defaultOrigin || "").replace(/\/+$/, "");
  const cleanUrl = String(url || base).replace(/\/+$/, "");
  const slug = cleanSlug(entity);
  if (!cleanUrl || cleanUrl === base) return slug;
  const shortHost = cleanUrl.replace(/^https?:\/\//i, "");
  return slug ? `${slug}@${shortHost}` : shortHost;
}

/**
 * Probe a SparkLive address to verify reachability and resolve its entity, name, portrait, and seats.
 */
export async function probeAvatarAddress(raw, defaultOrigin = globalThis.location?.origin || "http://127.0.0.1:8790", fetchImpl = fetch) {
  const parsed = parseAvatarAddress(raw, defaultOrigin);
  if (!parsed) return { ok: false, error: "Enter an address like mira or mira@host:port." };
  try {
    const res = await fetchImpl(`${parsed.url}/health`);
    if (!res.ok) return { ok: false, error: `Host returned HTTP ${res.status}` };
    const h = await res.json();
    const available = Array.isArray(h.available_entities) ? h.available_entities.map(cleanSlug).filter(Boolean) : [];
    const active = cleanSlug(h.entity || "");
    const entity = parsed.entity || active || available[0] || "";
    if (!entity) return { ok: false, error: "No avatar is available at that address." };
    if (parsed.entity && available.length && !available.includes(entity) && active && active !== entity) {
      return { ok: false, error: `Avatar "${entity}" was not found at ${parsed.url} (available: ${available.join(", ")}).` };
    }
    const pInfo = h.portraits?.[entity];
    const portraitUrl = pInfo?.url
      ? (pInfo.url.startsWith("http") ? pInfo.url : `${parsed.url}${pInfo.url}`)
      : (entity === active && h.portrait_url
          ? (h.portrait_url.startsWith("http") ? h.portrait_url : `${parsed.url}${h.portrait_url}`)
          : `${parsed.url}/v1/live/portrait?entity=${encodeURIComponent(entity)}`);
    const name = entity.replace(/^./, (c) => c.toUpperCase());
    return {
      ok: true,
      entity,
      name,
      url: parsed.url,
      local: parsed.local,
      address: formatAvatarAddress(entity, parsed.url, defaultOrigin),
      portraitUrl,
      available,
      seats: Array.isArray(h.seats) ? h.seats : null,
    };
  } catch (err) {
    return { ok: false, error: `Could not reach ${parsed.url}: ${err?.message || err}` };
  }
}

/**
 * Pick an available seat URL on a SparkLive host (preferring a free seat already hosting `entity`).
 * Supports multi-seat gateways (`/v1/seats` -> `/s/1`, `/s/2`) and single-seat hosts transparently.
 */
export async function allocateSeatUrl(baseUrl, entity, reservedUrls = new Set(), fetchImpl = fetch, { waitMs = 0, pollMs = 150 } = {}) {
  const origin = String(baseUrl || "").replace(/\/+$/, "");
  const slug = cleanSlug(entity);
  // If the caller already gave an explicit seat path like http://host:18860/s/1, honor it directly.
  if (/\/s\/\d+$/i.test(origin)) {
    return { ok: true, seatUrl: origin, seat: Number(origin.match(/\/s\/(\d+)$/i)[1]) };
  }
  const deadline = waitMs > 0 ? Date.now() + waitMs : 0;
  let lastSeatCount = 0;
  while (true) {
    try {
      const r = await fetchImpl(`${origin}/v1/seats`);
      if (r.ok) {
        const data = await r.json();
        const seats = Array.isArray(data.seats) ? data.seats : [];
        lastSeatCount = seats.length;
        const free = seats.filter((s) => {
          const full = `${origin}${s.prefix || ""}`;
          return !s.busy && !reservedUrls.has(full);
        });
        const exact = free.find((s) => cleanSlug(s.entity) === slug);
        const chosen = exact || free.find((s) => s.online) || free[0];
        if (chosen) {
          return { ok: true, seatUrl: `${origin}${chosen.prefix || ""}`, seat: chosen.seat };
        }
        if (seats.length > 0) {
          if (deadline && Date.now() < deadline) {
            await new Promise((res) => setTimeout(res, pollMs));
            continue;
          }
          return {
            ok: false,
            error: `All ${seats.length} seat(s) on ${origin} are busy. Call an avatar on another SparkLive host or free a seat.`,
          };
        }
      }
      break;
    } catch {
      // Older single-seat gateway without /v1/seats: fall back to origin itself.
      break;
    }
  }
  if (lastSeatCount > 0) {
    return {
      ok: false,
      error: `All ${lastSeatCount} seat(s) on ${origin} are busy. Call an avatar on another SparkLive host or free a seat.`,
    };
  }
  if (reservedUrls.has(origin)) {
    return { ok: false, error: `${origin} only has one seat and it is already in this call.` };
  }
  return { ok: true, seatUrl: origin, seat: 0 };
}

/**
 * Determine if a human utterance directly names one specific avatar in the room.
 */
export function detectAddressedSeat(text, seats) {
  const clean = String(text || "").toLowerCase();
  if (!clean || seats.length < 2) return null;
  const hits = [];
  for (const s of seats) {
    const names = Array.from(new Set([s.name, s.entity].map((x) => String(x || "").trim().toLowerCase()).filter((x) => x.length >= 2)));
    for (const n of names) {
      const re = new RegExp(`\\b${n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i");
      if (re.test(clean)) {
        hits.push(s);
        break;
      }
    }
  }
  return hits.length === 1 ? hits[0] : null;
}

export class CallRoom extends EventTarget {
  constructor({ defaultOrigin = globalThis.location?.origin || "http://127.0.0.1:8790", mode = "join", topic = "", callerName = "Caller", canvas = null } = {}) {
    super();
    this.defaultOrigin = String(defaultOrigin).replace(/\/+$/, "");
    this.mode = mode === "observe" ? "observe" : "join"; // "join" = 3-way with user, "observe" = avatars talk
    this.topic = String(topic || "").trim();
    this.callerName = String(callerName || "").trim().slice(0, 48) || "Caller";
    this.canvas = canvas || null;
    this._canvasOwners = new Map(); // item id -> seat.id | "caller"
    this._seatCanvasState = new Map(); // seat.id -> SparkLiveClient onstate callback
    if (this.canvas) {
      this.canvas.onstate = (state) => this._onCanvasState(state);
    }
    this.seats = [];
    this.ctx = null;
    this._hush = null;
    this._humanMicStream = null;
    this._humanMicSource = null;
    this._humanMicGain = null;
    this._humanCamStream = null;
    this._humanCamVideo = null;
    this.micMuted = this.mode === "observe";
    this.cameraEnabled = false;
    this._meterTimer = 0;
    this._guardTimer = 0;
    this._camTimer = 0;
    this._camCanvas = null;
    this._floorSeatId = null;
    this._floorUntil = 0;
    this._observeStarted = false;
    this._hadPeers = false;
    this._closed = false;
  }

  get primarySeat() {
    return this.seats[0] || null;
  }

  _emit(type, detail = {}) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  _ensureAudio() {
    if (this.ctx) {
      if (this.ctx.state === "suspended") this.ctx.resume?.().catch(() => {});
      return this.ctx;
    }
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!AudioCtx) return null;
    const ctx = new AudioCtx({ sampleRate: 44100 });
    const hush = ctx.createConstantSource();
    hush.offset.value = 0;
    hush.start();
    const humanGain = ctx.createGain();
    humanGain.gain.value = this.mode === "join" && !this.micMuted ? 1.0 : 0.0;
    this.ctx = ctx;
    this._hush = hush;
    this._humanMicGain = humanGain;
    this._startLoops();
    return ctx;
  }

  _startLoops() {
    if (!this._meterTimer) {
      const buf = new Float32Array(2048);
      this._meterTimer = setInterval(() => {
        const now = performance.now();
        for (const s of this.seats) {
          if (!s.meter) continue;
          s.meter.getFloatTimeDomainData(buf);
          let peak = 0;
          for (let i = 0; i < buf.length; i++) {
            const v = Math.abs(buf[i]);
            if (v > peak) peak = v;
          }
          if (peak > 0.02) s.loudAt = now;
          const talking = now - (s.loudAt || 0) < 350;
          if (talking !== s.talking) {
            s.talking = talking;
            this._emit("seat.talking", { seat: s, talking });
          }
        }
      }, 60);
    }
    if (!this._guardTimer) {
      this._guardTimer = setInterval(() => {
        const now = performance.now();
        for (const s of this.seats) {
          if (!s.open) continue;
          const quiet = now - Math.max(s.loudAt || 0, s.askedAt || 0);
          const limit = s.last ? 1400 : (s.client?._wsSpeechActive ? 15000 : 6000);
          if (quiet > limit) {
            this._relayTurn(s, false);
            if (this._floorSeatId === s.id) this._floorSeatId = null;
          }
        }
      }, 50);
    }
    if (!this._camTimer) {
      this._camTimer = setInterval(() => this._sendCameraSnapshots(), 2000);
    }
  }

  _drawLabeledTile(ctx, videoEl, x, y, w, h, label) {
    ctx.drawImage(videoEl, x, y, w, h);
    const barH = 26;
    ctx.fillStyle = "rgba(6, 8, 15, 0.78)";
    ctx.fillRect(x, y + h - barH, w, barH);
    ctx.fillStyle = "#f4f6fb";
    ctx.font = "600 14px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(label || "").slice(0, 28), x + w / 2, y + h - barH / 2);
  }

  _sendCameraSnapshots() {
    if (this._closed || this.seats.length === 0) return;
    if (typeof document === "undefined") return;
    if (!this._camCanvas) {
      this._camCanvas = document.createElement("canvas");
    }
    const cv = this._camCanvas;
    const hasHumanCam = Boolean(this.cameraEnabled && this._humanCamVideo && this._humanCamVideo.readyState >= 2);
    const humanLabel = this.callerName || "Caller";
    for (const s of this.seats) {
      if (!s.client || s.client.callWs?.readyState !== WebSocket.OPEN) continue;
      const peer = this.seats.find((o) => o.id !== s.id && o.videoEl && o.videoEl.readyState >= 2);
      if (hasHumanCam && peer) {
        cv.width = 512;
        cv.height = 280;
        const g = cv.getContext("2d");
        this._drawLabeledTile(g, this._humanCamVideo, 0, 0, 255, 280, humanLabel);
        this._drawLabeledTile(g, peer.videoEl, 257, 0, 255, 280, peer.name);
        g.fillStyle = "rgba(255, 255, 255, 0.35)";
        g.fillRect(255, 0, 2, 280);
        const source = `Split camera image: LEFT tile labeled "${humanLabel}" is ${humanLabel} (the human caller); RIGHT tile labeled "${peer.name}" is ${peer.name} (the other avatar on this call).`;
        s.client.sendCameraFrame(cv.toDataURL("image/jpeg", 0.78).split(",")[1], source);
      } else if (hasHumanCam) {
        cv.width = 384;
        cv.height = 384;
        const g = cv.getContext("2d");
        this._drawLabeledTile(g, this._humanCamVideo, 0, 0, 384, 384, humanLabel);
        const source = this.seats.length > 1 ? `Camera image shows ${humanLabel} (the human caller).` : "";
        s.client.sendCameraFrame(cv.toDataURL("image/jpeg", 0.8).split(",")[1], source);
      } else if (peer) {
        cv.width = 384;
        cv.height = 384;
        const g = cv.getContext("2d");
        this._drawLabeledTile(g, peer.videoEl, 0, 0, 384, 384, peer.name);
        const source = `Camera image shows ${peer.name} (the other avatar on this call, not the human caller).`;
        s.client.sendCameraFrame(cv.toDataURL("image/jpeg", 0.8).split(",")[1], source);
      }
    }
  }

  _rewireAudio() {
    if (!this.ctx) return;
    for (const s of this.seats) {
      try { s.voiceOut.disconnect(); } catch {}
      s.voiceOut.connect(s.meter);
    }
    // Cross-connect each avatar's voice into every other avatar's ear (never self).
    for (const a of this.seats) {
      for (const b of this.seats) {
        if (a.id !== b.id) {
          a.voiceOut.connect(b.earDest);
        }
      }
    }
    // Connect human microphone gain to every seat's ear.
    if (this._humanMicGain) {
      try { this._humanMicGain.disconnect(); } catch {}
      for (const s of this.seats) {
        this._humanMicGain.connect(s.earDest);
      }
    }
  }

  _onCanvasState(state) {
    if (!state || !state.id) return;
    const owner = this._canvasOwners.get(state.id);
    if (state.state === "shown") {
      if (owner && owner !== "caller") {
        this._seatCanvasState.get(owner)?.(state);
      }
      return;
    }
    this._canvasOwners.delete(state.id);
    for (const s of this.seats) {
      if (s.id === owner) {
        this._seatCanvasState.get(s.id)?.(state);
      } else {
        s.client?.sendCanvasSync({ op: "hide", id: state.id }, this.callerName);
      }
    }
  }

  _onSeatCanvas(seat, cmd) {
    if (!cmd || typeof cmd !== "object") return;
    if (cmd.op === "hide") {
      if (cmd.id === undefined) this._canvasOwners.clear();
      else this._canvasOwners.delete(cmd.id);
    } else if (cmd.op === "show" && cmd.id) {
      this._canvasOwners.set(cmd.id, seat.id);
    }
    this.canvas?.take(cmd, { author: seat.name });
    for (const other of this.seats) {
      if (other.id !== seat.id) {
        other.client?.sendCanvasSync(cmd, seat.name);
      }
    }
    this._emit("canvas.update", { seat, command: cmd, author: seat.name });
  }

  _makeSeatCanvasProxy(seat) {
    if (!this.canvas) return null;
    return {
      set onstate(fn) {
        if (typeof fn === "function") seat._room._seatCanvasState.set(seat.id, fn);
      },
      clear() {
        // Never wipe the shared room canvas when one seat connects or reconnects.
      },
      take: (cmd) => this._onSeatCanvas(seat, cmd),
    };
  }

  _replayCanvasToSeat(seat) {
    const items = this.canvas?.state?.items;
    if (!items || !items.size) return;
    const place = this.canvas.state.place || "beside";
    for (const [id, item] of items) {
      if (this._canvasOwners.get(id) === seat.id) continue;
      const author = this.canvas.authors?.get(id) || "";
      seat.client?.sendCanvasSync({ op: "show", ...item, place }, author, { replay: true });
    }
  }

  /**
   * Share an uploaded file with every participant: sends to each seat's tool workspace when
   * `sessionTools` is enabled AND immediately puts it on the shared canvas for all seats.
   */
  uploadFile({ name, b64, mime = "" } = {}) {
    if (!name || !b64) return false;
    let uploadedWorkspace = false;
    for (const s of this.seats) {
      if (s.sessionTools) {
        s.client?.sendCallAction("upload", { name, b64 });
        uploadedWorkspace = true;
      }
    }
    const cmd = buildUploadCanvasCommand({ name, b64, mime });
    if (cmd && this.canvas) {
      this._canvasOwners.set(cmd.id, "caller");
      this.canvas.take(cmd, { author: this.callerName });
      for (const s of this.seats) {
        s.client?.sendCanvasSync(cmd, this.callerName);
      }
      this._emit("canvas.update", { seat: null, command: cmd, author: this.callerName });
    }
    return Boolean(cmd || uploadedWorkspace);
  }

  cancelJobs() {
    for (const s of this.seats) {
      if (s.sessionTools) {
        s.client?.sendCallAction("cancel", {});
      }
    }
  }

  _syncRoomContext({ startSeatId = null } = {}) {
    if (this.seats.length >= 2) this._hadPeers = true;
    // Stay in pure 1-on-1 mode until a second participant joins (so single-seat openings stay unscripted).
    // Once peers have been present, always sync back down to `peers: []` if someone leaves.
    if (this.seats.length < 2 && !this._hadPeers) return;
    const activeHolder = this.seats.find((o) => o.open);
    const floor = activeHolder
      ? { holder: activeHolder.name, state: "speaking" }
      : { holder: "", state: "open" };
    for (const s of this.seats) {
      const peers = this.seats
        .filter((o) => o.id !== s.id)
        .map((o) => ({ name: o.name, kind: "avatar" }));
      s.client?.sendCallRoom({
        peers,
        mode: this.mode,
        topic: this.topic,
        caller_name: this.callerName,
        floor,
        start: Boolean(startSeatId && s.id === startSeatId),
      });
    }
  }

  _relayTurn(seat, open, last = false, cut = false) {
    if (this.seats.length < 2) return;
    const said = plain(seat.said);
    const full = plain(seat.words || seat.said);
    if ((seat.open === open && !last && (!open || seat.last || said === seat.sent)) || (last && seat.last)) {
      return;
    }
    seat.sent = open ? said : null;
    seat.open = open;
    seat.last = last;
    if (!open) seat.whole = false;
    const payload = {
      open,
      last,
      speaker: seat.name,
      ...(cut ? { cut: true, text: null } : !open ? { cut: false, text: full } : last ? { text: full } : { text: said }),
    };
    for (const other of this.seats) {
      if (other.id !== seat.id) {
        other.client?.sendCallerTurn(payload);
      }
    }
  }

  _claimFloor(seat, { durationMs = 4500 } = {}) {
    const now = performance.now();
    this._floorSeatId = seat.id;
    this._floorUntil = now + durationMs;
    for (const other of this.seats) {
      if (other.id !== seat.id) {
        other.client?.sendCallerTurn({ open: true, last: false, speaker: seat.name });
      }
    }
  }

  async ensureHumanMic() {
    const ctx = this._ensureAudio();
    if (!ctx || !navigator.mediaDevices?.getUserMedia) return false;
    if (!this._humanMicStream) {
      this._humanMicStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
          channelCount: 1,
        },
        video: false,
      });
      this._humanMicSource = ctx.createMediaStreamSource(this._humanMicStream);
      this._humanMicSource.connect(this._humanMicGain);
    }
    return true;
  }

  async setMode(mode) {
    const next = mode === "observe" ? "observe" : "join";
    this.mode = next;
    if (next === "observe") {
      this.micMuted = true;
      if (this._humanMicGain) this._humanMicGain.gain.value = 0.0;
    } else {
      const ok = await this.ensureHumanMic().catch(() => false);
      this.micMuted = !ok;
      if (this._humanMicGain) this._humanMicGain.gain.value = ok ? 1.0 : 0.0;
    }
    this._syncRoomContext();
    this._emit("mode", { mode: this.mode, micMuted: this.micMuted });
    return !this.micMuted;
  }

  async setMicMuted(muted) {
    if (!muted) {
      const ok = await this.ensureHumanMic().catch(() => false);
      if (!ok) return false;
      this.mode = "join";
      this.micMuted = false;
      if (this._humanMicGain) this._humanMicGain.gain.value = 1.0;
    } else {
      this.micMuted = true;
      if (this._humanMicGain) this._humanMicGain.gain.value = 0.0;
    }
    this._syncRoomContext();
    this._emit("mode", { mode: this.mode, micMuted: this.micMuted });
    return !this.micMuted;
  }

  async setCamera(enabled, previewEl = null) {
    if (!enabled) {
      if (this._humanCamStream) {
        this._humanCamStream.getTracks().forEach((t) => t.stop());
        this._humanCamStream = null;
      }
      this._humanCamVideo = null;
      this.cameraEnabled = false;
      for (const s of this.seats) {
        if (s.client?.callWs?.readyState === WebSocket.OPEN) {
          try { s.client.callWs.send(JSON.stringify({ type: "camera.stop" })); } catch {}
        }
      }
      this._emit("camera", { enabled: false });
      return false;
    }
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera requires https or localhost");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    this._humanCamStream = stream;
    const vid = previewEl || document.createElement("video");
    vid.srcObject = stream;
    vid.muted = true;
    vid.playsInline = true;
    await vid.play().catch(() => {});
    this._humanCamVideo = vid;
    this.cameraEnabled = true;
    this._emit("camera", { enabled: true, stream });
    return true;
  }

  /**
   * Add a participant seat to the room (`target` = { entity, url, name, address, portraitUrl }).
   */
  async addSeat(target, videoEl, { startIfObserve = false } = {}) {
    const ctx = this._ensureAudio();
    const reserved = new Set(this.seats.map((s) => s.seatUrl));
    const alloc = await allocateSeatUrl(target.url || this.defaultOrigin, target.entity, reserved, fetch, { waitMs: 3000 });
    if (!alloc.ok) throw new Error(alloc.error);

    const earDest = ctx.createMediaStreamDestination();
    this._hush.connect(earDest);
    const voiceOut = ctx.createGain();
    const meter = ctx.createAnalyser();
    voiceOut.connect(meter);

    const seat = {
      id: `seat_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      _room: this,
      entity: cleanSlug(target.entity),
      name: target.name || cleanSlug(target.entity).replace(/^./, (c) => c.toUpperCase()),
      address: target.address || formatAvatarAddress(target.entity, target.url, this.defaultOrigin),
      baseUrl: String(target.url || this.defaultOrigin).replace(/\/+$/, ""),
      seatUrl: alloc.seatUrl,
      portraitUrl: target.portraitUrl || `${alloc.seatUrl}/v1/live/portrait?entity=${encodeURIComponent(target.entity)}`,
      videoEl,
      earDest,
      voiceOut,
      meter,
      client: null,
      sessionTools: false,
      wiredAudio: false,
      _wiredSource: null,
      _wiredTransport: "",
      talking: false,
      loudAt: 0,
      askedAt: 0,
      open: false,
      last: false,
      whole: false,
      words: "",
      said: "",
      sent: null,
      mood: "",
      state: "connecting",
    };

    const client = new SparkLiveClient({
      url: seat.seatUrl,
      entity: seat.entity,
      mic: true,
      autoGainControl: false,
      audioContext: ctx,
      micStream: earDest.stream,
      canvas: this._makeSeatCanvasProxy(seat),
    });
    seat.client = client;

    const maybeStartObserve = () => {
      if (this.mode !== "observe" || this._observeStarted || this.seats.length < 2) return;
      if (this.seats.every((s) => s.state === "connected" && s.wiredAudio && s.client?.callWs?.readyState === WebSocket.OPEN)) {
        this._observeStarted = true;
        // Brief settle so both seats' WS mic uplinks & audio pipelines are open before seat 0 speaks.
        setTimeout(() => {
          if (this._closed || this.mode !== "observe") return;
          const starter = this.seats.find((s) => s._startFirst) || this.seats[0];
          if (starter) this._syncRoomContext({ startSeatId: starter.id });
        }, 350);
      }
    };

    seat._startFirst = Boolean(startIfObserve);

    const wireVoice = (transport = "") => {
      const mode = transport || client.transport || "";
      // Re-wire whenever transport switches (e.g., WebRTC ICE timeout falling back to ws-paired)!
      if (mode === "ws-paired" || client._audioGain) {
        if (seat._wiredSource === client._audioGain && seat.wiredAudio) return;
        if (seat._wiredSource && seat._wiredSource !== client._audioGain) {
          try { seat._wiredSource.disconnect(seat.voiceOut); } catch {}
        }
        if (client._audioGain) {
          client._audioGain.connect(seat.voiceOut);
          seat._wiredSource = client._audioGain;
          seat._wiredTransport = "ws-paired";
          seat.wiredAudio = true;
          maybeStartObserve();
        }
        return;
      }
      if (mode === "webrtc" && client.mediaStream && client.mediaStream.getAudioTracks().length > 0) {
        if (seat._wiredTransport === "webrtc" && seat.wiredAudio) return;
        try {
          const src = ctx.createMediaStreamSource(client.mediaStream);
          src.connect(seat.voiceOut);
          seat._wiredSource = src;
          seat._wiredTransport = "webrtc";
          seat.wiredAudio = true;
          maybeStartObserve();
        } catch {}
      }
    };

    client.addEventListener("state", ({ detail }) => {
      seat.state = detail.state || seat.state;
      if (detail.state === "connected") {
        wireVoice(detail.transport || client.transport);
        this._syncRoomContext();
        maybeStartObserve();
      }
      this._emit("seat.state", { seat, ...detail });
    });

    client.addEventListener("track", ({ detail }) => {
      // Only wire WebRTC audio once ICE is actually connected; pre-ICE ontrack fires before WS fallback!
      if (detail?.kind === "audio" && seat.state === "connected" && client.transport === "webrtc") {
        wireVoice("webrtc");
      }
    });

    client.addEventListener("telemetry", ({ detail }) => {
      if (detail?.mood) seat.mood = detail.mood;
      this._emit("seat.telemetry", { seat, telemetry: detail });
    });

    client.addEventListener("event", ({ detail: m }) => {
      if (!m) return;
      if (m.type === "bridge.hello") {
        seat.sessionTools = Boolean(m.sessionTools);
        this._syncRoomContext();
        this._replayCanvasToSeat(seat);
        maybeStartObserve();
      }
      if (m.type === "assistant.speak_segment") {
        const now = performance.now();
        // Thin simultaneous-onset tie-breaker only: if two seats both independently chose `speak`
        // on the exact same utterance before seeing each other's floor state, yield the second cleanly.
        if (this.mode === "join" && this._floorSeatId && this._floorSeatId !== seat.id && now < this._floorUntil) {
          const holder = this.seats.find((o) => o.id === this._floorSeatId);
          if (holder && holder.open && !holder.last) {
            client.bargeIn().catch(() => {});
            return;
          }
        }
        if (this.seats.length > 1) {
          this._floorSeatId = seat.id;
          this._floorUntil = now + 1800;
        }
        seat.askedAt = now;
        if (!seat.open) {
          seat.words = "";
          seat.said = "";
        }
        if (!seat.whole) seat.words = `${seat.words} ${m.text || ""}`.trim();
        this._relayTurn(seat, true);
      }
      if (m.type === "assistant.turn_end") {
        seat.words = m.text || seat.words;
        seat.whole = true;
      }
      if (m.type === "assistant.spoken") {
        this._relayTurn(seat, false);
        if (this._floorSeatId === seat.id) this._floorSeatId = null;
      }
      if (m.type === "call.barge_in" && seat.open) {
        seat.words = "";
        seat.said = "";
        this._relayTurn(seat, false, false, true);
      }
      if (m.type === "assistant.saying") {
        const txt = plain(m.text || "");
        seat.said = `${seat.said || ""} ${m.text || ""}`;
        this._relayTurn(seat, true, Boolean(m.last));
        this._emit("seat.caption", { seat, text: txt, last: Boolean(m.last) });
      }
      this._emit("seat.event", { seat, event: m });
    });

    this.seats.push(seat);
    this._rewireAudio();
    this._emit("seat.added", { seat });

    try {
      if (videoEl) videoEl.muted = false;
      await client.connect(videoEl, { mic: true });
      if (seat.state === "connected") wireVoice(client.transport);
      if (videoEl) {
        videoEl.muted = false;
        videoEl.play?.().catch(() => {});
      }
      if (this.mode === "join" && !this.micMuted) {
        await this.ensureHumanMic().catch(() => {});
        if (this._humanMicGain) this._humanMicGain.gain.value = 1.0;
      }
      this._syncRoomContext();
      maybeStartObserve();
    } catch (err) {
      await this.removeSeat(seat.id);
      throw err;
    }

    return seat;
  }

  /**
   * Send a typed text message to everyone in the room (every participant hears it and chooses
   * via cognition whether to speak or stay quiet and listen) or directly to one selected seat.
   */
  async sendText(text, { targetSeatId = "all" } = {}) {
    const clean = String(text || "").trim();
    if (!clean || !this.seats.length) return;
    if (targetSeatId && targetSeatId !== "all") {
      const target = this.seats.find((s) => s.id === targetSeatId) || null;
      if (!target) return;
      await target.client?.bargeIn().catch(() => {});
      target.client?.sendText(clean, { attachCamera: this.cameraEnabled, speaker: this.callerName });
      this._emit("user.text", { text: clean, targetSeat: target, speaker: this.callerName });
      return;
    }
    // Deliver to every participant in the room; each mind decides `speak` vs `listen`!
    for (const seat of this.seats) {
      if (seat.open) this._relayTurn(seat, false, false, true);
      if (this._floorSeatId === seat.id) this._floorSeatId = null;
    }
    for (const seat of this.seats) {
      await seat.client?.bargeIn().catch(() => {});
      seat.client?.sendText(clean, { attachCamera: this.cameraEnabled, speaker: this.callerName });
    }
    this._emit("user.text", { text: clean, targetSeat: null, speaker: this.callerName });
  }

  async removeSeat(seatId) {
    const idx = this.seats.findIndex((s) => s.id === seatId);
    if (idx === -1) return;
    const [seat] = this.seats.splice(idx, 1);
    this._seatCanvasState.delete(seat.id);
    if (seat.open) this._relayTurn(seat, false, false, true);
    if (this._floorSeatId === seat.id) this._floorSeatId = null;
    try { seat.voiceOut.disconnect(); } catch {}
    try { seat.meter.disconnect(); } catch {}
    await seat.client?.disconnect().catch(() => {});
    if (seat.videoEl) seat.videoEl.srcObject = null;
    if (this.seats.length < 2) {
      this._observeStarted = false;
      this._floorSeatId = null;
      if (this.mode === "observe") {
        this.mode = "join";
        if (this._humanMicGain && !this.micMuted) this._humanMicGain.gain.value = 1.0;
      }
    }
    this._rewireAudio();
    this._syncRoomContext();
    this._emit("seat.removed", { seat });
  }

  async close() {
    this._closed = true;
    clearInterval(this._meterTimer);
    clearInterval(this._guardTimer);
    clearInterval(this._camTimer);
    this._meterTimer = this._guardTimer = this._camTimer = 0;
    const ids = this.seats.map((s) => s.id);
    for (const id of ids) {
      await this.removeSeat(id);
    }
    this._canvasOwners.clear();
    this._seatCanvasState.clear();
    this.canvas?.clear();
    if (this._humanMicStream) {
      this._humanMicStream.getTracks().forEach((t) => t.stop());
      this._humanMicStream = null;
    }
    if (this._humanCamStream) {
      this._humanCamStream.getTracks().forEach((t) => t.stop());
      this._humanCamStream = null;
    }
    if (this._hush) {
      try { this._hush.stop(); } catch {}
      this._hush = null;
    }
    if (this.ctx) {
      try { await this.ctx.close(); } catch {}
      this.ctx = null;
    }
    this._emit("closed", {});
  }
}
