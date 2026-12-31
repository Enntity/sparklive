// SPDX-License-Identifier: Apache-2.0
/**
 * @enntity/spark-live — Zero-dependency browser client & <spark-live> Web Component.
 *
 * Features:
 *   - Bidirectional WebRTC (H.264/Opus downlink + browser-AEC Opus mic uplink!)
 *   - Automatic WebSocket fallback (`/ws/stream`) when WebRTC is unavailable
 *   - Interactive `/ws/call` control channel (text turns, barge-in, transcripts, camera frames)
 *   - Drop-in `<spark-live url="http://localhost:8790" entity="mybot"></spark-live>` element
 */

// Two video frames plus a small Web Audio render margin. In a live tool call
// a 116 ms interval was followed by two packets within 14 ms. Absorb that
// burst once at onset so adjacent speech samples stay on the same timeline.
const PAIRED_AUDIO_LEAD_S = 2 / 25 + 0.008;
const PAIR_SAMPLES = 44100 / 25;

export class SparkLiveClient extends EventTarget {
  constructor({ url = "", entity = "", mic = false, camera = false, pairedAhead = true, autoGainControl = true, canvas = null, audioContext = null, micStream = null } = {}) {
    super();
    this.canvas = canvas; // an EntityCanvas, see canvas.js
    this.url = String(url || globalThis.location?.origin || "http://127.0.0.1:8790").replace(/\/+$/, "");
    this.entity = String(entity || "").trim();
    this.pairedAhead = Boolean(pairedAhead);
    this.autoGainControl = Boolean(autoGainControl);
    this.micEnabled = Boolean(mic);
    this.cameraEnabled = Boolean(camera);
    this._sharedAudioCtx = audioContext || null;
    this._externalMicStream = micStream || null;
    this.pc = null;
    this.dc = null;
    this.callWs = null;
    this.streamWs = null;
    this.transport = "webrtc";
    this.mediaStream = null;
    this.localMicStream = null;
    this.localCamStream = null;
    this._camTimer = null;
    this._camCanvas = null;
    this._camVideo = null;
    this._camVideoOwned = false;
    this._prevLuma = null;
    this._videoEl = null;
    this._iceWatchdog = null;
    this._callWsReconnectTimer = null;
    this._disconnected = false;
    this._wsCanvas = null;
    this._wsCtx = null;
    this._wsDecoding = false;
    this._wsGotFirstFrame = false;
    this._wsFrameQueue = [];
    this._wsPumpRaf = 0;
    this._wsDecodeSeq = 0;
    this._wsMediaEpoch = 0;
    this._wsLastVideoPlayAt = 0;
    this._wsPaintedSeq = -1;
    this._wsDropSpeakingUntilIdle = false;
    this._wsDropGuardUntil = 0;
    this._audioCtx = null;
    this._audioGain = null;
    this._audioSources = new Set();
    this._nextAudioTime = 0;
    this._voiceSent = []; // [block, when it plays] of each pair whose voice came before its picture
    this._voiceLevel = 1;
    this._wsAudioLead = PAIRED_AUDIO_LEAD_S;
    this._volSyncHandler = null;
    this._micCtx = null;
    this._micSource = null;
    this._micNode = null;
    this._micZeroGain = null;
    this._micPhase = 0;
    this._micPrevSample = 0;
    this._lastCamSentAt = 0;
    this._resumeAudioHandler = null;
    this.connected = false;
  }

  _wsUrl(path) {
    return this.url.replace(/^http/i, "ws") + path;
  }

  _emit(type, detail = {}) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  async health() {
    const r = await fetch(`${this.url}/health`);
    return r.json();
  }

  async connect(videoEl = null, { mic = this.micEnabled, camera = this.cameraEnabled } = {}) {
    await this.disconnect();
    this._disconnected = false;
    this._videoEl = videoEl;
    this.micEnabled = Boolean(mic);
    this.cameraEnabled = Boolean(camera);
    this.transport = "webrtc";

    // 1. Put the avatar on stage, then open the interactive `/ws/call` control & event channel.
    //    An open call belongs to the avatar on stage and refuses another one.
    if (this.entity) {
      await this.switchEntity(this.entity).catch(() => {});
      if (this._disconnected) return;
    }
    this._openCallWs();

    // 2. Acquire microphone once (shared by WebRTC uplink OR WebSocket PCM fallback)
    if (this._externalMicStream) {
      this.localMicStream = this._externalMicStream;
      this.micEnabled = true;
      this._emit("microphone");
    } else if (this.micEnabled && navigator.mediaDevices?.getUserMedia) {
      this.localMicStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: this.autoGainControl,
          channelCount: 1,
        },
        video: false,
      });
      this._emit("microphone"); // before anything is sent from it
    }

    // 3. Establish bidirectional WebRTC connection (gives native browser AEC when mic=true!),
    //    with automatic fallback to paired `/ws/stream?paired=1` + `/ws/call` PCM when NAT/proxy
    //    blocks WebRTC UDP (e.g., remote browser -> Tailscale HTTPS -> WSL2 NAT).
    let webrtcSignalled = false;
    try {
      const pc = new RTCPeerConnection({ iceServers: [] });
      this.pc = pc;
      this.mediaStream = new MediaStream();
      if (videoEl) {
        videoEl.srcObject = this.mediaStream;
        videoEl.playsInline = true;
        videoEl.autoplay = true;
      }

      pc.ontrack = (ev) => {
        if (this.pc !== pc) return;
        if (ev.streams && ev.streams[0]) {
          ev.streams[0].getTracks().forEach((t) => {
            if (!this.mediaStream.getTracks().some((x) => x.id === t.id)) {
              this.mediaStream.addTrack(t);
            }
          });
        } else if (ev.track) {
          this.mediaStream.addTrack(ev.track);
        }
        if (videoEl) {
          videoEl.play?.().catch(() => {});
        }
        this._emit("track", { kind: ev.track?.kind });
      };

      const checkState = () => {
        if (this.pc !== pc || this._disconnected) return;
        const st = pc.connectionState;
        const ice = pc.iceConnectionState;
        if (st === "connected" || ice === "connected" || ice === "completed") {
          if (this._iceWatchdog) {
            clearTimeout(this._iceWatchdog);
            this._iceWatchdog = null;
          }
          this.connected = true;
          this.transport = "webrtc";
          if (this._sessionOwnerUplink) this._startWsMicUplink();
          this._emit("state", { state: "connected", transport: "webrtc" });
          return;
        }
        if (st === "failed" || ice === "failed") {
          void this._startWsMediaFallback(videoEl);
          return;
        }
        this.connected = st === "connected";
        this._emit("state", { state: st, transport: "webrtc" });
      };
      pc.onconnectionstatechange = checkState;
      pc.oniceconnectionstatechange = checkState;

      const dc = pc.createDataChannel("director");
      this.dc = dc;
      dc.onmessage = (ev) => this._hearTelemetry(ev.data);

      pc.addTransceiver("video", { direction: "recvonly" });
      const micTrack = this.localMicStream?.getAudioTracks()[0] || null;
      if (micTrack) {
        pc.addTrack(micTrack, this.localMicStream);
      } else {
        pc.addTransceiver("audio", { direction: "recvonly" });
      }

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      const res = await fetch(`${this.url}/offer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
      });
      if (!res.ok) {
        throw new Error(`WebRTC /offer failed (HTTP ${res.status})`);
      }
      const ans = await res.json();
      await pc.setRemoteDescription(ans);
      webrtcSignalled = true;

      // If WebRTC ICE cannot pierce NAT/proxy within 1.2s (LAN/localhost connects in <80 ms),
      // switch cleanly to paired WebSocket A/V without making remote callers wait 2.5s!
      this._iceWatchdog = setTimeout(() => {
        this._iceWatchdog = null;
        if (
          !this._disconnected &&
          this.pc === pc &&
          pc.connectionState !== "connected" &&
          pc.iceConnectionState !== "connected" &&
          pc.iceConnectionState !== "completed"
        ) {
          void this._startWsMediaFallback(videoEl);
        }
      }, 1200);
    } catch {
      webrtcSignalled = false;
    }

    if (!webrtcSignalled && !this._disconnected) {
      await this._startWsMediaFallback(videoEl);
    }

    if (this.cameraEnabled) {
      await this.startCamera().catch((err) => this._emit("error", { error: String(err) }));
    }
    this.connected = true;
    this._emit("connected", {
      entity: this.entity,
      mic: this.micEnabled,
      camera: this.cameraEnabled,
      transport: this.transport,
    });
  }

  _clearWsVideoQueue() {
    this._wsMediaEpoch += 1;
    if (this._wsFrameQueue && this._wsFrameQueue.length) {
      for (const item of this._wsFrameQueue) {
        try { item.bmp?.close?.(); } catch {}
      }
      this._wsFrameQueue.length = 0;
    }
    this._wsLastVideoPlayAt = 0;
    this._wsPaintedSeq = -1;
  }

  _flushWsAudio({ dropStaleSpeaking = false } = {}) {
    for (const src of this._audioSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore already stopped source
      }
    }
    this._audioSources.clear();
    this._voiceSent = [];
    // The gateway goes on from the last picture it sent. Without the few on
    // hand she would stand still and then jump. Only a long queue is dropped.
    if (this._wsLastVideoPlayAt > this._wsNow() + .5) this._clearWsVideoQueue();
    if (this._audioCtx) {
      this._nextAudioTime = 0;
    }
    if (dropStaleSpeaking) {
      this._wsSpeechActive = false;
      this._playoutSerial = (this._playoutSerial || 0) + 1;
      this._wsDropSpeakingUntilIdle = true;
      this._wsDropGuardUntil = performance.now() + 400;
    }
  }

  _hearTelemetry(text) {
    try {
      const message = JSON.parse(text);
      if (message.type === "telemetry") this._emit("telemetry", message);
      if (message.type === "stream.level") {
        this._voiceLevel = message.level;
        this._syncGain();
      }
    } catch {
      // not JSON
    }
  }

  _wsNow() {
    return this._audioCtx?.state === "running" ? this._audioCtx.currentTime : performance.now() / 1000;
  }

  _reportPlayout(ctx, at, received, serial) {
    // Match the output device clock, not the time the source was scheduled.
    if (!ctx.getOutputTimestamp || this._audioCtx !== ctx || ctx.state !== "running"
        || this._playoutSerial !== serial || this._wsDropSpeakingUntilIdle) return;
    const stamp = ctx.getOutputTimestamp();
    if (stamp.contextTime < at || !stamp.performanceTime) {
      if (performance.now() - received < 1500) {
        setTimeout(() => this._reportPlayout(ctx, at, received, serial), 10);
      }
      return;
    }
    const output = stamp.performanceTime - (stamp.contextTime - at) * 1000;
    if (output >= received) this._emit("audio.playout", { packetToOutputMs: Math.round(output - received) });
  }

  _schedulePairedAudio(now, duration) {
    // TCP can deliver seconds of contiguous audio in a burst after a stall.
    // Keep those samples. Only a genuinely runaway stream (>15 s) should force a clock reset.
    if (this._nextAudioTime > now + 15) {
      this._emit("audio.overflow", { queuedMs: Math.round((this._nextAudioTime - now) * 1000) });
      this._flushWsAudio();
    }
    let at = this._nextAudioTime;
    if (!at) {
      at = now + this._wsAudioLead;
    } else if (at < now + 0.012) {
      // Add headroom at the next speech onset only. Moving a still-playable
      // packet forward here cuts a hole in a word even if no PCM was lost.
      this._wsAudioLead = Math.min(0.120, this._wsAudioLead + 0.006);
      if (at < now) {
        this._emit("audio.underrun", { lateMs: (now - at) * 1000 });
        at = now + 0.004;
      }
    }
    this._nextAudioTime = at + duration;
    return at;
  }

  /** Her voice is small and a picture is not, so the voice of a block comes first. Its pairs say which it is. */
  _voiceCame(block, pcm) {
    const at = this._playPcm(pcm, true);
    for (let i = 0; i < pcm.length; i += PAIR_SAMPLES) this._voiceSent.push([block & 63, at + i / 44100]);
  }

  /** When this pair plays, if its voice is there already. */
  _voiceAt(flags) {
    if (!(flags & 2)) return undefined;
    const i = this._voiceSent.findIndex(([block]) => block === flags >> 2);
    return i < 0 ? undefined : this._voiceSent.splice(0, i + 1).at(-1)[1];
  }

  /** Softer while somebody talks over her, what is here already included. */
  _syncGain() {
    if (!this._audioGain) return;
    const muted = Boolean(this._videoEl && this._videoEl.muted);
    const vol = this._videoEl && typeof this._videoEl.volume === "number" ? this._videoEl.volume : 1.0;
    this._audioGain.gain.setTargetAtTime(muted ? 0.0 : vol * this._voiceLevel, this._audioCtx.currentTime, .013);
    return !muted && vol > 0;
  }

  _playPcm(pcm, isSpeaking) {
    const ctx = this._audioCtx;
    const audible = this._syncGain();
    const ab = ctx.createBuffer(1, pcm.length, 44100);
    const ch = ab.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768.0;
    const src = ctx.createBufferSource();
    src.buffer = ab;
    src.connect(this._audioGain);
    const playAt = this._schedulePairedAudio(ctx.currentTime, ab.duration);
    src.start(playAt);
    if (ctx.state === "running" && audible && isSpeaking && !this._wsSpeechActive) {
      this._playoutSerial = (this._playoutSerial || 0) + 1;
      this._reportPlayout(ctx, playAt, performance.now(), this._playoutSerial);
    }
    this._wsSpeechActive = isSpeaking;
    this._audioSources.add(src);
    src.onended = () => this._audioSources.delete(src);
    return playAt;
  }

  _schedulePairedIdle(now) {
    // A burst can include multiple settle frames while the last syllable
    // is still playing. Give each frame a distinct slot after that syllable.
    const prev = this._wsLastVideoPlayAt;
    if (this._nextAudioTime > now) {
      return Math.max(this._nextAudioTime, prev ? prev + .040 : now);
    }
    this._nextAudioTime = 0;
    // Use part of the existing audio lead for listening frames. Previously
    // the first delayed packet reset the clock, then the catch-up burst
    // could schedule a later pose *before* an earlier one. Keep a steady
    // cadence under jitter, leaving room for the first speaking pair.
    const target = now + PAIRED_AUDIO_LEAD_S - .016;
    if (!prev || prev > now + .5) return target;
    if (prev < now - .040) return now;
    if (prev > target) return prev;
    return Math.min(prev + .040, target);
  }

  _queuePairedFrame(frame) {
    // Bitmap decodes can complete out of order. Never rewind the face.
    if (frame.seq <= this._wsPaintedSeq) {
      frame.bmp.close?.();
      return;
    }
    const q = this._wsFrameQueue;
    let pos = q.length;
    while (pos > 0 && q[pos - 1].seq > frame.seq) pos--;
    q.splice(pos, 0, frame);
    // Bound decoded memory even when TCP catches up. Thin the densest
    // interval, keeping both the imminent mouth shape and the latest frame.
    if (q.length > 16) {
      let remove = 1;
      for (let i = 2; i < q.length - 1; i++) {
        if (q[i + 1].playAt - q[i - 1].playAt <= q[remove + 1].playAt - q[remove - 1].playAt) remove = i;
      }
      try { q.splice(remove, 1)[0].bmp.close?.(); } catch {}
    }
  }

  _startWsVideoPump(ws) {
    if (this._wsPumpRaf) return;
    const step = () => {
      if (this.streamWs !== ws || !this._wsCtx) {
        this._wsPumpRaf = 0;
        return;
      }
      const q = this._wsFrameQueue;
      if (q.length > 0) {
        const ctxRunning = Boolean(this._audioCtx && this._audioCtx.state === "running");
        const now = this._wsNow();
        // Draw the most recent frame whose AudioContext presentation timestamp has arrived
        // so video stays tightly lip-locked to the exact audio buffer playing right now!
        let drawIdx = -1;
        for (let i = 0; i < q.length; i++) {
          if (q[i].playAt <= now + 0.008) {
            drawIdx = i;
          } else if (q[i].playAt <= now + 0.5) {
            break;
          }
        }
        // Safety clamp: never let the queue stall if AudioContext is suspended or just switched clock domains
        if (drawIdx < 0 && !ctxRunning) {
          drawIdx = q.length - 1;
        }
        // Preserve every 25 fps frame through minor jitter bursts (only skip ahead if > 60 ms late)
        if (drawIdx > 0 && now - q[0].playAt < 0.060) {
          drawIdx = 0;
        }
        if (drawIdx >= 0) {
          for (let i = 0; i < drawIdx; i++) {
            try { q[i].bmp?.close?.(); } catch {}
          }
          const chosen = q[drawIdx];
          this._wsPaintedSeq = chosen.seq;
          q.splice(0, drawIdx + 1);
          try {
            // Present the decoded frame at its native size. No client scaling pass.
            const canvas = this._wsCtx.canvas;
            if (canvas && canvas.width !== chosen.bmp.width &&
                chosen.bmp.width === chosen.bmp.height && [512,1024].includes(chosen.bmp.width)) {
              canvas.width = canvas.height = chosen.bmp.width;
            }
            this._wsCtx.drawImage(chosen.bmp, 0, 0);
          } catch {}
          try { chosen.bmp?.close?.(); } catch {}
          if (!this._wsGotFirstFrame) {
            this._wsGotFirstFrame = true;
            this._emit("track", { kind: "video", transport: "ws-paired" });
            if (this._videoEl) {
              this._videoEl.play?.().catch(() => {});
            }
          }
        }
      }
      this._wsPumpRaf = globalThis.requestAnimationFrame
        ? globalThis.requestAnimationFrame(step)
        : setTimeout(step, 16);
    };
    this._wsPumpRaf = globalThis.requestAnimationFrame
      ? globalThis.requestAnimationFrame(step)
      : setTimeout(step, 16);
  }

  _stopWsVideoPump() {
    if (this._wsPumpRaf) {
      if (globalThis.cancelAnimationFrame) {
        globalThis.cancelAnimationFrame(this._wsPumpRaf);
      } else {
        clearTimeout(this._wsPumpRaf);
      }
      this._wsPumpRaf = 0;
    }
    this._clearWsVideoQueue();
  }

  async _startWsMediaFallback(videoEl = this._videoEl) {
    if (this._disconnected || this.streamWs) return;
    if (this._iceWatchdog) {
      clearTimeout(this._iceWatchdog);
      this._iceWatchdog = null;
    }
    if (this.dc) {
      try { this.dc.close(); } catch {}
      this.dc = null;
    }
    if (this.pc) {
      try { this.pc.close(); } catch {}
      this.pc = null;
    }
    this.transport = "ws-paired";

    // Canvas-backed MediaStream so `<video>` keeps native onplaying/requestVideoFrameCallback!
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 512;
    this._wsCanvas = canvas;
    this._wsCtx = canvas.getContext("2d");
    this._wsDecoding = false;
    this._wsGotFirstFrame = false;
    this._wsDecodeSeq = 0;
    this._wsDropSpeakingUntilIdle = false;
    this._wsDropGuardUntil = 0;
    this._clearWsVideoQueue();

    // Omit frameRequestRate so `captureStream()` captures EVERY canvas paint immediately without
    // Chromium/WebKit's 40 ms cap dropping every 33.3 ms 60 Hz rAF tick down to 15 fps!
    const stream = canvas.captureStream ? canvas.captureStream() : new MediaStream();
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (this._sharedAudioCtx || AudioCtx) {
      const ctx = this._sharedAudioCtx || new AudioCtx({ sampleRate: 44100 });
      const gain = ctx.createGain();
      const syncGain = () => this._syncGain();
      // Route WebAudio directly to `ctx.destination` in ws-paired mode (avoids Chrome's hidden
      // 60-120 ms `createMediaStreamDestination -> <video>` audio delay that caused A/V desync!).
      gain.connect(ctx.destination);
      this._audioCtx = ctx;
      this._audioGain = gain;
      this._nextAudioTime = 0;
      syncGain();
      if (videoEl) {
        this._volSyncHandler = syncGain;
        videoEl.addEventListener("volumechange", syncGain);
      }
      ctx.resume?.().catch(() => {});
      this._resumeAudioHandler = () => {
        if (this._audioCtx && this._audioCtx.state === "suspended") {
          this._audioCtx.resume().catch(() => {});
        }
      };
      globalThis.addEventListener?.("pointerdown", this._resumeAudioHandler);
      globalThis.addEventListener?.("keydown", this._resumeAudioHandler);
    }

    this.mediaStream = stream;
    if (videoEl) {
      videoEl.srcObject = stream;
      videoEl.playsInline = true;
      videoEl.autoplay = true;
    }

    const entQ = this.entity ? `&entity=${encodeURIComponent(this.entity)}` : "";
    const ahead = this.pairedAhead ? "&ahead=2" : "";
    const ws = new WebSocket(this._wsUrl(`/ws/stream?paired=1&pcm_rate=44100${entQ}${ahead}`));
    ws.binaryType = "arraybuffer";
    this.streamWs = ws;
    this._startWsVideoPump(ws);

    ws.onopen = () => {
      if (this.streamWs !== ws) return;
      this.connected = true;
      this._emit("state", { state: "connected", transport: "ws-paired" });
      if (this.micEnabled && this.localMicStream) {
        this._startWsMicUplink();
      }
    };

    this._wsAudioLead = PAIRED_AUDIO_LEAD_S;

    ws.onmessage = (ev) => {
      if (this.streamWs !== ws) return;
      if (this.pairedAhead && ev.data === '{"type":"stream.flush"}') {
        // The marker follows all stale media on this same socket.
        this._flushWsAudio();
        this._wsSpeechActive = false;
        this._wsDropSpeakingUntilIdle = false;
        this._playoutSerial = (this._playoutSerial || 0) + 1;
        return;
      }
      if (typeof ev.data === "string") return this._hearTelemetry(ev.data);
      const buf = ev.data;
      if (buf.byteLength < 10) return;
      const view = new DataView(buf);
      const alone = view.getUint8(0) === 0x04;
      if (!alone && view.getUint8(0) !== 0x03) return;
      const flags = view.getUint8(5);
      const isSpeaking = Boolean(flags & 1);
      const pcmLen = view.getUint32(6, true);
      if (10 + pcmLen > buf.byteLength) return;

      // After a barge-in a pair still draining from the TCP socket is only a picture.
      const cut = this._wsDropSpeakingUntilIdle && isSpeaking && performance.now() <= this._wsDropGuardUntil;
      this._wsDropSpeakingUntilIdle = cut;

      const ctx = this._audioCtx;
      if (pcmLen > 0 && ctx && ctx.state === "suspended") {
        ctx.resume?.().catch(() => {});
      }
      if (alone) {
        if (!cut && ctx && this._audioGain) this._voiceCame(view.getUint32(1, true), new Int16Array(buf, 10, pcmLen >> 1));
        return;
      }
      const now = this._wsNow();
      let playAt = now;

      if (pcmLen > 0 && !cut && ctx && this._audioGain) {
        const early = this.pairedAhead && Boolean(flags & 2);
        // When `flags & 2` is set, the gateway already delivered this block's PCM via `0x04`.
        // Never fall back to `_playPcm` (prevents double-play after barge-in) and never stamp a
        // missing block at `_nextAudioTime` via `_schedulePairedIdle` (which would freeze video).
        playAt = early
          ? (this._voiceAt(flags) ?? now)
          : this._playPcm(new Int16Array(buf, 10, pcmLen >> 1), isSpeaking);
      } else {
        this._wsSpeechActive = false;
        playAt = this._schedulePairedIdle(now);
      }
      this._wsLastVideoPlayAt = playAt;

      const jpgBytes = new Uint8Array(buf, 10 + pcmLen);
      if (jpgBytes.byteLength > 0 && this._wsCtx) {
        const mySeq = ++this._wsDecodeSeq;
        const myEpoch = this._wsMediaEpoch;
        const blob = new Blob([jpgBytes], { type: "image/jpeg" });
        createImageBitmap(blob)
          .then((bmp) => {
            if (!this._wsCtx || this.streamWs !== ws || this._wsMediaEpoch !== myEpoch) {
              bmp.close?.();
              return;
            }
            this._queuePairedFrame({ seq: mySeq, playAt, bmp });
          })
          .catch(() => {});
      }
    };

    ws.onclose = () => {
      if (this.streamWs === ws) {
        this.streamWs = null;
        this.connected = false;
        this._emit("state", { state: "disconnected", transport: "ws-paired" });
      }
    };
  }

  _startWsMicUplink() {
    if (this._micCtx || !this.localMicStream) return;
    const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!this._sharedAudioCtx && !AudioCtx) return;
    const ctx = this._sharedAudioCtx || new AudioCtx();
    this._micCtxOwned = !this._sharedAudioCtx;
    const src = ctx.createMediaStreamSource(this.localMicStream);
    const node = ctx.createScriptProcessor(512, 1, 1);
    const zero = ctx.createGain();
    zero.gain.value = 0.0;
    const inRate = ctx.sampleRate || 48000;
    const outRate = 16000;
    const ratio = inRate / outRate;
    this._micPhase = 0;
    this._micPrevSample = 0;
    node.onaudioprocess = (ev) => {
      if (!this.callWs || this.callWs.readyState !== WebSocket.OPEN) return;
      const track = this.localMicStream?.getAudioTracks()[0];
      if (!track || !track.enabled) return;
      const inp = ev.inputBuffer.getChannelData(0);
      const nIn = inp.length;
      if (nIn <= 0) return;
      // Continuous fractional phase accumulator prevents dropping samples per 10.67 ms buffer
      // (512 / 3 = 170.67 @ 48 kHz -> 16 kHz) and eliminates periodic micro-clicks into ATD/STT.
      let pos = this._micPhase;
      const maxOut = Math.ceil((nIn - pos) / ratio) + 1;
      const out = new Int16Array(maxOut);
      let written = 0;
      while (pos < nIn) {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const s0 = idx < 0 ? this._micPrevSample : inp[idx];
        const s1 = idx + 1 < nIn ? inp[idx + 1] : inp[nIn - 1];
        const v = s0 + (s1 - s0) * frac;
        out[written++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
        pos += ratio;
      }
      this._micPhase = pos - nIn;
      this._micPrevSample = inp[nIn - 1];
      if (written > 0) {
        this.callWs.send(written === out.length ? out.buffer : out.subarray(0, written).slice().buffer);
      }
    };
    src.connect(node);
    node.connect(zero);
    zero.connect(ctx.destination);
    ctx.resume?.().catch(() => {});
    this._micCtx = ctx;
    this._micSource = src;
    this._micNode = node;
    this._micZeroGain = zero;
  }

  _stopWsMicUplink() {
    try { this._micNode?.disconnect(); } catch {}
    try { this._micSource?.disconnect(); } catch {}
    try { this._micZeroGain?.disconnect(); } catch {}
    if (this._micCtx && this._micCtx !== this._sharedAudioCtx) {
      try { this._micCtx.close(); } catch {}
    }
    this._micNode = null;
    this._micSource = null;
    this._micZeroGain = null;
    this._micCtx = null;
  }

  _openCallWs() {
    if (this._callWsReconnectTimer) {
      clearTimeout(this._callWsReconnectTimer);
      this._callWsReconnectTimer = null;
    }
    const ws = new WebSocket(this._wsUrl("/ws/call?call_protocol=1" + (this.canvas ? "&canvas=1" : "")));
    this.callWs = ws;
    if (this.canvas) this.canvas.onstate = (state) => ws.readyState === 1 && ws.send(JSON.stringify({ type: "call.canvas", canvas: state }));
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      try {
        const msg = JSON.parse(ev.data);
        // Tool calls accept input only over the owner's socket. This also
        // binds the microphone when the return stream uses WebRTC.
        if (msg.type === "bridge.hello" && ws === this.callWs) {
          this._sessionOwnerUplink = (msg.sessionTools ?? msg.lite_tools) === true;
          if (this.connected && this.transport === "webrtc") {
            if (this._sessionOwnerUplink) this._startWsMicUplink();
            else this._stopWsMicUplink();
          }
        }
        if (msg.type === "bridge.hello" && (msg.callerNotes ?? msg.lite) && globalThis.isSecureContext &&
            new URL(ws.url).host === location.host) {
          // An origin-local capability, never in a URL, config, transcript or log.
          try {
            const slot = "sparklive.lite.profile.v1";
            let key = localStorage.getItem(slot);
            if (!/^[a-f0-9]{64}$/.test(key)) {
              const bytes = crypto.getRandomValues(new Uint8Array(32));
              key = Array.from(bytes, n => n.toString(16).padStart(2, "0")).join("");
              localStorage.setItem(slot, key);
            }
            ws.send(JSON.stringify({type:msg.callerNotes ? "call.profile" : "lite.profile", key}));
          } catch { /* Storage disabled. Keep notes in memory for this call only. */ }
        }
        if (msg.type === "call.barge_in") {
          this._flushWsAudio({ dropStaleSpeaking: true });
        } else if (msg.type === "assistant.speak_segment" && !this.pairedAhead) {
          this._wsDropSpeakingUntilIdle = false;
        }
        if (msg.type === "call.canvas") this.canvas?.take(msg.canvas);
        if (msg.type === "bridge.hello") {
          this.canvas?.clear(); // what is up now comes next
          this.callProtocol = "sessionTools" in msg;
          msg.sessionTools ??= !!msg.lite_tools;
        }
        if (["lite.job", "lite.tool", "lite.receipt"].includes(msg.type)) msg.type = msg.type.replace("lite.", "call.");
        this._emit("event", msg);
        if (msg.type) this._emit(msg.type, msg);
      } catch {
        // ignore malformed JSON
      }
    };
    let opened = false;
    ws.onopen = () => { opened = true; };
    ws.onclose = () => {
      if (this.callWs === ws) this.callWs = null;
      if (!this._disconnected && !this._callWsReconnectTimer) {
        this._callWsReconnectTimer = setTimeout(() => {
          this._callWsReconnectTimer = null;
          if (!this._disconnected && !this.callWs) this._openCallWs();
        }, opened ? 600 : 150); // refused: the call before is still hanging up
      }
    };
  }

  async startCamera({ intervalMs = 1500, width = 320, height = 240, previewEl = null } = {}) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("the camera needs https or localhost");
    }
    await this.stopCamera();
    // Desktop / Continuity / external USB webcams can reject `facingMode: "user"` with
    // OverconstrainedError, so fall back gracefully to generic video constraints.
    const constraintsList = [
      { video: { width: { ideal: width }, height: { ideal: height }, facingMode: "user" }, audio: false },
      { video: { width: { ideal: width }, height: { ideal: height } }, audio: false },
      { video: true, audio: false },
    ];
    let stream = null;
    let lastErr = null;
    for (const constraints of constraintsList) {
      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
        break;
      } catch (err) {
        lastErr = err;
        if (err?.name !== "OverconstrainedError" && err?.name !== "ConstraintNotSatisfiedError") {
          throw err;
        }
      }
    }
    if (!stream) throw lastErr || new Error("could not open camera");

    this.localCamStream = stream;
    try {
      let vid = previewEl || null;
      let ownHiddenVid = false;
      if (!vid) {
        vid = document.createElement("video");
        // Keep the capture video attached in the DOM (1x1 transparent) rather than detached or
        // `display:none`, because Safari/WebKit & some Chrome builds refuse to decode frames from
        // off-DOM/display:none video elements (yielding black 0x0 frames or play() failures).
        vid.style.cssText =
          "position:fixed;left:-9999px;top:-9999px;width:1px;height:1px;opacity:0.01;pointer-events:none;";
        document.body?.appendChild(vid);
        ownHiddenVid = true;
      }
      vid.muted = true;
      vid.playsInline = true;
      vid.autoplay = true;
      vid.srcObject = stream;
      this._camVideo = vid;
      this._camVideoOwned = ownHiddenVid;

      // Wait for metadata/first frame (bounded) and explicitly play()
      await new Promise((resolve) => {
        if (vid.readyState >= 2 && vid.videoWidth > 0) return resolve();
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          clearTimeout(t);
          vid.removeEventListener("loadeddata", finish);
          vid.removeEventListener("loadedmetadata", finish);
          resolve();
        };
        const t = setTimeout(finish, 1500);
        vid.addEventListener("loadeddata", finish, { once: true });
        vid.addEventListener("loadedmetadata", finish, { once: true });
        vid.play().catch(() => {});
      });
      await vid.play().catch(() => {});

      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      this._camCanvas = canvas;
      this._prevLuma = null;
      this._lastCamSentAt = 0;
      this.cameraEnabled = true;

      const pushFrame = (force = false) => {
        if (!this.cameraEnabled || !this.callWs || this.callWs.readyState !== WebSocket.OPEN) return;
        const vw = vid.videoWidth || 0;
        const vh = vid.videoHeight || 0;
        if (vid.readyState < 2 || vw === 0 || vh === 0) return;
        // Center-crop to preserve camera aspect ratio without squishing 16:9 webcams into 4:3
        const targetAspect = width / height;
        const srcAspect = vw / vh;
        let sx = 0, sy = 0, sw = vw, sh = vh;
        if (srcAspect > targetAspect) {
          sw = Math.round(vh * targetAspect);
          sx = Math.round((vw - sw) / 2);
        } else if (srcAspect < targetAspect) {
          sh = Math.round(vw / targetAspect);
          sy = Math.round((vh - sh) / 2);
        }
        ctx.drawImage(vid, sx, sy, sw, sh, 0, 0, width, height);
        const data = ctx.getImageData(0, 0, width, height).data;
        let sumDiff = 0;
        let count = 0;
        const luma = new Uint8Array((width * height) >> 4);
        let li = 0;
        for (let i = 0; i < data.length && li < luma.length; i += 64) {
          const y = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
          luma[li] = y;
          if (this._prevLuma) {
            sumDiff += Math.abs(y - this._prevLuma[li]);
            count += 1;
          }
          li += 1;
        }
        const motion = count > 0 ? sumDiff / (count * 255) : 0.1;
        this._prevLuma = luma;
        // Avoid uploading redundant unchanged low-motion frames faster than server vision cadence (3.5s)
        const nowMs = performance.now();
        if (!force && motion < 0.045 && this._lastCamSentAt > 0 && nowMs - this._lastCamSentAt < 3400) {
          return;
        }
        this._lastCamSentAt = nowMs;
        const jpeg = canvas.toDataURL("image/jpeg", 0.78);
        this.callWs.send(JSON.stringify({ type: "camera.frame", jpeg_b64: jpeg, motion_score: Number(motion.toFixed(4)) }));
      };

      // Send an immediate first frame as soon as the camera is live (don't wait 1.5s)
      pushFrame(true);
      this._camTimer = setInterval(() => pushFrame(false), intervalMs);
      this._emit("camera", { enabled: true });
    } catch (err) {
      // Never leak an open camera track if video setup fails!
      await this.stopCamera();
      throw err;
    }
  }

  async stopCamera() {
    const wasEnabled = this.cameraEnabled || Boolean(this.localCamStream);
    this.cameraEnabled = false;
    if (this._camTimer) {
      clearInterval(this._camTimer);
      this._camTimer = null;
    }
    if (this._camVideo) {
      try { this._camVideo.srcObject = null; } catch {}
      if (this._camVideoOwned) {
        try { this._camVideo.remove(); } catch {}
      }
      this._camVideo = null;
      this._camVideoOwned = false;
    }
    if (this.localCamStream) {
      this.localCamStream.getTracks().forEach((t) => t.stop());
      this.localCamStream = null;
    }
    this._prevLuma = null;
    this._lastCamSentAt = 0;
    if (wasEnabled && this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      try { this.callWs.send(JSON.stringify({ type: "camera.stop" })); } catch {}
    }
    this._emit("camera", { enabled: false });
  }

  async disconnect() {
    this._disconnected = true;
    this._sessionOwnerUplink = false;
    if (this._callWsReconnectTimer) {
      clearTimeout(this._callWsReconnectTimer);
      this._callWsReconnectTimer = null;
    }
    if (this._iceWatchdog) {
      clearTimeout(this._iceWatchdog);
      this._iceWatchdog = null;
    }
    await this.stopCamera();
    this._stopWsMicUplink();
    this._stopWsVideoPump();
    this._flushWsAudio();
    if (this._volSyncHandler && this._videoEl) {
      this._videoEl.removeEventListener("volumechange", this._volSyncHandler);
      this._volSyncHandler = null;
    }
    if (this._resumeAudioHandler) {
      globalThis.removeEventListener?.("pointerdown", this._resumeAudioHandler);
      globalThis.removeEventListener?.("keydown", this._resumeAudioHandler);
      this._resumeAudioHandler = null;
    }
    if (this._audioGain) {
      try { this._audioGain.disconnect(); } catch {}
      this._audioGain = null;
    }
    if (this._audioCtx) {
      if (this._audioCtx !== this._sharedAudioCtx) {
        try { await this._audioCtx.close(); } catch {}
      }
      this._audioCtx = null;
    }
    if (this.streamWs) {
      try { this.streamWs.close(); } catch {}
      this.streamWs = null;
    }
    this._wsCanvas = null;
    this._wsCtx = null;
    if (this.localMicStream) {
      if (this.localMicStream !== this._externalMicStream) {
        this.localMicStream.getTracks().forEach((t) => t.stop());
      }
      this.localMicStream = null;
    }
    if (this.dc) {
      try { this.dc.close(); } catch {}
      this.dc = null;
    }
    if (this.pc) {
      try { this.pc.close(); } catch {}
      this.pc = null;
    }
    if (this.callWs) {
      try { this.callWs.close(); } catch {}
      this.callWs = null;
    }
    this.connected = false;
    this._emit("disconnected", {});
  }

  sendText(text, { attachCamera = false, speaker = "" } = {}) {
    const clean = String(text || "").trim();
    if (!clean) return;
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({ type: "user.text", text: clean, attach_camera: attachCamera, ...(speaker ? { speaker } : {}) }));
    } else {
      void fetch(`${this.url}/v1/bridge/turn`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean, attach_camera: attachCamera, ...(speaker ? { speaker } : {}) }),
      });
    }
  }

  sendCallerTurn(payload) {
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({ type: "caller.turn", ...payload }));
      return true;
    }
    return false;
  }

  sendCallRoom(payload) {
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({ type: "call.room", ...payload }));
      return true;
    }
    return false;
  }

  sendCanvasSync(command, author = "", { replay = false } = {}) {
    if (command && this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({
        type: "call.canvas.sync",
        canvas: command,
        ...(author ? { author } : {}),
        ...(replay ? { replay: true } : {}),
      }));
      return true;
    }
    return false;
  }

  sendCameraFrame(jpegB64, source = "") {
    if (jpegB64 && this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({ type: "camera.frame", jpeg_b64: jpegB64, ...(source ? { source } : {}) }));
      return true;
    }
    return false;
  }

  async speak(text, { entity = this.entity, mood = "", voiceRegister = "" } = {}) {
    const r = await fetch(`${this.url}/v1/live/speak`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        ...(entity ? { entity } : {}),
        ...(mood ? { mood } : {}),
        ...(voiceRegister ? { voice_register: voiceRegister } : {}),
      }),
    });
    return r.json();
  }

  async direct({ mood = "", gesture = "" } = {}) {
    const payload = { source: "web-sdk", ...(mood ? { mood } : {}), ...(gesture ? { gesture } : {}) };
    if (this.dc && this.dc.readyState === "open") {
      this.dc.send(JSON.stringify({ type: "direct", ...payload }));
      return { ok: true, via: "datachannel" };
    }
    const r = await fetch(`${this.url}/v1/live/direct`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return r.json();
  }

  /** Take the call somewhere: "me" is the avatar elsewhere, "scene" anything at all, "home" back to its own room. */
  dream(show, text = "") {
    this.callWs?.send(JSON.stringify({ type: "user.dream", show, text }));
  }

  sendCallAction(action, data = {}) {
    if (!["cancel", "upload", "displayed"].includes(action)) throw new Error("Unsupported call action");
    this.callWs?.send(JSON.stringify({ ...data, type: (this.callProtocol ? "call." : "lite.") + action }));
  }

  async bargeIn() {
    this._flushWsAudio({ dropStaleSpeaking: true });
    if (this.callWs && this.callWs.readyState === WebSocket.OPEN) {
      this.callWs.send(JSON.stringify({ type: "user.barge_in" }));
      return { ok: true };
    }
    const r = await fetch(`${this.url}/v1/live/barge_in`, { method: "POST", body: "{}" });
    return r.json();
  }

  async switchEntity(entity, { mood = "warm" } = {}) {
    this.entity = String(entity || "").trim();
    for (let tries = 1; ; tries++) {
      const r = await fetch(`${this.url}/v1/live/switch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entity: this.entity, mood }),
      });
      // The call before may still be hanging up. If it is somebody else's, this gives up after a second and a half.
      if (r.status !== 409 || tries === 10) return r.json();
      await new Promise((done) => setTimeout(done, 150));
    }
  }

  async setBridgeConfig(patch) {
    const r = await fetch(`${this.url}/v1/bridge/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    return r.json();
  }
}

/**
 * Drop-in `<spark-live url="http://spark:8790" entity="mybot" autoconnect></spark-live>` Web Component.
 */
export class SparkLiveElement extends (globalThis.HTMLElement || class {}) {
  static get observedAttributes() {
    return ["url", "entity", "mic", "camera", "autoconnect"];
  }

  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this.shadowRoot.innerHTML = `
      <style>
        :host { display: block; position: relative; background: #070a10; border-radius: 14px; overflow: hidden; aspect-ratio: 1 / 1; }
        video { width: 100%; height: 100%; object-fit: cover; display: block; background: #070a10; }
        .pill {
          position: absolute; bottom: 10px; left: 10px; padding: 4px 9px; border-radius: 999px;
          background: rgba(7, 10, 16, 0.72); color: #dce7f8; font: 600 11px/1.2 -apple-system, sans-serif;
          border: 1px solid rgba(255,255,255,0.12); backdrop-filter: blur(8px);
        }
      </style>
      <video autoplay playsinline></video>
      <div class="pill">Idle</div>
    `;
    this.video = this.shadowRoot.querySelector("video");
    this.pill = this.shadowRoot.querySelector(".pill");
    this.client = null;
  }

  connectedCallback() {
    this.client = new SparkLiveClient({
      url: this.getAttribute("url") || globalThis.location?.origin || "http://127.0.0.1:8790",
      entity: this.getAttribute("entity") || "",
      mic: this.hasAttribute("mic"),
      camera: this.hasAttribute("camera"),
    });
    this.client.addEventListener("state", (ev) => {
      this.pill.textContent = ev.detail.state;
      this.dispatchEvent(new CustomEvent("state", { detail: ev.detail }));
    });
    this.client.addEventListener("event", (ev) => {
      this.dispatchEvent(new CustomEvent("avatar-event", { detail: ev.detail }));
    });
    if (this.hasAttribute("autoconnect")) {
      void this.connect();
    }
  }

  disconnectedCallback() {
    void this.client?.disconnect();
  }

  async connect(opts = {}) {
    this.pill.textContent = "Connecting…";
    await this.client.connect(this.video, opts);
    this.pill.textContent = "Live";
  }

  async disconnect() {
    await this.client?.disconnect();
    this.pill.textContent = "Disconnected";
  }

  sendText(text, opts) {
    this.client?.sendText(text, opts);
  }

  speak(text, opts) {
    return this.client?.speak(text, opts);
  }

  direct(opts) {
    return this.client?.direct(opts);
  }

  bargeIn() {
    return this.client?.bargeIn();
  }
}

if (typeof customElements !== "undefined" && !customElements.get("spark-live")) {
  customElements.define("spark-live", SparkLiveElement);
}

// Caller-owned diagnostic export. No network or storage access. Only committed
// transcripts and speech sent to the renderer, never draft text or tool payloads.
export function callReview(now = Date.now) {
  const start = now(), rows = [];
  const label = v => typeof v === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(v) ? v : undefined;
  const limit = 5000;
  let closed = false;
  return {
    observe({ type, text, source, tool, timing, job, reason }) {
      if (closed || rows.length >= limit) return;
      let data;
      switch (type) {
        case "user.transcript":
        case "assistant.speak_segment":
          if (typeof text !== "string" || !text) return;
          data = { text: text.slice(0,4096), source: label(source) };
          break;
        case "assistant.turn_end":
          data = { staged: label(timing?.stage_outcome) };
          for (const k of ["stt_ms","first_speak_ack_ms","ttft_ms"])
            if (Number.isFinite(timing?.[k])) data[k] = timing[k];
          break;
        case "call.job": data = { name: label(job?.name), stage: label(job?.stage) }; break;
        case "call.tool": data = { name: label(tool?.name), ok: tool?.ok === true }; break;
        case "call.barge_in": data = { reason: label(reason) }; break;
        case "user.speech_start":
        case "call.error": data = {}; break;
        default: return;
      }
      rows.push({ ms: now()-start, type, ...data });
    },
    finish(discard = false) {
      closed = true;
      if (discard || !rows.length) { rows.length = 0; return; }
      const started = new Date(start).toISOString();
      const file = { started, truncated: rows.length >= limit, events: rows.splice(0) };
      return { name: "SparkLive-" + started.replace(/:/g,"-") + ".json", content: JSON.stringify(file, null, 2) };
    }
  };
}
