// SPDX-License-Identifier: Apache-2.0
import { test } from "node:test";
import assert from "node:assert/strict";

globalThis.HTMLElement ??= class {};
const { SparkLiveClient } = await import("../sdk/web/spark-live.js");

test("a tight but playable packet stays adjacent at the sample boundary", () => {
  const client = new SparkLiveClient();
  const at = client._schedulePairedAudio(1, .040);
  const next = client._schedulePairedAudio(at + .038, .040);
  assert.equal(next, at + .040);
  assert.equal(client._nextAudioTime, next + .040);
});

test("a delayed packet resumes immediately without another onset cushion", () => {
  const client = new SparkLiveClient();
  const events = [];
  client.addEventListener("audio.underrun", e => events.push(e.detail.lateMs));
  client._schedulePairedAudio(2, .04);
  const now = client._nextAudioTime + .013;
  assert.ok(client._schedulePairedAudio(now, .04) - now <= .0041);
  assert.deepEqual(events.map(Math.round), [13]);
  client._audioCtx = {};
  client._flushWsAudio({ dropStaleSpeaking: true });
  assert.equal(client._nextAudioTime, 0);
  assert.equal(client._wsDropSpeakingUntilIdle, true);
});

test("six minutes of jitter stay in phase without skipping samples", () => {
  const client = new SparkLiveClient();
  let at = 0;
  for (let i = 0; i < 9000; i++) {
    const now = 50 + i * .04 + Math.sin(i * .2) * .012 + (i % 211 === 31 ? .032 : 0);
    const next = client._schedulePairedAudio(now, .04);
    if (i) assert.equal(next, at + .040);
    at = next;
  }
});

test("a 116 ms receive interval and catch-up burst keep adjacent samples", () => {
  const client = new SparkLiveClient();
  let underruns = 0;
  client.addEventListener("audio.underrun", () => underruns++);
  const first = client._schedulePairedAudio(1, .040);
  let i = 1;
  for (const delta of [40, 80, 196, 208, 209, 240, 280]) {
    const at = client._schedulePairedAudio(1 + delta / 1000, .040);
    assert.ok(Math.abs(at - (first + i++ * .040)) < 1e-9);
  }
  assert.equal(underruns, 0);
  assert.ok(first - 1 < .100);
});

test("paired audio reports device playout and ignores a cancelled onset", () => {
  const client = new SparkLiveClient();
  const events = [];
  client._emit = (name, detail) => events.push([name, detail]);
  client._playoutSerial = 4;
  const ctx = client._audioCtx = { state: "running",
    getOutputTimestamp: () => ({ contextTime: 1.01, performanceTime: 1080 }) };
  client._reportPlayout(ctx, 1, 1000, 3);
  client._reportPlayout(ctx, 1, 1000, 4);
  assert.deepEqual(events, [["audio.playout", { packetToOutputMs: 70 }]]);
});

test("a three-second catch-up burst preserves speech and keeps lip frames bounded", () => {
  const client = new SparkLiveClient();
  client._audioCtx = { state: "running", currentTime: 1 };
  const starts = [];
  let closed = 0;
  for (let i = 0; i < 96; i++) {
    const playAt = client._wsLastVideoPlayAt = client._schedulePairedAudio(1 + i * .018, .04);
    if (i) assert.equal(playAt, starts[i - 1] + .04);
    starts.push(playAt);
    client._queuePairedFrame({ seq: i, playAt, bmp: { close: () => closed++ } });
  }
  assert.equal(closed, 80);
  assert.equal(client._wsFrameQueue[0].seq, 0);
  assert.equal(client._wsFrameQueue.at(-1).seq, 95);
  client._flushWsAudio({ dropStaleSpeaking: true });
  assert.equal(closed, 96, "seconds of pictures are not played out in silence");
  assert.equal(client._nextAudioTime, 0);
  assert.equal(client._wsDropSpeakingUntilIdle, true);
});

test("a cut stops her voice at once, and the few pictures already here still play", () => {
  const client = new SparkLiveClient();
  client._audioCtx = { state: "running", currentTime: 1 };
  const stopped = [], bmp = { close: () => assert.fail("a picture was thrown away") };
  for (let seq = 0; seq < 5; seq++) {
    const playAt = client._wsLastVideoPlayAt = client._schedulePairedAudio(1, .04);
    client._audioSources.add({ stop: () => stopped.push(seq), disconnect() {} });
    client._queuePairedFrame({ seq, playAt, bmp });
  }
  const epoch = client._wsMediaEpoch, last = client._wsLastVideoPlayAt;
  client._flushWsAudio({ dropStaleSpeaking: true });
  client._flushWsAudio();
  assert.deepEqual(stopped, [0, 1, 2, 3, 4]);
  assert.equal(client._wsFrameQueue.length, 5);
  assert.equal(client._wsMediaEpoch, epoch, "a picture still being decoded is shown too");
  const next = client._schedulePairedIdle(1.2);
  assert.ok(next > last && next <= last + .04, "the next picture follows them");
});

test("an ordered cut clears early audio and leaves the pictures", async t => {
  const browser = {
    document: { createElement: () => ({ getContext: () => ({}), captureStream: () => ({}) }) },
    WebSocket: class { constructor(url) { this.url = url; } }
  };
  for (const [key, value] of Object.entries(browser)) {
    const saved = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => {
      if (saved) Object.defineProperty(globalThis, key, saved);
      else delete globalThis[key];
    });
  }
  for (const pairedAhead of [true, false]) {
    const client = new SparkLiveClient({ pairedAhead });
    client._startWsVideoPump = () => {};
    await client._startWsMediaFallback();
    const ws = client.streamWs;
    assert.equal(new URL(ws.url).searchParams.has("ahead"), pairedAhead);
    const told = [];
    client.addEventListener("telemetry", (e) => told.push(e.detail.shown_scene));
    ws.onmessage({ data: '{"type":"telemetry","shown_scene":"dream-1"}' });
    const released = [];
    client._audioCtx = {};
    client._audioSources.add({ stop: () => released.push("audio"), disconnect() {} });
    client._nextAudioTime = 1.2;
    client._wsSpeechActive = true;
    client._wsFrameQueue.push({ bmp: { close: () => released.push("video") } });
    ws.onmessage({ data: '{"type":"status"}' });
    assert.equal(client._nextAudioTime, 1.2);
    ws.onmessage({ data: '{"type":"stream.flush"}' });
    assert.deepEqual(released, pairedAhead ? ["audio"] : []);
    assert.equal(client._nextAudioTime, pairedAhead ? 0 : 1.2);
    assert.equal(client._wsSpeechActive, !pairedAhead);
    assert.deepEqual(told, ["dream-1"], "without a direct connection the page still hears where she is");
  }
});

test("the voice of a block plays on when its pictures are late, and is heard once", () => {
  const client = new SparkLiveClient();
  let underruns = 0;
  const starts = [], ctx = client._audioCtx = {
    state: "suspended", currentTime: 1, createBuffer: (_, n) => ({ duration: n / 44100, getChannelData: () => new Float32Array(n) }),
    createBufferSource: () => ({ connect() {}, start: at => starts.push(at), stop() {}, disconnect() {} })
  };
  const levels = [];
  client._audioGain = { gain: { setTargetAtTime: to => levels.push(to) } };
  client.addEventListener("audio.underrun", () => underruns++);
  const pair = block => client._voiceAt(3 | (block & 63) << 2);
  client._voiceCame(70, new Int16Array(14 * 1764));
  client._voiceCame(71, new Int16Array(15 * 1764)); // sound of the next block, before any picture of it
  assert.equal(starts[0], 1.088);
  assert.ok(Math.abs(starts[1] - (1.088 + 14 * .04)) < 1e-9, "and it joins on without a gap");
  ctx.currentTime = 1.4; // the pictures took far longer than the 88 ms in hand
  for (let i = 0; i < 12; i++) assert.ok(Math.abs(pair(70) - (1.088 + i * .04)) < 1e-9);
  assert.equal(pair(69), undefined);
  assert.ok(Math.abs(pair(71) - starts[1]) < 1e-9, "a block that was never sent, or that ends early, does not shift the next one");
  assert.equal(client._voiceAt(1), undefined, "a pair whose voice was not sent before brings its own");
  assert.equal(underruns, 0);
  client._voiceLevel = .3;
  client._syncGain();
  assert.equal(levels.at(-1), .3);
  client._flushWsAudio();
  assert.equal(pair(71), undefined, "a cut takes it back");
});

test("early pairs absorb a 240 ms pause without delaying first playout", () => {
  const client = new SparkLiveClient();
  let underruns = 0;
  client.addEventListener("audio.underrun", () => underruns++);
  const first = client._schedulePairedAudio(2, .040);
  for (let i = 1; i <= 16; i++) {
    const at = client._schedulePairedAudio(i <= 5 ? 2 : 2 + i * .04, .040);
    assert.ok(Math.abs(at - (first + i * .04)) < 1e-9);
  }
  assert.ok(Math.abs(first - 2.088) < 1e-9);
  assert.equal(underruns, 0);
});

test("settle frames occupy separate presentation ticks after queued speech", () => {
  const client = new SparkLiveClient();
  client._wsLastVideoPlayAt = 1.06;
  client._nextAudioTime = 1.10;
  for (let i = 0; i < 3; ++i) {
    const at = client._schedulePairedIdle(1 + .03 * i);
    assert.ok(Math.abs(at - (1.10 + .04 * i)) < 1e-9);
    client._wsLastVideoPlayAt = at;
  }
  assert.equal(client._nextAudioTime, 1.10);
});

test("a delayed bitmap cannot rewind an already painted transition", () => {
  const client = new SparkLiveClient();
  let closed = 0;
  const bmp = { close: () => closed++ };
  client._wsPaintedSeq = 42;
  client._queuePairedFrame({ seq: 41, playAt: 1, bmp });
  assert.equal(closed, 1);
  assert.equal(client._wsFrameQueue.length, 0);
  client._clearWsVideoQueue();
  client._queuePairedFrame({ seq: 1, playAt: 2, bmp });
  assert.equal(client._wsFrameQueue.length, 1);
});

test("idle jitter fits inside the existing speech lead without reordering poses", () => {
  const client = new SparkLiveClient();
  let last = 0;
  for (const ms of [0, 40, 145, 147, 160, 200, 487, 488, 489, 490, 491, 492, 493]) {
    const now = 1 + ms / 1000;
    const at = client._schedulePairedIdle(now);
    if (ms && ms < 487) assert.ok(Math.abs(at - last - .04) < 1e-8);
    assert.ok(at >= last && at >= now && at < now + .088);
    client._wsLastVideoPlayAt = last = at;
  }
  const onset = client._schedulePairedAudio(1.494, .04);
  assert.ok(onset > last && Math.abs(onset - 1.582) < 1e-8);
});

test("an aborted WebRTC play cannot mute its WebSocket replacement", async () => {
  const { readFileSync } = await import("node:fs");
  const { runInNewContext } = await import("node:vm");
  const page = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
  const start = page.slice(page.indexOf("async function startCall("), page.indexOf("async function endCall("));
  const noop = () => {};
  const pending = Promise.withResolvers();
  const video = {
    classList: { remove: noop }, removeAttribute: noop, muted: true,
    srcObject: {}, paused: true, play: () => pending.promise,
  };
  const startCall = runInNewContext(start + "\nstartCall", {
    S: {}, ORIGIN: "http://localhost", $: () => video, j: async () => ({}),
    drawTag: noop, go: noop, setLive: noop, setCaption: noop, setStill: noop, portraitOf: noop,
    drawDock: noop, wire: noop, canTalk: () => true, nameOf: noop, ringer: { call: async () => {} }, openMic: noop, canvas: {},
    SparkLiveClient: class extends EventTarget {
      constructor(options) { super(); assert.equal(options.autoGainControl, false); }
      async connect() { this.localMicStream = {}; }
    },
  });
  await startCall("demo");
  video.srcObject = {};
  pending.reject(new Error("old player stopped"));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(video.muted, false);
});

test("the avatar takes the stage before the call opens, which would refuse another one", async () => {
  const client = new SparkLiveClient({ entity: "ren" });
  const order = [];
  client.disconnect = async () => {};
  client.switchEntity = async () => { await null; order.push("switch"); };
  client._openCallWs = () => order.push("call");
  client._startWsMediaFallback = async () => {};
  await client.connect(null, { mic: false });
  assert.deepEqual(order, ["switch", "call"]);
});
