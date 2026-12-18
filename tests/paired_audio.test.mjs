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
    const playAt = client._schedulePairedAudio(1 + i * .018, .04);
    if (i) assert.equal(playAt, starts[i - 1] + .04);
    starts.push(playAt);
    client._queuePairedFrame({ seq: i, playAt, bmp: { close: () => closed++ } });
  }
  assert.equal(closed, 80);
  assert.equal(client._wsFrameQueue[0].seq, 0);
  assert.equal(client._wsFrameQueue.at(-1).seq, 95);
  client._flushWsAudio({ dropStaleSpeaking: true });
  assert.equal(closed, 96);
  assert.equal(client._nextAudioTime, 0);
  assert.equal(client._wsDropSpeakingUntilIdle, true);
});
