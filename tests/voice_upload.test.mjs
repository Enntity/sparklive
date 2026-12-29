// SPDX-License-Identifier: Apache-2.0
// Any audio file with somebody speaking becomes a voice to pick, as a recording does.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";

const page = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
const source = page.slice(page.indexOf("const REC_MAX_S"), page.indexOf("async function recordStart()"))
  + page.slice(page.indexOf("function ownVoice("), page.indexOf('$("voiceFile")'));
const rate = 8000;
const sound = (seconds, level = 0.4) => new Float32Array(seconds * rate).map((_, i) => level * Math.sin(i / 3));
const join = (...parts) => Float32Array.from(parts.flatMap((p) => [...p]));

function setup(channels, broken = false) {
  const told = [], S = { scene: "voice", draft: { voices: [{ label: "Warm 1" }], voice: 0 } };
  class OfflineAudioContext {
    async decodeAudioData() {
      if (broken) throw new Error("no");
      return { length: channels[0].length, sampleRate: rate, numberOfChannels: channels.length, getChannelData: (c) => channels[c] };
    }
  }
  const api = runInNewContext(source + "\n({ voicePart, useVoiceFile })", {
    S, OfflineAudioContext, peaks: () => [], renderVoice() {}, stopVoice() {}, toast: (t) => told.push(t),
    btoa, Float32Array, Uint8Array, ArrayBuffer, DataView, String, Math,
  });
  return { ...api, S, told, use: (name = "Ann reads.mp3", size = 9) => api.useVoiceFile({ name, size, arrayBuffer: async () => new ArrayBuffer(size) }) };
}
const seconds = (wav) => (Buffer.from(wav, "base64").length - 44) / 2 / rate;

test("a file is the voice that is picked, named after itself, both its channels heard", async () => {
  const { S, told, use } = setup([sound(8), sound(8, 0)]);
  await use();
  assert.deepEqual(told, []);
  assert.equal(S.draft.voice, 0);
  assert.equal(S.draft.voices.length, 2);
  const { own, label, text, codes, wav } = S.draft.voices[0];
  assert.deepEqual([own, label, text, codes], [true, "Ann reads", "", null]);
  assert.equal(seconds(wav), 8);
  await use("Ben.wav");  // another one takes its place
  assert.deepEqual(Array.from(S.draft.voices, (v) => v.label), ["Ben", "Warm 1"]);
});

test("a long file starts where it sounds and ends in a pause", () => {
  const { voicePart } = setup([sound(1)]);
  const part = voicePart(join(sound(3, 0), sound(14), sound(1, 0), sound(60)), rate);
  assert.ok(part.length > 14 * rate && part.length < 15.3 * rate, String(part.length / rate));
  assert.ok(voicePart(sound(90), rate).length <= 25.1 * rate);
});

test("what cannot be a voice says why and changes nothing", async () => {
  for (const [channels, broken, size, why] of [[[sound(2)], false, 9, /short/], [[sound(8)], true, 9, /cannot read/], [[sound(8)], false, 3e8, /too large/]]) {
    const { S, told, use, useVoiceFile } = setup(channels, broken);
    await (size > 1e8 ? useVoiceFile({ name: "a.wav", size, arrayBuffer: async () => new ArrayBuffer(1) }) : use());
    assert.match(told[0], why);
    assert.equal(S.draft.voices.length, 1);
  }
});
