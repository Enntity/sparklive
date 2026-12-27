// SPDX-License-Identifier: Apache-2.0
// A call is dialed, rings and is answered. It is as quick as the line, and never keeps an avatar that is there waiting.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { mock, test } from "node:test";
import { runInNewContext } from "node:vm";

const page = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
const source = page.slice(page.indexOf("const ringer ="), page.indexOf("async function startCall("));

function setup() {
  mock.timers.reset();
  mock.timers.enable({ apis: ["setTimeout"] });
  const heard = [], told = [], body = { dataset: {} };
  const part = () => new Proxy(function () {}, { get: (_, key) => (key === "currentTime" ? 0 : part()), set: () => true, apply: part });
  class AudioContext {
    constructor() { return new Proxy(this, { get: (_, key) => (key === "currentTime" ? 0 : key === "createOscillator" ? () => (heard.push(1), part()) : part()) }); }
  }
  const element = { animate: () => ({}), querySelectorAll: () => [], firstElementChild: {} };
  const ringer = runInNewContext(source + "\nringer", {
    document: { body }, $: () => element, setLive: (kind, text) => told.push([kind, text]), motes: { start() {}, stop() {} },
    AudioContext, setTimeout, calm: false, Promise, Math,
  });
  const pass = async (ms) => { for (let at = 0; at < ms; at += 20) { mock.timers.tick(20); await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); } };
  return { ringer, body, told, heard, pass, end: () => mock.timers.reset() };
}

test("a call that is ready at once has rung once within two seconds", async () => {
  const { ringer, body, told, heard, pass, end } = setup();
  let rung = false;
  ringer.call("Mira", Promise.resolve()).then(() => { rung = true; });
  assert.equal(body.dataset.line, "dialing");
  assert.equal(told.at(-1)[1], "Calling Mira");
  await pass(1000);
  assert.equal(body.dataset.line, "ringing");
  assert.equal(told.at(-1)[1], "Ringing");
  await pass(1000);
  assert.ok(rung);
  ringer.answer();
  assert.equal(body.dataset.line, undefined);
  const sounds = heard.length;
  await pass(6000);
  assert.equal(heard.length, sounds); // it rings no more
  end();
});

test("it does not ring before there is a line", async () => {
  const { ringer, body, pass, end } = setup();
  const line = Promise.withResolvers();
  ringer.call("Mira", line.promise);
  await pass(8000);
  assert.equal(body.dataset.line, "dialing");
  line.resolve();
  await pass(1000);
  assert.equal(body.dataset.line, "ringing");
  ringer.stop();
  assert.equal(body.dataset.line, undefined);
  end();
});

test("nobody rings forever, and a call that failed says so", async () => {
  const { ringer, body, told, pass, end } = setup();
  ringer.call("Mira", Promise.resolve());
  await pass(40000);
  assert.equal(body.dataset.line, "lost");
  assert.deepEqual([...told.at(-1)], ["bad", "No answer"]);
  ringer.answer(); // it came after all
  assert.equal(body.dataset.line, undefined);
  end();
});

test("a second call silences the first", async () => {
  const { ringer, body, told, pass, end } = setup();
  ringer.call("Mira", Promise.resolve());
  await pass(300);
  ringer.stop();
  ringer.call("Ren", new Promise(() => {}));
  await pass(5000);
  assert.equal(body.dataset.line, "dialing");
  assert.equal(told.filter(([, text]) => text === "Ringing").length, 0);
  end();
});

test("the caller is not heard before the call is answered", () => {
  const start = page.slice(page.indexOf("async function startCall("), page.indexOf("async function endCall("));
  assert.match(start, /addEventListener\("microphone", openMic\)/);
  const open = runInNewContext(page.slice(page.indexOf("function openMic("), page.indexOf("async function startCall(")) + "\nopenMic", {
    document: { body: { dataset: { line: "ringing" } } }, S: globalThis.S = { mic: true },
  });
  const track = { enabled: true };
  S.client = { localMicStream: { getAudioTracks: () => [track] } };
  open();
  assert.equal(track.enabled, false);
  // one that is turned on later in the call, or back on, is open
  const button = page.slice(page.indexOf('$("bMic").addEventListener'), page.indexOf("let camBusy"));
  assert.match(button, /S\.mic = Boolean\(c\.localMicStream\);\s+openMic\(\);/);
  assert.match(button, /S\.mic = !S\.mic; openMic\(\);/);
});
