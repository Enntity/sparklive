// SPDX-License-Identifier: Apache-2.0
// A call that has just ended needs a moment to wind down. One placed in that moment is refused, and must get through after it.
import { test } from "node:test";
import assert from "node:assert/strict";

globalThis.HTMLElement ??= class {};
const { SparkLiveClient } = await import("../sdk/web/spark-live.js");
const url = "http://localhost:8790";
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

function lines(refused) {
  const placed = [];
  globalThis.WebSocket = class {
    constructor() {
      this.readyState = placed.length < refused ? 3 : 1;
      placed.push(this);
      if (this.readyState === 3) queueMicrotask(() => this.onclose?.());
    }
    close() { this.onclose?.(); }
    send() {}
  };
  return placed;
}

test("a refused call is placed again before there is any picture, and soon", async () => {
  const placed = lines(2), client = new SparkLiveClient({ url });
  client._disconnected = client.connected = false;
  client._openCallWs();
  await wait(500);
  assert.equal(placed.length, 3);
  assert.equal(client.callWs, placed[2]);
  await client.disconnect();
  await wait(700);
  assert.equal(placed.length, 3); // whoever hung up does not call again
});

test("an avatar refused the stage by the call before is asked for again, and any other refusal is final", async () => {
  const client = new SparkLiveClient({ url });
  let asked = 0;
  const answers = (...codes) => { asked = 0; globalThis.fetch = async () => ({ status: codes[asked++], json: async () => ({ n: asked }) }); };
  answers(409, 409, 200);
  assert.deepEqual([await client.switchEntity("vela"), asked], [{ n: 3 }, 3]);
  answers(404, 200);
  assert.deepEqual([await client.switchEntity("vela"), asked], [{ n: 1 }, 1]);
  answers(...Array(50).fill(409));
  await client.switchEntity("vela"); // somebody else is on the line: it gives up
  assert.ok(asked < 12);
});
