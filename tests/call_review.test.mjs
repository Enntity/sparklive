// SPDX-License-Identifier: Apache-2.0
import { test } from "node:test";
import assert from "node:assert/strict";
globalThis.HTMLElement ??= class {};
const { callReview } = await import("../sdk/web/spark-live.js");

test("local review restricts fields and keeps draft, tool and error content out", () => {
  const r = callReview();
  r.observe({type:"assistant.text_delta", text:"SECRET"});
  r.observe({type:"user.transcript", text:"Test", delivery_hint:"SECRET"});
  r.observe({type:"assistant.speak_segment", text:"Sure", source:"q4-tone"});
  r.observe({type:"call.job", job:{name:"chart", stage:"done", message:"SECRET", artifacts:["SECRET"]}});
  r.observe({type:"call.tool", tool:{name:"chart", ok:true, arguments:"SECRET"}});
  r.observe({type:"call.error", error:"SECRET"});
  r.observe({type:"assistant.turn_end", text:"SECRET", timing:{first_speak_ack_ms:75}});
  const {content} = r.finish();
  assert.doesNotMatch(content,/SECRET/);
  const rows = JSON.parse(content).events;
  assert.equal(rows.length,6);
  assert.equal(rows.at(-1).first_speak_ack_ms,75);
  assert.equal(r.finish(),undefined);
});
test("discard closes the recording", () => {
  const r = callReview();
  r.observe({type:"user.transcript", text:"Test"});
  r.finish(true);
  r.observe({type:"user.transcript", text:"Test"});
  assert.equal(r.finish(), undefined);
});
