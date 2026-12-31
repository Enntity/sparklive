// SPDX-License-Identifier: Apache-2.0
import test from "node:test";
import assert from "node:assert/strict";

import {
  CallRoom,
  allocateSeatUrl,
  buildUploadCanvasCommand,
  detectAddressedSeat,
  formatAvatarAddress,
  parseAvatarAddress,
  probeAvatarAddress,
} from "../sdk/web/call-room.js";

test("parseAvatarAddress handles local slugs, entity@host, and explicit URLs", () => {
  const origin = "http://localhost:18860";
  assert.deepEqual(parseAvatarAddress("vela", origin), {
    entity: "vela",
    url: origin,
    local: true,
    address: "vela",
  });

  assert.deepEqual(parseAvatarAddress("mira@localhost:18970", origin), {
    entity: "mira",
    url: "http://localhost:18970",
    local: false,
    address: "mira@localhost:18970",
  });

  assert.deepEqual(parseAvatarAddress("mira@https://spark04.tail.ts.net:8790/", origin), {
    entity: "mira",
    url: "https://spark04.tail.ts.net:8790",
    local: false,
    address: "mira@spark04.tail.ts.net:8790",
  });

  assert.deepEqual(parseAvatarAddress("jinx@spark04.example.com", origin), {
    entity: "jinx",
    url: "https://spark04.example.com",
    local: false,
    address: "jinx@spark04.example.com",
  });

  assert.deepEqual(parseAvatarAddress("mira@http://localhost:18860/s/1", origin), {
    entity: "mira",
    url: "http://localhost:18860/s/1",
    local: false,
    address: "mira@localhost:18860/s/1",
  });

  assert.equal(parseAvatarAddress("   ", origin), null);
});

test("formatAvatarAddress keeps local names short and remote addresses explicit", () => {
  assert.equal(formatAvatarAddress("vela", "http://localhost:18860", "http://localhost:18860"), "vela");
  assert.equal(
    formatAvatarAddress("mira", "https://spark04.tail.ts.net:8790", "http://localhost:18860"),
    "mira@spark04.tail.ts.net:8790"
  );
});

test("probeAvatarAddress resolves remote entity and portrait", async () => {
  const mockFetch = async (url) => {
    assert.equal(url, "http://spark04:8790/health");
    return {
      ok: true,
      json: async () => ({
        ok: true,
        entity: "mira",
        available_entities: ["vela", "mira"],
        portraits: { mira: { url: "/v1/live/portrait?entity=mira&v=abc" } },
      }),
    };
  };
  const res = await probeAvatarAddress("mira@spark04:8790", "http://localhost:18860", mockFetch);
  assert.equal(res.ok, true);
  assert.equal(res.entity, "mira");
  assert.equal(res.name, "Mira");
  assert.equal(res.portraitUrl, "http://spark04:8790/v1/live/portrait?entity=mira&v=abc");
  assert.equal(res.local, false);
});

test("allocateSeatUrl prefers matching free seat and respects reserved seats", async () => {
  const mockFetch = async () => ({
    ok: true,
    json: async () => ({
      ok: true,
      seats: [
        { seat: 0, prefix: "", entity: "vela", busy: false, online: true },
        { seat: 1, prefix: "/s/1", entity: "mira", busy: false, online: true },
      ],
    }),
  });

  const sMira = await allocateSeatUrl("http://localhost:18860", "mira", new Set(), mockFetch);
  assert.deepEqual(sMira, { ok: true, seatUrl: "http://localhost:18860/s/1", seat: 1 });

  const sVela = await allocateSeatUrl("http://localhost:18860", "vela", new Set(["http://localhost:18860/s/1"]), mockFetch);
  assert.deepEqual(sVela, { ok: true, seatUrl: "http://localhost:18860", seat: 0 });

  const full = await allocateSeatUrl(
    "http://localhost:18860",
    "mai",
    new Set(["http://localhost:18860", "http://localhost:18860/s/1"]),
    mockFetch
  );
  assert.equal(full.ok, false);

  // Brief busy teardown race during 1-on-1 -> 3-way upgrade retries until the seat frees up.
  let calls = 0;
  const freeingFetch = async () => {
    calls += 1;
    return {
      ok: true,
      json: async () => ({
        ok: true,
        seats: [
          { seat: 0, prefix: "", entity: "vela", busy: calls < 3, online: true },
          { seat: 1, prefix: "/s/1", entity: "mira", busy: true, online: true },
        ],
      }),
    };
  };
  const retried = await allocateSeatUrl(
    "http://localhost:18860",
    "vela",
    new Set(["http://localhost:18860/s/1"]),
    freeingFetch,
    { waitMs: 500, pollMs: 10 }
  );
  assert.deepEqual(retried, { ok: true, seatUrl: "http://localhost:18860", seat: 0 });
  assert.equal(calls, 3);
});

test("detectAddressedSeat detects single-avatar direct address in 3-way calls", () => {
  const seats = [
    { id: "s0", entity: "vela", name: "Vela" },
    { id: "s1", entity: "mira", name: "Mira" },
  ];
  assert.equal(detectAddressedSeat("Hey Vela, what do you think?", seats)?.id, "s0");
  assert.equal(detectAddressedSeat("Mira, tell me about the ramen spot.", seats)?.id, "s1");
  assert.equal(detectAddressedSeat("Vela and Mira, what should we eat?", seats), null);
  assert.equal(detectAddressedSeat("What should we do tonight?", seats), null);
});

test("buildUploadCanvasCommand converts images, markdown, text, and PDFs for shared canvas", () => {
  const md = buildUploadCanvasCommand({
    name: "Project Plan.md",
    b64: Buffer.from("# Plan\n- Ship canvas").toString("base64"),
    mime: "text/markdown",
  });
  assert.deepEqual(md, {
    op: "show",
    id: "project-plan-md",
    kind: "markdown",
    title: "Project Plan.md",
    text: "# Plan\n- Ship canvas",
  });

  const img = buildUploadCanvasCommand({
    name: "Mockup.PNG",
    b64: "iVBORw0KGgo=",
    mime: "image/png",
  });
  assert.deepEqual(img, {
    op: "show",
    id: "mockup-png",
    kind: "image",
    title: "Mockup.PNG",
    data: "iVBORw0KGgo=",
    mime: "image/png",
  });

  const pdf = buildUploadCanvasCommand({ name: "Spec.pdf", b64: "JVBERi0xLjQ=", mime: "application/pdf" });
  assert.equal(pdf.kind, "pdf");
  assert.equal(pdf.mime, "application/pdf");
});

test("CallRoom shared canvas syncs seat updates, user uploads, and close events across seats", () => {
  const taken = [];
  const fakeCanvas = {
    state: { items: new Map(), place: "beside" },
    authors: new Map(),
    onstate: null,
    take(cmd, meta) {
      taken.push({ cmd, meta });
      if (cmd.op === "show") {
        this.state.items.set(cmd.id, { ...cmd });
        if (meta?.author) this.authors.set(cmd.id, meta.author);
      } else if (cmd.op === "hide") {
        if (cmd.id) {
          this.state.items.delete(cmd.id);
          this.authors.delete(cmd.id);
        } else {
          this.state.items.clear();
          this.authors.clear();
        }
      }
    },
    clear() {
      this.state.items.clear();
      this.authors.clear();
    },
  };

  const room = new CallRoom({ mode: "join", callerName: "Jason", canvas: fakeCanvas });
  const syncsA = [];
  const syncsB = [];
  const actionsA = [];
  const actionsB = [];
  const stateA = [];
  const seatA = {
    id: "s0",
    name: "Vela",
    sessionTools: true,
    _room: room,
    client: {
      sendCanvasSync: (cmd, author) => syncsA.push({ cmd, author }),
      sendCallAction: (op, data) => actionsA.push({ op, data }),
    },
  };
  const seatB = {
    id: "s1",
    name: "Mira",
    sessionTools: true,
    _room: room,
    client: {
      sendCanvasSync: (cmd, author) => syncsB.push({ cmd, author }),
      sendCallAction: (op, data) => actionsB.push({ op, data }),
    },
  };
  room.seats.push(seatA, seatB);
  const proxyA = room._makeSeatCanvasProxy(seatA);
  proxyA.onstate = (st) => stateA.push(st);

  // Vela shows a note -> shared canvas renders with author "Vela" and Mira receives call.canvas.sync.
  proxyA.take({ op: "show", id: "ramen", kind: "markdown", title: "Ramen List", text: "- Garlic tonkotsu" });
  assert.equal(taken.length, 1);
  assert.equal(taken[0].meta.author, "Vela");
  assert.equal(syncsA.length, 0);
  assert.equal(syncsB.length, 1);
  assert.equal(syncsB[0].author, "Vela");
  assert.equal(syncsB[0].cmd.id, "ramen");

  // UI confirms shown -> originating seat A gets the state callback.
  fakeCanvas.onstate({ id: "ramen", state: "shown" });
  assert.deepEqual(stateA, [{ id: "ramen", state: "shown" }]);

  // Jason uploads a file -> both seats receive workspace upload AND call.canvas.sync.
  const ok = room.uploadFile({ name: "notes.md", b64: Buffer.from("Hello team").toString("base64"), mime: "text/markdown" });
  assert.equal(ok, true);
  assert.equal(actionsA.length, 1);
  assert.equal(actionsB.length, 1);
  assert.equal(syncsA.at(-1).author, "Jason");
  assert.equal(syncsB.at(-1).author, "Jason");

  // Jason closes Vela's note -> Vela gets closed receipt AND Mira gets synced hide.
  fakeCanvas.onstate({ id: "ramen", state: "closed" });
  assert.deepEqual(stateA.at(-1), { id: "ramen", state: "closed" });
  assert.deepEqual(syncsB.at(-1), { cmd: { op: "hide", id: "ramen" }, author: "Jason" });
});

test("CallRoom stays silent in pure 1-seat mode, upgrades seamlessly to 2 seats, and returns to 1 seat without dropping seat 0", async () => {
  const room = new CallRoom({ mode: "join", callerName: "Jason" });
  const roomMsgsA = [];
  const roomMsgsB = [];
  let disconnectedA = 0;
  let disconnectedB = 0;
  const noopNode = { disconnect() {}, connect() {} };
  const seatA = {
    id: "s0",
    entity: "vela",
    name: "Vela",
    voiceOut: noopNode,
    meter: noopNode,
    open: false,
    client: {
      sendCallRoom: (p) => roomMsgsA.push(p),
      sendCallerTurn: () => {},
      disconnect: async () => { disconnectedA += 1; },
    },
  };
  const seatB = {
    id: "s1",
    entity: "mira",
    name: "Mira",
    voiceOut: noopNode,
    meter: noopNode,
    open: false,
    client: {
      sendCallRoom: (p) => roomMsgsB.push(p),
      sendCallerTurn: () => {},
      disconnect: async () => { disconnectedB += 1; },
    },
  };

  // Pure 1-seat call does not send call.room (preserves unscripted 1-on-1 behavior).
  room.seats.push(seatA);
  room._syncRoomContext();
  assert.equal(roomMsgsA.length, 0);
  assert.equal(room.primarySeat, seatA);

  // Adding a second participant upgrades seatA in place — both seats receive peer metadata.
  room.seats.push(seatB);
  room._syncRoomContext();
  assert.equal(roomMsgsA.length, 1);
  assert.deepEqual(roomMsgsA[0].peers, [{ name: "Mira", kind: "avatar" }]);
  assert.equal(roomMsgsB.length, 1);
  assert.deepEqual(roomMsgsB[0].peers, [{ name: "Vela", kind: "avatar" }]);

  // Removing seatB leaves seatA connected (zero disconnect) and syncs peers back to [].
  await room.removeSeat("s1");
  assert.equal(disconnectedA, 0);
  assert.equal(disconnectedB, 1);
  assert.equal(room.seats.length, 1);
  assert.equal(roomMsgsA.length, 2);
  assert.deepEqual(roomMsgsA[1].peers, []);
});
