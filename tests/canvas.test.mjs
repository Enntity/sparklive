// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { address, apply, findChangedChildIndex, follows, markdown, nothing, sealed } from "../sdk/web/canvas.js";

const { cases } = JSON.parse(readFileSync(new URL("canvas-cases.json", import.meta.url)));

for (const { name, up = [], command, ok, items, place } of cases) if (ok) test("the page keeps up: " + name, () => {
  const state = nothing(), inPicture = new Set();
  // As the bridge passes them on: what goes into her picture leaves the page, and comes back whole.
  for (const one of [...up, command]) {
    if (one.place === "video" || (one.place === undefined && inPicture.has(one.id))) {
      inPicture.add(one.id);
      apply(state, { op: "hide", id: one.id });
    } else if (one.op === "show" && inPicture.delete(one.id)) apply(state, { op: "show", ...items.find((x) => x.id === one.id), place: one.place });
    else apply(state, one);
  }
  assert.deepEqual([...state.items.values()], items);
  assert.equal(state.place, place);
});

test("a text that grows is followed to its end, also the first time it no longer fits", () => {
  const fits = { clientHeight: 300, scrollHeight: 300 }, longer = { clientHeight: 300, scrollHeight: 900 };
  assert.ok(follows(fits, 0, true));
  assert.ok(follows(longer, 600, false));
  assert.ok(!follows(longer, 200, true)); // they are reading further up
  assert.ok(!follows(fits, 0, false)); // a table being written is read from its top
  assert.equal(findChangedChildIndex(["a", "b"], ["a", "b", "c"]), 2);
  assert.equal(findChangedChildIndex(["a", "b", "c"], ["a", "B", "c"]), 1);
  assert.equal(findChangedChildIndex(["a", "b"], ["a", "b"]), -1);
});

const words = (tree) => (typeof tree === "string" ? tree : tree.slice(2).map(words).join(""));
const all = (tree, tag) => (typeof tree === "string" ? [] : [...(tree[0] === tag ? [tree] : []), ...tree.slice(2).flatMap((t) => all(t, tag))]);
const page = (text) => ["div", {}, ...markdown(text)];

test("Markdown an entity writes becomes a page", () => {
  assert.deepEqual(markdown("# Saturday\n\nWe go **out**, and *walk*.\n- Pancakes\n- The `lake`\n  1. Swim\n  2. Nap\n"), [
    ["h1", {}, "Saturday"],
    ["p", {}, "We go ", ["strong", {}, "out"], ", and ", ["em", {}, "walk"], "."],
    ["ul", {}, ["li", {}, "Pancakes"], ["li", {}, "The ", ["code", {}, "lake"], ["ol", {}, ["li", {}, "Swim"], ["li", {}, "Nap"]]]]]);
  assert.deepEqual(markdown("| A | B |\n|---|--:|\n| 1 | 2 \\| 3 |"), [["table", {},
    ["thead", {}, ["tr", {}, ["th", {}, "A"], ["th", { align: "right" }, "B"]]],
    ["tbody", {}, ["tr", {}, ["td", {}, "1"], ["td", { align: "right" }, "2 | 3"]]]]]);
  assert.deepEqual(markdown("```js\na <b> *c*\n```\n> so\n\n3. three\n\n---"), [["pre", {}, ["code", {}, "a <b> *c*"]],
    ["blockquote", {}, ["p", {}, "so"]], ["ol", { start: 3 }, ["li", {}, "three"]], ["hr", {}]]);
  assert.deepEqual(markdown("- [x] done\n- [ ] not yet"), [["ul", {}, ["li", {}, "☑ done"], ["li", {}, "☐ not yet"]]]);
  assert.equal(words(page("a snake_case_name, 2 * 3 * 4, and an open ``` or ** mark")), "a snake_case_name, 2 * 3 * 4, and an open ``` or ** mark");
  assert.equal(all(page("half a list\n- one\n- two"), "li").length, 2);
});

test("nothing in Markdown runs, loads or leads anywhere but https", () => {
  const nasty = page('<img src=x onerror=alert(1)> <script>x</script> ![p](https://spy.example/a.png) [a](javascript:alert(1)) ' +
    "[b](http://plain.example) [c](https://u:p@evil.example/) [d](data:text/html,x) https://fine.example/x).");
  for (const tag of ["img", "script", "iframe"]) assert.equal(all(nasty, tag).length, 0);
  assert.ok(words(nasty).includes("<img src=x onerror=alert(1)>"));
  const links = all(nasty, "a");
  assert.deepEqual(links.map((x) => x[1].href), ["https://spy.example/a.png", "https://fine.example/x"]);
  for (const [, set] of links) assert.deepEqual([set.target, set.rel], ["_blank", "noopener noreferrer"]);
  assert.equal(address("//x.example"), "");
});

test("a page made to be slow to read is still read at once", () => {
  for (const one of ["*a", "[", "`", "**", "> ", "- ", "|", "_a", "~~", "https://", "\\", "1. ", "  - x\n", "|a\n|-\n"]) {
    const began = performance.now();
    markdown(one.repeat(200000 / one.length));
    assert.ok(performance.now() - began < 1500, `${JSON.stringify(one)} took ${Math.round(performance.now() - began)} ms`);
  }
});

test("a page of its own cannot break out of its frame", () => {
  const html = sealed('"></iframe><script>parent.x=1</script>&quot;>');
  assert.equal(html.match(/<iframe/g).length, 1);
  assert.ok(html.endsWith('"></iframe>'));
  assert.equal(html.match(/srcdoc="([^"]*)"/)[1], '&quot;></iframe><script>parent.x=1</script>&amp;quot;>');
  assert.match(html, /default-src 'none'/);
  assert.ok(!/allow-same-origin|allow-top|allow-popups/.test(html));
});
