// SPDX-License-Identifier: Apache-2.0
/**
 * The canvas beside an avatar, which the avatar controls. docs/CANVAS.md is the standard.
 *
 *   const client = new SparkLiveClient({ url, canvas: new EntityCanvas(document.querySelector("#canvas")) });
 *
 * What an entity writes may repeat what it read somewhere, so all of it is drawn as if a stranger had written it.
 */
export const nothing = () => ({ items: new Map(), place: "beside" });

/** Do what a command says. The bridge has checked it, and keeps for itself what goes into the avatar's picture. */
export function apply(state, { op, id, place, append, ...given }) {
  if (op === "hide") id === undefined ? state.items.clear() : state.items.delete(id);
  else {
    let was = state.items.get(id) || {};
    const kind = given.kind || was.kind;
    if (kind !== was.kind) { const { title, links, seconds } = was; was = { title, links, seconds }; }
    if (append) given.text = was.text + given.text;
    if (given.url || given.data) { const { url, data, mime, ...rest } = was; was = rest; }
    const item = { id, ...was, ...given };
    for (const key in item) if (item[key] === undefined) delete item[key];
    state.items.set(id, item);
    if (state.items.size > 4) state.items.delete(state.items.keys().next().value);
    state.place = place || state.place;
  }
  if (!state.items.size) state.place = "beside";
  return state;
}

/** Who is at the end of a text follows it as it grows. Who has gone back to read stays there, and a new text starts at its top. */
export const follows = ({ clientHeight, scrollHeight }, at, before, now) =>
  at + clientHeight > scrollHeight - 4 && (at > 0 || !!now?.startsWith(before));

/** An address somebody can be sent to, or nothing. */
export function address(url) {
  try {
    const { protocol, username, password, href } = new URL(url);
    return protocol === "https:" && !username && !password ? href : "";
  } catch { return ""; }
}
const link = (url, ...words) => address(url)
  ? ["a", { href: address(url), target: "_blank", rel: "noopener noreferrer" }, ...words] : ["span", {}, ...words];

// Every span is short, so that a page full of stray stars cannot keep the browser busy.
const SPAN = new RegExp([
  /\\([\\`*_{}[\]()#+\-.!|~>])/, /(?<!`)(`{1,3})(?!`)(.{1,500}?)(?<!`)\2(?!`)/, /!?\[([^\]\n]{0,300})\]\(\s*<?([^\s)>]{1,2000})>?(?:\s+"[^"\n]{0,300}")?\s*\)/,
  /\*\*(?=\S)(.{1,500}?\S?)\*\*/, /~~(?=\S)(.{1,500}?)~~/, /\*(?=\S)(.{1,500}?)\*/, /(?<!\w)_(?=\S)(.{1,500}?)_(?!\w)/,
  /(https:\/\/[^\s<>()]{1,2000}[^\s<>().,;:!?'"])/,
].map((part) => part.source).join("|"), "s");
function inline(text) {
  const out = [];
  for (let found; (found = SPAN.exec(text));) {
    const [all, plain, , code, words, to, strong, gone, slanted, slanted2, url] = found;
    if (found.index) out.push(text.slice(0, found.index));
    out.push(plain ? plain : code ? ["code", {}, code] : to ? link(to, ...inline(words)) : strong ? ["strong", {}, ...inline(strong)]
      : gone ? ["del", {}, ...inline(gone)] : slanted || slanted2 ? ["em", {}, ...inline(slanted || slanted2)] : link(url, url));
    text = text.slice(found.index + all.length);
  }
  if (text) out.push(text);
  return out;
}
const cells = (row) => row.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((cell) => cell.trim());
const ITEM = /^( *)([-*+]|(\d{1,9})[.)])( +|$)/, RULE = /^ {0,3}([-*_])( *\1){2,} *$/, FENCE = /^ {0,3}(```+|~~~+)/;
const COLUMNS = /^ *\|? *:?-+:? *(\| *:?-+:? *)*\|? *$/;

/** Markdown as a tree of [tag, properties, ...children]. HTML in it stays text, and pictures become links. */
export function markdown(text, depth = 0) {
  const lines = text.replace(/\r\n?/g, "\n").replace(/\t/g, "    ").split("\n"), out = [];
  const begins = (line, next) => /^ {0,3}(#{1,6} |>)/.test(line) || FENCE.test(line) || RULE.test(line) || ITEM.test(line) ||
    (line.includes("|") && COLUMNS.test(next || "") && next.includes("-"));
  for (let i = 0; i < lines.length;) {
    const line = lines[i], fence = FENCE.exec(line), heading = /^ {0,3}(#{1,6}) +(.*?)(?: +#+)? *$/.exec(line);
    if (!line.trim()) { i++; continue; }
    if (fence) {
      const from = ++i;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) i++;
      out.push(["pre", {}, ["code", {}, lines.slice(from, i++).join("\n")]]);
    } else if (heading) { out.push(["h" + heading[1].length, {}, ...inline(heading[2])]); i++; }
    else if (RULE.test(line)) { out.push(["hr", {}]); i++; }
    else if (/^ {0,3}>/.test(line) && depth < 6) {
      const from = i;
      while (i < lines.length && /^ {0,3}>/.test(lines[i])) i++;
      out.push(["blockquote", {}, ...markdown(lines.slice(from, i).map((l) => l.replace(/^ {0,3}> ?/, "")).join("\n"), depth + 1)]);
    } else if (ITEM.test(line) && depth < 6) {
      const [, indent, , number] = ITEM.exec(line), items = [];
      for (let at; i < lines.length && (at = ITEM.exec(lines[i])) && at[1].length === indent.length && !at[3] === !number;) {
        const inner = [lines[i++].slice(at[0].length)], margin = at[0].length;
        while (i < lines.length && (lines[i].trim() ? /^ */.exec(lines[i])[0].length > indent.length : /^ +\S/.test(lines[i + 1] || ""))) {
          inner.push(lines[i].slice(Math.min(margin, /^ */.exec(lines[i])[0].length)));
          i++;
        }
        const words = inner.join("\n").replace(/^\[([ xX])\] /, (_, done) => (done === " " ? "☐ " : "☑ "));
        const [first, ...rest] = markdown(words, depth + 1);
        items.push(["li", {}, ...(first?.[0] === "p" ? first.slice(2) : first ? [first] : []), ...rest]);
        while (i < lines.length && !lines[i].trim() && ITEM.test(lines[i + 1] || "")) i++;
      }
      out.push([number ? "ol" : "ul", number && number !== "1" ? { start: +number } : {}, ...items]);
    } else if (line.includes("|") && COLUMNS.test(lines[i + 1] || "") && lines[i + 1].includes("-")) {
      const align = cells(lines[i + 1]).map((c) => (/^:.*:$/.test(c) ? "center" : c.endsWith(":") ? "right" : ""));
      const row = (tag, text) => ["tr", {}, ...cells(text).map((c, n) => [tag, align[n] ? { align: align[n] } : {}, ...inline(c.replaceAll("\\|", "|"))])];
      const head = row("th", line), body = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) body.push(row("td", lines[i]));
      out.push(["table", {}, ["thead", {}, head], ["tbody", {}, ...body]]);
    } else {
      const from = i++;
      while (i < lines.length && lines[i].trim() && !begins(lines[i], lines[i + 1])) i++;
      const words = lines.slice(from, i).map((l) => l.trim()).join("\n");
      out.push(["p", {}, ...inline(words)]);
    }
  }
  return out;
}

const el = (tag, set = {}, ...inside) => {
  const made = Object.assign(document.createElement(tag), set);
  for (const one of inside) made.append(typeof one === "string" ? one : Array.isArray(one) ? el(...one) : one);
  return made;
};

// A page of its own reaches nothing: no network, not this page, no storage. The inner frame cannot leave the outer one,
// because a page can always send itself somewhere, and take what it knows along in the address.
const SEALED = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; " +
  "media-src data: blob:; font-src data:; frame-src 'none'";
export const sealed = (html, look = "") => `<!doctype html><meta http-equiv="Content-Security-Policy" content="${SEALED}">` +
  "<style>html,body{margin:0;height:100%;overflow:hidden}iframe{display:block;border:0;width:100%;height:100%}</style>" +
  `<iframe sandbox="allow-scripts" srcdoc="${(look + html).replaceAll("&", "&amp;").replaceAll('"', "&quot;")}"></iframe>`;
const LOOK = "<!doctype html><meta charset=utf-8><style>body{margin:0;padding:20px;box-sizing:border-box;" +
  "font:16px/1.5 system-ui,sans-serif;color:#edf3f9}svg{max-width:100%}</style>";

const bytes = (data) => Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
const file = ({ data, url }, type) => (data ? URL.createObjectURL(new Blob([bytes(data)], { type })) : url);
const comes = (made, event) => new Promise((resolve, reject) => {
  made.addEventListener(event, () => resolve(made), { once: true });
  made.addEventListener("error", reject, { once: true });
});

/** Each kind as an element, and when it is ready to be seen. */
const DRAW = {
  markdown: ({ text }) => [el("div", { className: "words" }, ...markdown(text))],
  text: ({ text }) => [el("pre", {}, text)],
  html: ({ title, text }) => {
    const frame = el("iframe", { title: title || "Page", srcdoc: sealed(text, LOOK) });
    frame.setAttribute("sandbox", "allow-scripts");
    return [frame, comes(frame, "load")];
  },
  image: (item) => {
    const picture = el("img", { alt: item.title || "", src: file(item, item.mime) });
    return [picture, picture.decode()];
  },
  video: (item) => {
    const film = el("video", { muted: true, loop: true, autoplay: true, playsInline: true, src: file(item, item.mime) });
    return [film, comes(film, "canplay")];
  },
  pdf: (item) => {
    if (navigator.pdfViewerEnabled === false) throw Error("this browser shows no PDF");
    const frame = el("iframe", { title: item.title || "PDF", src: file(item, "application/pdf") });
    return [frame, comes(frame, "load")];
  },
  link: (item) => {
    const card = link(item.url, ...(item.data ? [el("img", { alt: "", src: file(item, item.mime) })] : []),
      ["h3", {}, item.title || new URL(item.url).hostname], ["p", {}, item.text || ""], ["small", {}, new URL(item.url).hostname + " ↗"]);
    const made = el(...card);
    return [made, made.querySelector("img")?.decode()];
  },
};
const ENDING = { markdown: "md", text: "txt", html: "html", "image/jpeg": "jpg" };

const STYLE = `
:host { display: block; color: var(--canvas-ink, #edf3f9); font: 15px/1.55 var(--canvas-font, system-ui, sans-serif); }
.all { display: grid; gap: 14px; height: 100%; align-items: center; grid-auto-rows: minmax(0, 1fr);
  grid-template-columns: repeat(auto-fit, minmax(min(100%, var(--canvas-tile, 290px)), 1fr)); }
article { position: relative; display: flex; flex-direction: column; min-height: 0; max-height: 100%; overflow: hidden;
  border-radius: 20px; background: var(--canvas-back, #101a24); border: 1px solid #ffffff24; box-shadow: 0 18px 60px #0005; }
article[data-kind=html], article[data-kind=pdf] { height: 100%; }
header { display: flex; align-items: center; gap: 4px; padding: 9px 10px 9px 18px; min-height: 46px; box-sizing: border-box; }
header b { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; }
button { all: unset; box-sizing: border-box; width: 28px; height: 28px; border-radius: 50%; text-align: center; font-size: 17px;
  line-height: 27px; cursor: pointer; color: #c6d2de; }
button:hover { background: #ffffff1f; color: #fff; }
button:focus-visible, a:focus-visible { outline: 2px solid #6fe3f2; outline-offset: 2px; }
.body { position: relative; isolation: isolate; display: flex; flex-direction: column; flex: 1 1 auto; min-height: 0; }
.body > * { flex: 1 1 auto; min-height: 0; box-sizing: border-box; }
.body > .coming { position: absolute; inset: 0; visibility: hidden; }
.body > .going { position: absolute; inset: 0; z-index: -1; }
img, video { display: block; width: 100%; object-fit: contain; }
iframe { width: 100%; height: 100%; border: 0; color-scheme: light; } /* as the page in it, or it is not see-through */
pre { margin: 0; overflow: auto; font: 13px/1.55 ui-monospace, Menlo, Consolas, monospace; }
.body > pre { padding: 4px 18px 18px; white-space: pre-wrap; overflow-wrap: anywhere; }
.words { padding: 2px 22px 20px; overflow: auto; overflow-wrap: break-word; }
.words > :first-child { margin-top: 0; } .words > :last-child { margin-bottom: 0; }
.words :is(h1, h2, h3, h4, h5, h6) { margin: 1.1em 0 .4em; line-height: 1.25; }
.words h1 { font-size: 1.6em; } .words h2 { font-size: 1.35em; } .words h3 { font-size: 1.15em; }
.words :is(p, ul, ol, pre, table, blockquote) { margin: .65em 0; }
.words :is(ul, ol) { padding-left: 1.5em; }
.words p { white-space: pre-line; }
.words pre { padding: 12px 14px; border-radius: 10px; background: #0005; }
.words :not(pre) > code { padding: .1em .35em; border-radius: 5px; background: #ffffff1a; font: .9em ui-monospace, Menlo, monospace; }
.words blockquote { padding-left: 14px; border-left: 3px solid #ffffff38; color: #bfccd9; }
.words table { border-collapse: collapse; display: block; overflow-x: auto; }
.words :is(th, td) { padding: 6px 12px; border-bottom: 1px solid #ffffff1f; text-align: left; }
.words hr { border: 0; border-top: 1px solid #ffffff2b; }
a { color: #8bdcf0; }
.body > a { display: flex; flex-direction: column; color: inherit; text-decoration: none; }
.body > a img { flex: 0 1 auto; min-height: 0; object-fit: cover; }
.body > a :is(h3, p, small) { flex: none; margin: 0; padding: 0 20px; }
.body > a h3 { padding-top: 14px; font-size: 19px; line-height: 1.25; }
.body > a p { padding-top: 6px; color: #bcc9d5; }
.body > a small { display: block; padding: 10px 20px 18px; color: #8bdcf0; }
nav { display: flex; flex-wrap: wrap; gap: 4px 16px; padding: 11px 18px 13px; border-top: 1px solid #ffffff17; font-size: 13px; }
nav[hidden] { display: none; }
nav a { text-decoration: none; } nav a:hover { text-decoration: underline; }
@media (prefers-reduced-motion: no-preference) {
  article { animation: enter .4s cubic-bezier(.2, .75, .15, 1); }
  @keyframes enter { from { opacity: 0; transform: translateY(14px); } }
}`;

export class EntityCanvas {
  /** `root` is an empty element of the page, which gives it its size. `onplace` hears "beside", "full" or "" for empty. */
  constructor(root, { onplace = () => {} } = {}) {
    Object.assign(this, { root, onplace, state: nothing(), tiles: new Map() });
    this.onstate = () => {}; // the client passes on what becomes of each item
    this.all = el("div", { className: "all" });
    (root.shadowRoot || root.attachShadow({ mode: "open" })).replaceChildren(el("style", {}, STYLE), this.all);
    this._settle();
  }

  take(command) {
    apply(this.state, command);
    this._settle();
    if (command.op === "show") this._show(this.state.items.get(command.id), command);
  }

  clear() { this.take({ op: "hide" }); }

  /** Take away what is no longer up, and tell the page how much room is wanted. */
  _settle() {
    const { items, place } = this.state;
    for (const [id, tile] of this.tiles) if (!items.has(id)) {
      clearTimeout(tile.timer);
      this._free(tile.page);
      this.tiles.delete(id);
    }
    this.root.hidden = !items.size;
    this.root.dataset.items = items.size;
    this.onplace(items.size ? place : "");
  }

  _free(part) {
    for (const one of [part, ...part.querySelectorAll("img, video, iframe")]) if (one.src?.startsWith("blob:")) URL.revokeObjectURL(one.src);
    part.remove();
  }

  _gone(id, state, reason) {
    this.take({ op: "hide", id });
    this.onstate({ id, state, ...(reason && { reason }) });
  }

  _tile(id) {
    const button = (sign, label, onclick) => el("button", { textContent: sign, ariaLabel: label, title: label, onclick });
    const name = el("b"), body = el("div", { className: "body" }), links = el("nav");
    const page = el("article", {}, el("header", {}, name, button("↓", "Save", () => this._save(id)),
      button("×", "Close", () => this._gone(id, "closed"))), body, links);
    const tile = { page, name, body, links, turn: 0 };
    this.tiles.set(id, tile);
    this.all.append(page);
    return tile;
  }

  async _show(item, { seconds, op, id, place, title, links, ...content }) {
    const tile = this.tiles.get(id) || this._tile(id);
    tile.page.dataset.kind = item.kind;
    tile.page.setAttribute("aria-label", (tile.name.textContent = item.title || ""));
    tile.links.replaceChildren(...(item.links || []).map((one) => el(...link(one.url, one.title || one.url))));
    tile.links.hidden = !item.links?.length;
    if (seconds) {
      clearTimeout(tile.timer);
      tile.timer = setTimeout(() => this.take({ op: "hide", id }), seconds * 1000);
    }
    const turn = Object.keys(content).length ? ++tile.turn : tile.turn, current = () => this.tiles.get(id) === tile && tile.turn === turn;
    try {
      if (Object.keys(content).length) {
        // What is there stays until what comes next is ready to be seen.
        const [made, ready] = DRAW[item.kind](item), old = tile.body.lastElementChild;
        const at = old && !old.classList.contains("coming") ? old.scrollTop : 0;
        const end = old && follows(old, at, tile.text, item.text);
        tile.text = item.text;
        made.classList.add("coming");
        tile.body.append(made);
        tile.ready = Promise.resolve(ready);
        await tile.ready;
        if (!current()) return this._free(made);
        for (const one of [...tile.body.children]) if (one !== made) {
          one.classList.add("going");
          if (ready) setTimeout(() => this._free(one), 200); // a page that has loaded is not painted yet
          else this._free(one);
        }
        made.classList.remove("coming");
        made.scrollTop = end ? made.scrollHeight : at;
      } else await tile.ready;
    } catch (error) {
      if (current()) this._gone(id, "failed", error?.message?.slice(0, 200) || "it could not be drawn");
      return;
    }
    requestAnimationFrame(() => {
      if (current() && tile.page.getClientRects().length) this.onstate({ id, state: "shown" });
    });
  }

  _save(id) {
    const item = this.state.items.get(id), type = item.mime || "text/plain";
    if (item.url) return void window.open(address(item.url), "_blank", "noopener,noreferrer");
    const name = (item.title || id).replace(/[^\w .()-]+/g, " ").trim() || id;
    const to = el("a", { download: /\.\w{2,4}$/.test(name) ? name : `${name}.${ENDING[item.kind] || ENDING[type] || type.split("/")[1]}`,
      href: URL.createObjectURL(new Blob([item.data ? bytes(item.data) : item.text], { type })) });
    to.click();
    setTimeout(() => URL.revokeObjectURL(to.href), 30000);
  }
}
