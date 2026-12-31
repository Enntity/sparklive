// SPDX-License-Identifier: Apache-2.0
/**
 * The canvas beside an avatar, which the avatar controls. docs/CANVAS.md is the standard.
 *
 *   const client = new SparkLiveClient({ url, canvas: new EntityCanvas(document.querySelector("#canvas")) });
 *
 * What an entity writes may repeat what it read somewhere, so all of it is drawn as if a stranger had written it.
 */
export const nothing = () => ({ items: new Map(), place: "beside" });

/** Do what a command says, and put it in front: the last item. The bridge has checked it, and keeps for itself what goes
 *  into the avatar's picture. */
export function apply(state, { op, id, place, append, ...given }) {
  if (op === "hide") id === undefined ? state.items.clear() : state.items.delete(id);
  else {
    let was = state.items.get(id) || {};
    const kind = given.kind || was.kind;
    if (kind !== was.kind) { const { title, links, seconds } = was; was = { title, links, seconds }; }
    if (append) given.text = was.text + given.text;
    else if (given.text !== undefined || given.url || given.data) was = { ...was, links: undefined }; // what is new does not come from there
    if (given.url || given.data) { const { url, data, mime, ...rest } = was; was = rest; }
    const item = { id, ...was, ...given };
    for (const key in item) if (item[key] === undefined) delete item[key];
    state.items.delete(id);
    state.items.set(id, item);
    if (state.items.size > 4) state.items.delete(state.items.keys().next().value);
    state.place = place || state.place;
  }
  if (!state.items.size) state.place = "beside";
  return state;
}

/** Who is at the end follows it as it grows, and who has gone back to read stays there. What a program prints is followed from
 *  the start. Anything else is read from its top. */
export const follows = ({ clientHeight, scrollHeight }, at, printed) => at + clientHeight > scrollHeight - 4 && (at > 0 || printed);

/** Index of the first block that changed or was appended between two renders, or -1 if identical. */
export function findChangedChildIndex(prevTexts, nextTexts) {
  if (!Array.isArray(nextTexts) || !nextTexts.length) return -1;
  const prev = Array.isArray(prevTexts) ? prevTexts : [];
  const common = Math.min(prev.length, nextTexts.length);
  for (let i = 0; i < common; i++) {
    if (prev[i] !== nextTexts[i]) return i;
  }
  if (nextTexts.length > prev.length) return prev.length;
  return -1;
}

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

const bytes = (data) => Uint8Array.fromBase64?.(data) || Uint8Array.from(atob(data), (c) => c.charCodeAt(0)); // the first one is new, and much faster
const file = ({ data, url }, type) => (data ? URL.createObjectURL(new Blob([bytes(data)], { type })) : url);
const comes = (made, event) => new Promise((resolve, reject) => {
  made.addEventListener(event, () => resolve(made), { once: true });
  made.addEventListener("error", reject, { once: true });
});

const shape = (made, width, height) => made.style.setProperty("--shape", width / height || 1);

/** Each kind as an element, and when it is ready to be seen. */
const DRAW = {
  markdown: ({ text }) => [el("div", { className: "words" }, ...markdown(text))],
  text: ({ text }) => [el("pre", {}, ...text.split(/^(\$ .*)$/m).map((part, n) => (n % 2 ? ["b", {}, part] : part)))], // what was typed
  html: ({ title, text }) => {
    const frame = el("iframe", { title: title || "Page", srcdoc: sealed(text, LOOK) });
    frame.setAttribute("sandbox", "allow-scripts");
    return [frame, comes(frame, "load")];
  },
  image: (item) => {
    const picture = el("img", { alt: item.title || "", src: file(item, item.mime) });
    return [picture, picture.decode().then(() => shape(picture, picture.naturalWidth, picture.naturalHeight))];
  },
  video: (item) => {
    const film = el("video", { muted: true, loop: true, autoplay: true, playsInline: true, src: file(item, item.mime) });
    return [film, comes(film, "canplay").then(() => shape(film, film.videoWidth, film.videoHeight))];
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
const SIGN = { markdown: "\u2261", text: "\u203a_", html: "\u25c7", image: "\u25a3", video: "\u25b7", pdf: "\u2261", link: "\u2197" };
const ENDING = { markdown: "md", text: "txt", html: "html", "image/jpeg": "jpg" };

// Light on glass, not windows: no bars and no boxes, names as quiet as the rest of a call, and buttons only for who reaches for them.
const STYLE = `
:host { display: block; color: var(--canvas-ink, #edf3f9); font: 15px/1.55 var(--canvas-font, system-ui, sans-serif);
  --light: var(--canvas-light, #7df3ff); --ease: cubic-bezier(.2, .75, .15, 1); }
.all { display: grid; grid-template-rows: minmax(0, 1fr) auto; gap: 14px; height: 100%; }
.stage { container-type: size; display: grid; place-items: center; min-height: 0; }
article { grid-area: 1 / 1; position: relative; display: flex; flex-direction: column; width: 100%; min-height: 0; max-height: 100cqh;
  box-sizing: border-box; overflow: hidden; border-radius: 24px; background: linear-gradient(155deg, #78dcff14, #8b70f60f 55%, #06080f26), #080c16c4;
  box-shadow: 0 0 90px #22d3ee14;
  opacity: 0; visibility: hidden; transform: translateY(5%) scale(.9); transition: opacity .35s ease, transform .5s var(--ease), visibility 0s .5s; }
article.front { opacity: 1; visibility: visible; transform: none; transition: opacity .45s ease, transform .5s var(--ease); }
/* An edge that catches the light in two corners, and a line of it that draws what comes up. */
article::before { content: ""; position: absolute; inset: 0; z-index: 2; padding: 1px; border-radius: inherit; pointer-events: none;
  background: linear-gradient(150deg, #7df3ff8c, #ffffff1a 28%, #ffffff0a 68%, #a08cff80);
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite: xor;
  mask: linear-gradient(#000 0 0) content-box exclude, linear-gradient(#000 0 0); }
article::after { content: ""; position: absolute; inset: 0; z-index: 3; opacity: 0; pointer-events: none; mix-blend-mode: screen;
  background: linear-gradient(transparent 55%, #22d3ee2e 97%, #c8fbff 99.6%, transparent); }
article:is([data-kind=html], [data-kind=pdf]) { height: 100cqh; }
article:is([data-kind=image], [data-kind=video]) { width: auto; background: none; }
header { display: flex; align-items: center; gap: 2px; min-height: 40px; padding: 8px 10px 0 24px; box-sizing: border-box; }
header b { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; font-size: 11.5px;
  letter-spacing: .12em; text-transform: uppercase; color: #a9bccd; }
header small.by { flex: none; padding: 2px 8px; border-radius: 999px; background: #ffffff14; font-size: 10.5px; letter-spacing: .04em; color: #c7d9ea; margin-right: 4px; }
header small.by:empty { display: none; }
:is([data-kind=image], [data-kind=video]) > header small.by { background: rgba(6, 8, 15, .68); color: #fff; }
:is([data-kind=image], [data-kind=video], [data-kind=link]) > header, header:has(b:empty) { position: absolute; inset: 0 0 auto; z-index: 1; }
:is([data-kind=image], [data-kind=video]) > header b { color: #fff; text-shadow: 0 0 10px #000, 0 1px 3px #000; }
[data-kind=link] > header b { visibility: hidden; } /* it is on the card */
button { all: unset; box-sizing: border-box; cursor: pointer; color: #c6d2de; }
header button { width: 28px; height: 28px; border-radius: 50%; text-align: center; font-size: 16px; font-weight: 300; line-height: 27px; }
button:hover { background: #ffffff1f; color: #fff; }
button:focus-visible, a:focus-visible { outline: 2px solid var(--light); outline-offset: 2px; }
.body { position: relative; isolation: isolate; display: flex; flex-direction: column; flex: 1 1 auto; min-height: 0; }
.body > * { flex: 1 1 auto; min-height: 0; box-sizing: border-box; }
.body > .coming { position: absolute; inset: 0; visibility: hidden; }
.body > .going { position: absolute; inset: 0; z-index: -1; }
img, video { display: block; width: 100%; object-fit: contain; }
.body > :is(img, video) { width: min(100cqw, 100cqh * var(--shape, 1)); aspect-ratio: var(--shape, 1); }
iframe { width: 100%; height: 100%; border: 0; color-scheme: light; } /* as the page in it, or it is not see-through */
pre { margin: 0; overflow: auto; font: 13.5px/1.6 ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
.body > :is(pre, .words) { padding: 16px 24px 24px; scrollbar-width: none; /* text goes out like light at both ends */
  -webkit-mask: linear-gradient(transparent, #000 16px calc(100% - 24px), transparent); mask: linear-gradient(transparent, #000 16px calc(100% - 24px), transparent); }
.body > pre { white-space: pre-wrap; overflow-wrap: anywhere; color: #d3e2ee; }
.body > pre b { font-weight: 500; color: var(--light); text-shadow: 0 0 16px #22d3ee80; }
.words { overflow: auto; overflow-wrap: break-word; }
header:has(b:empty) + .body > :is(pre, .words) { padding-top: 24px; }
.words > :first-child { margin-top: 0; } .words > :last-child { margin-bottom: 0; }
.words :is(h1, h2, h3, h4, h5, h6) { margin: 1.1em 0 .4em; line-height: 1.25; font-weight: 500; }
.words h1 { font-size: 1.6em; } .words h2 { font-size: 1.35em; } .words h3 { font-size: 1.15em; }
.words :is(p, ul, ol, pre, table, blockquote) { margin: .65em 0; }
.words :is(ul, ol) { padding-left: 1.5em; } .words li::marker { color: var(--light); }
.words p { white-space: pre-line; }
.words pre { padding: 12px 14px; border-radius: 12px; background: #0005; }
.words :not(pre) > code { padding: .1em .35em; border-radius: 5px; background: #ffffff1a; font: .9em ui-monospace, Menlo, monospace; }
.words blockquote { padding-left: 14px; border-left: 1px solid var(--light); color: #bfccd9; }
.words table { width: 100%; border-collapse: collapse; }
.words :is(th, td) { padding: 9px 14px 9px 0; border-bottom: 1px solid #ffffff14; text-align: left; vertical-align: top; }
.words th { font-size: 11.5px; font-weight: 500; letter-spacing: .1em; text-transform: uppercase; color: #a9bccd; }
.words hr { border: 0; border-top: 1px solid #ffffff2b; }
a { color: var(--light); }
.body > a { display: flex; flex-direction: column; color: inherit; text-decoration: none; }
.body > a img { flex: 0 1 auto; min-height: 0; object-fit: cover; }
.body > a :is(h3, p, small) { flex: none; margin: 0; padding: 0 24px; }
.body > a h3 { padding-top: 12px; font-size: 21px; font-weight: 500; line-height: 1.25; }
.body > a p { padding-top: 6px; color: #bcc9d5; }
.body > a small { display: block; padding: 10px 24px 22px; color: var(--light); }
nav { display: flex; flex-wrap: wrap; gap: 4px 18px; padding: 0 24px 18px; font-size: 12.5px; }
nav[hidden] { display: none; }
nav a { max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-decoration: none; opacity: .8; }
nav a:hover { opacity: 1; }
/* What was up before waits below, small. */
.shelf { display: flex; justify-content: center; gap: 8px; min-width: 0; }
.shelf[hidden], .shelf button[hidden] { display: none; }
.shelf button { display: flex; align-items: center; gap: 9px; min-width: 0; height: 38px; padding: 0 15px 0 13px; border-radius: 19px; font-size: 12.5px;
  background: #ffffff12; opacity: .75; transition: opacity .2s, background .2s; }
.shelf button:hover { background: #ffffff26; opacity: 1; }
.shelf i { font: 13px/1 ui-monospace, Menlo, monospace; color: var(--light); }
.shelf img { flex: none; width: 28px; height: 28px; margin-left: -8px; border-radius: 50%; object-fit: cover; }
.shelf span { overflow: hidden; max-width: 150px; text-overflow: ellipsis; white-space: nowrap; }
.shelf :is(span, i):empty { display: none; }
@media (hover: hover) {
  header button { opacity: 0; transition: opacity .2s; }
  article:is(:hover, :focus-within) header button { opacity: 1; }
}
@media (prefers-reduced-motion: no-preference) {
  article.new::after { animation: draw .75s var(--ease); }
  article.new .body { animation: open .75s var(--ease); } /* no blur: a page that draws one stops her picture */
  @keyframes draw { from { opacity: 1; transform: translateY(-100%); } 70% { opacity: 1; } to { opacity: 0; transform: none; } }
  @keyframes open { from { clip-path: inset(0 0 100%); } to { clip-path: inset(0); } }
}
@media (prefers-reduced-motion: reduce) { article, article.front { transition: none; } }`;

export class EntityCanvas {
  /** `root` is an empty element of the page, which gives it its size. `onplace` hears "beside", "full" or "" for empty. */
  constructor(root, { onplace = () => {} } = {}) {
    Object.assign(this, { root, onplace, state: nothing(), tiles: new Map(), authors: new Map() });
    this.onstate = () => {}; // the client passes on what becomes of each item
    this.stage = el("div", { className: "stage" });
    this.shelf = el("div", { className: "shelf", hidden: true });
    this.all = el("div", { className: "all" }, this.stage, this.shelf);
    (root.shadowRoot || root.attachShadow({ mode: "open" })).replaceChildren(el("style", {}, STYLE), this.all);
    this._settle();
  }

  take(command, meta = null) {
    apply(this.state, command);
    if (command.op === "hide") {
      if (command.id === undefined) this.authors.clear();
      else this.authors.delete(command.id);
    } else if (command.op === "show" && meta?.author) {
      this.authors.set(command.id, String(meta.author));
    }
    if (command.op === "show") this.picked = null;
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
      tile.chip.remove();
      this.tiles.delete(id);
    }
    this._front();
    this.root.hidden = !items.size;
    this.onplace(items.size ? place : "");
  }

  /** What came last is in front once it can be seen, or what the caller has picked since. The others wait below it. */
  _front() {
    const up = [...this.state.items.keys()].filter((id) => this.tiles.get(id)?.seen);
    const front = up.includes(this.picked) ? this.picked : up.at(-1);
    up.forEach((id, n) => {
      const { page, chip } = this.tiles.get(id), waits = id !== front;
      page.classList.toggle("front", !waits);
      page.inert = waits;
      chip.hidden = !waits;
      chip.style.order = -n;
    });
    this.shelf.hidden = up.length < 2;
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
    const name = el("b"), by = el("small", { className: "by" }), body = el("div", { className: "body" }), links = el("nav");
    const page = el("article", {}, el("header", {}, name, by, button("↓", "Save", () => this._save(id)),
      button("×", "Close", () => this._gone(id, "closed"))), body, links);
    const chip = el("button", { hidden: true, onclick: () => { this.picked = id; this._front(); } });
    const tile = { page, name, by, body, links, chip, turn: 0 };
    this.tiles.set(id, tile);
    this.stage.append(page);
    this.shelf.append(chip);
    return tile;
  }

  async _show(item, { seconds, op, id, place, title, links, ...content }) {
    const tile = this.tiles.get(id) || this._tile(id);
    tile.page.dataset.kind = item.kind;
    tile.page.setAttribute("aria-label", (tile.name.textContent = item.title || ""));
    tile.by.textContent = this.authors.get(id) || "";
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
        const prevText = typeof tile.text === "string" ? tile.text : "";
        const prevBlocks = old ? [...old.children].map((c) => c.textContent || "") : [];
        const grows = Boolean(old && prevText && typeof item.text === "string" && item.text.startsWith(prevText) && item.text.length > prevText.length);
        const textEdited = Boolean(old && typeof item.text === "string" && item.text !== prevText);
        const userScrolledUp = Boolean(old && at > 0 && at + old.clientHeight < old.scrollHeight - 40);
        const end = Boolean(old && (follows(old, at, grows && item.kind === "text") || (grows && !userScrolledUp)));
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
        if (end) {
          made.scrollTop = made.scrollHeight;
        } else if (textEdited && !userScrolledUp) {
          const nextBlocks = [...made.children].map((c) => c.textContent || "");
          const changedIdx = findChangedChildIndex(prevBlocks, nextBlocks);
          if (changedIdx >= 0 && made.children[changedIdx]) {
            if (changedIdx >= made.children.length - 2) made.scrollTop = made.scrollHeight;
            else made.children[changedIdx].scrollIntoView?.({ block: "nearest", behavior: "smooth" });
          } else {
            made.scrollTop = at;
          }
        } else {
          made.scrollTop = at;
        }
        if (!grows) {
          tile.page.classList.remove("new");
          void tile.page.offsetWidth; // so that it is drawn again
          tile.page.classList.add("new");
        }
        tile.seen = true;
      } else await tile.ready;
      if (!current()) return;
      const picture = tile.body.querySelector(":scope > img")?.src, name = item.title || tile.body.querySelector("h1, h2, h3, p, li")?.textContent || "";
      tile.chip.ariaLabel = name || item.kind;
      tile.chip.replaceChildren(picture ? el("img", { alt: "", src: picture }) : el("i", {}, SIGN[item.kind]), el("span", {}, name));
      this._front();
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
