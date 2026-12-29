# The canvas

An entity on a call has two feeds, and controls each by itself:

- **her picture**: the video of her, with the gestures, scenes and dreams in it
- **the canvas**: a surface beside it, for anything she wants to show

She puts something on the canvas, changes it, moves it, and takes it away again. Nothing on it goes away by
itself unless she says so. The caller can close anything, and she is told.

This page is the standard. SparkLive's page, its SDK, its bots, Runtime Lite and the Enntity app speak it alike.
[`canvas-contract.json`](../bridge/canvas-contract.json) holds its names and limits, and
[`canvas-cases.json`](../tests/canvas-cases.json) the cases every implementation has to pass.

## A command

A JSON object. `op` is `show` or `hide`.

| Field | For | Meaning |
|---|---|---|
| `op` | always | `show` or `hide` |
| `id` | `show`; `hide` | Its name: `a-z`, `0-9` and `-`, up to 40. Showing a name that is already there changes that one: fields left out stay as they are. `hide` without an `id` clears the canvas and her picture. |
| `kind` | a new one | What it is, see below |
| `title` | optional | One line above it, up to 120 characters |
| `text` | `markdown`, `html`, `text`, `link` | What it says, up to 200,000 characters |
| `append` | optional | `true` adds `text` to the end of what is there, to write while the caller watches. Who is at the end stays at the end. `text` is followed from the start, as in a terminal |
| `url` | `link`; `image`, `video`, `pdf` | Where it is, `https:` only. A file is loaded from there without anybody asking, so it has to be on a host the client trusts: the Enntity app trusts its own media storage, SparkLive's page none |
| `data`, `mime` | `image`, `video`, `pdf`; `link` | Or the file itself, in base64, up to 3.9 MB. For a `link`, a picture of its page |
| `links` | optional | Where it comes from: up to four `{title, url}`, `https:` only, as small links under it. They belong to what they came with: new content without `links` has none |
| `place` | optional | Where, see below |
| `seconds` | optional | Take it away after so long, 1 to 3600. Without it, it stays. |

```json
{"op": "show", "id": "plan", "kind": "markdown", "title": "Saturday", "text": "1. Pancakes\n2. The lake"}
{"op": "show", "id": "plan", "append": true, "text": "\n3. A nap"}
{"op": "show", "id": "map", "kind": "image", "data": "iVBORw0…", "mime": "image/png"}
{"op": "show", "id": "plan", "place": "full"}
{"op": "hide", "id": "map"}
{"op": "hide"}
```

| `kind` | |
|---|---|
| `markdown` | Notes, lists, tables, code. Raw HTML in it is shown as text. |
| `html` | A page of its own: drawings, diagrams, charts, slides, small games. SVG, CSS and scripts in it work. It reaches neither the network nor the page around it. |
| `text` | As it is, such as what a program printed |
| `image` | png, jpeg, webp, gif |
| `video` | mp4, webm. Plays round and round without sound: she is the one speaking |
| `pdf` | To leaf through |
| `link` | A card for a web page: `title`, a few words about it in `text`, and `url` |

| `place` | |
|---|---|
| `beside` | The canvas is next to her. This is where it starts. |
| `full` | The canvas has the stage, and she is small in the corner |
| `video` | In her picture instead, where a camera would see it. One `image` or `video` at a time. |

`beside` and `full` are about the whole canvas: the last command that names one decides.

One thing is in front: the one she showed or changed last, as soon as it can be seen. Up to three from before wait below
it, small, and come back with a click until she shows something else. A fifth takes the place of the one left alone longest.

A command with an unknown field, kind or place, or with something missing, is refused as a whole. Nothing is guessed.

## What comes back

```json
{"id": "plan", "state": "shown"}
{"id": "map", "state": "failed", "reason": "could not be drawn"}
{"id": "plan", "state": "closed"}
```

`shown` when the caller can see it, `failed` when it could not be drawn, `closed` when the caller closed it. What she
hides herself, or what ends after its `seconds`, sends nothing.

Or all of it at once, with the last thing that did not go up, until something else does:

```json
{"place": "beside", "items": [{"id": "plan", "kind": "markdown", "title": "Saturday", "state": "shown"}],
 "failed": {"id": "map", "state": "failed", "reason": "could not be drawn"}}
```

The state of an item is `sent` until the page has drawn it, and `video` while it is in her picture.

## Who sends it how

| | Command | What comes back |
|---|---|---|
| Runtime (ACP) | `session/update` with `_meta["enntity/canvas"]`, also between turns | `session/prompt` with `_meta["enntity/canvas"]`: what is up as they speak |
| A bot over WebSocket | `{"type": "assistant.canvas", "canvas": {…}}` | `{"type": "user.canvas", "canvas": {…}}` |
| A program over HTTP | `POST /v1/live/canvas` | `GET /v1/live/canvas`: what is up |
| MCP | `avatar_canvas` | The answer to the call |
| The page of a call (`/ws/call`) | receives `{"type": "call.canvas", "canvas": {…}}` | sends `{"type": "call.canvas", "canvas": {…}}` |
| The Enntity app | `appCommand` of type `canvas` in a chat, `media` of type `canvas` in a call, both with `canvas: {…}` | `canvas:state` over the socket of a call |

A client that can draw one says so: `canvas: {"version": 1, "kinds": […], "places": […]}` in `enntity/presentation`.
Without that no entity is offered a canvas. A page that opens in the middle of a call is sent what is up.

## Drawing it safely

What an entity writes may repeat what it read somewhere, so a client trusts none of it:

- `html` goes into a frame with `sandbox="allow-scripts"` and nothing else, inside another such frame whose policy is
  `default-src 'none'` with inline styles and scripts, and `data:` and `blob:` media. The outer one keeps the inner one
  from going anywhere: a page can always navigate itself, and take what it knows along in the address.
- Markdown never passes HTML through, and loads no pictures: an address is enough to give something away. Links open in
  a new tab, `https:` only, with `noopener noreferrer`.
- Files are drawn from `blob:` addresses of the type they claim, which has to be one of the types above.
