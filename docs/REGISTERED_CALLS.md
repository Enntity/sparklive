# Runtime calls

## Runtime Lite

An avatar whose mind is the model on this box is answered by [Runtime Lite](https://github.com/Enntity/enntity-runtime-lite), a small agent that the gateway starts for each call and that ends with it. It needs no registration: the gateway makes a credential for the call and gives the avatar the name, persona and manner of its pack. The gateway image has it built in. A gateway you run by hand needs Node.js 22.13 or later and `SPARKLIVE_LITE_CMD="node /path/to/runtime-lite/src/cli.js acp"`.

| Setting | |
|---|---|
| `SPARKLIVE_LITE_CMD` | Set but empty turns Lite off: the bare model answers |
| `SPARKLIVE_LITE_AVATAR` | Avatar slugs with commas between: only these get Lite |
| `LITE_MEMORY` | Bound Lite calls keep notes only until hangup and ignore this path. Existing files remain untouched. |
| `SPARKLIVE_CONFERENCE` | [Group listening](perception.md#joining-a-group) switches on automatically for multiple participants. Use `1` for a known group or `0` to stay one-to-one. |
| `SPARKLIVE_PEOPLE` | Automatic [voice and face familiarity](perception.md#learning-people-automatically) for Runtime and Lite. Set to `0` to turn it off. |
| `LITE_TOOLS`, `LITE_IMAGES` | `1`: web search and page reading, drawing, pictures and clips. Only for the page opened on the box itself, by `localhost` or an SSH tunnel |
| `LITE_WORKSPACE_IMAGE` | A Docker image to run code in, for a gateway outside a container. See the Lite README |

Everything below is for a runtime with a lasting identity of its own, which must be registered.

## Provisioning

Keep the gateway beside Glitter and send compressed paired packets to viewers. Fetching raw render chunks across a slower network can starve playback even when the WebSocket sequence is intact.

Use separate accounts, storage roots, credentials and tool workspaces. The operator, registration directory, executable and model endpoints are trusted. Give the tool sandbox no access to the ledger or other runtime homes. Choose an immutable subject ID, a pack ID and its approved digest. Compute the digest with `gateway.pack_sync.compute_pack_digest` on the trusted unpacked pack. Built-in engine avatars without a file pack omit the digest. Verify those bundles at installation time.

```sh
python -m bridge.call_contract --state "$SPARKLIVE_STATE_DIR" \
  --pack "$AVATAR" --subject "$SUBJECT" --kind full \
  --pack-sha256 "$PACK_DIGEST" --command "$SPARKLIVE_ENNTITY_RUNTIME_CMD"
```

Use the protected ID of the runtime, and either a command matching `SPARKLIVE_ENNTITY_RUNTIME_CMD` or a fixed `--url wss://…`. A Lite avatar can be registered too, with `--kind lite` and its command, which pins its pack. Prefer a hosted endpoint for a long-running process. Local children receive the record path from the gateway. A remote operator privately installs just that subject's JSON with mode 0600 and sets `ENNTITY_CALL_BINDING` to its path. Ordinary human login remains required. Never put a credential in a URL, mind, pack or repository.

Back up the credential and its pin together, separately from the editable mind. By default the directory is `$SPARKLIVE_STATE_DIR/runtime-identities`. An operator can override it with `SPARKLIVE_RUNTIME_BINDINGS` pointing at a protected directory. Preserve it on recovery. A missing half, wrong digest or unverified pack requires operator recovery. Never recreate a missing identity from a name. The local ledger cannot prevent an administrator replacing an entire installation. There is no conversion, automatic host succession or online pack upgrade.

## Call lifecycle

ACP initialization carries a fresh timestamp, nonce and HMAC for the protocol version, role, subject, product and pack. The runtime rejects stale and repeated nonces during the validity window in that process. The response proves the other role. The bridge checks each reconnect before opening a session. This adds no round trip to a prompt.

The negotiated capabilities control preview, caller notes, tools, transcript retention and disconnect behavior. Drafts require matching confirmation. A read-only preview cannot run a prompt. A cancelled operation ID cannot be reused. Speech, actions, tools and job receipts share an event vocabulary. Older browsers receive translated names. Synthetic tests can opt in to a legacy transport. A registered installation cannot downgrade on failure.

One registered WebSocket owns a call. A standalone HTTP turn owns a transient session. Closing the call clears the bridge's context. Only the runtime controls its own durable state. Tool grants require separate authorization.

## Timing and delivery

A registered adapter offering a draft or read-only preview defaults to two-phase hybrid VAD. The bridge can start transcription and speech preparation after 80 ms of quiet, or 20 ms with autonomic draft delivery. The caller still has 500 ms of quiet before confirmation. Speech resumption invalidates the draft. Early hybrid transcription pads the recognizer input to 240 ms of trailing silence without changing the microphone stream or the endpoint. Explicit detector and VAD settings take precedence. A short idle render reservation protects prefill unless disabled with `SPARKLIVE_CONVERSATIONAL=0`.

Read-only previews use a provisional turn ID. Confirmation reuses it only for unchanged audio. A directed reply can use native cues with the anchor when there is no calibrated alternate voice. A short reply may be kept in one breath. For a matching prefill, the acknowledgement deadline is measured from the start of staging, with a maximum of 230 ms. A timeout falls back to fresh synthesis. Ambiguous commits must never be spoken twice.

Inspect `stage_outcome`, `stage_lead_ms`, `stage_waiting_for`, `draft_token_ms`, `draft_phrase_ms`, `tone_backend`, `tone_status`, `tone_ms` and `directed` on turn receipts. Draft times start at the eager pause. For a read-only preview, a complete predicted phrase can arrive before the first confirmed text delta. Measure actual response time at the client using the microphone end and first speaking pair. Compare the gateway health counter `speech_gap_frames_total` before and after the call. It counts silent pairs inserted because the render queue emptied between speaking frames. It excludes genuine pauses inside rendered audio. A sequence check alone misses these gaps.

With a DFlash2 mind the engine exercises the decoder before the first call. It takes about two seconds of startup and some GPU memory. Set `GLITTER_SPARKQWEN_LIVE_GRAPHS=0` on the engine to skip this preparation. Keep the pack and classifier resident for the duration of the call.

### Keeping one speaker reference

Expressive recordings can change the perceived speaker, so by default
every line starts from one recording. Both staged and immediate speech start from the avatar's warm reference
for each segment. The bridge carries no synthesized audio history into
the next segment. Text context, facial direction and gestures still work.
Automatic soft and excited cues become `[gently]` and `[thrilled]`.
Explicit cues keep their wording. Whispers keep their own register.

An avatar whose moods should speak from their own Studio-calibrated references
says so in its voice bank, with `"mood_clips": true` under `delivery`. It suits a
voice that hardly changes from one reference. `SPARKLIVE_VOICE_CONSISTENCY_MODE`
(`anchored` or `single_reference`) overrides that for all avatars a gateway serves.
Compare recorded speech with the planned text before accepting a voice.
A successful stage commit only confirms that the renderer accepted it.

## Updating the contract

The source is `packages/runtime-core` in the public Lite checkout. There, run `node scripts/sync-core.mjs --check /path/to/sparklive`. Use `--write` for an intentional upgrade, review the schema and pin, then run both suites with `TEST_LITE_CLI` pointing at the matching Lite CLI. The gateway uses only the JSON contract. The Studio audition and live delivery paths share its sampling recipe.

## One private native renderer shared by several installations

Run a dedicated gateway beside a private engine. Set `SPARKLIVE_ADMIN_TOKEN`
and point `SPARKLIVE_RUNTIME_KEYS_FILE` at a private JSON object mapping each
registered pack slug to its own randomly generated bearer credential. Use at
least 32 random bytes per installation, encoded as base64url. Protect this
file with owner-only permissions. Preload the approved packs before opening
the listener and give each trusted runtime only its own key. Restart the
gateway to rotate keys. Keep both listeners on loopback behind authenticated
tunnels, or use an authenticated encrypted transport. Use a separate service
for public demos and Studio authoring.

This optional mode serves one native paired WebSocket at a time. It checks
the selected pack before admitting the viewer. An occupied renderer returns
HTTP 409 and an unavailable pack returns 503. Disconnecting frees the
renderer. The Runtime can mint and revoke its own scoped sessions and run
the call model. The client receives a temporary session credential. Private
mode rejects pack uploads, Studio editing, unbound clients and WebRTC offers.
To check readiness, request `/health?entity=<slug>` with that installation's
bearer credential. Without the keys file, existing deployments keep their
standard authentication and streaming behavior.

## Speculative speech and captions

Registered calls using the autonomic draft adapter start a tentative
recognition pass after 20 ms of silence by default. The ordinary commit
and longer clause timers still decide when the caller has finished.
A caller whose words stop in the middle of a sentence is given 1.5 s. The
engine's scorer is asked about the words of each pause while the draft is
prepared, so a finished sentence waits for nothing. Without an answer the
usual timers decide. Set `SPARKLIVE_VAD_UNFINISHED_MS=0` not to ask.
Set `SPARKLIVE_VAD_EAGER_MS` to tune the first pass separately. The
same splitter handles tentative and live audio. A tentative phrase can
start synthesis at terminal punctuation before the next token arrives.
Only an exact confirmed speech plan can commit the prepared audio. An opening can start at
a complete sentence or a substantial phrase boundary. Resumed speech
cancels the draft. A `no_lead` result with `stage_waiting_for=complete_phrase`
means that no speakable phrase had arrived at commit. The foreground
continues the same response immediately. Measure `draft_token_ms`,
`draft_phrase_ms` and the client audio onset alongside the stage count.

Provisional microphone captions are on for this local path. Set
`SPARKLIVE_INTERIM_STT=0` to turn them off. During continuous speech the gateway can transcribe
up to the latest ten seconds of audio at a time. These extra recognition
requests use GPU time. The current call owner sees `user.partial` while
speaking. Only the final transcript goes to conversation history. A new
speech boundary cancels pending caption work.

The defaults are tuned for one machine that runs everything, and no call
needs a setting to be fast. The 20 ms pass makes more cancellation and
recognition work on short pauses. If the GPU is shared with other work, try
`SPARKLIVE_VAD_EAGER_MS=80`.

## FlashHead transitions

For ordinary 24-frame FlashHead calls the gateway keeps the idle queue in
presentation order through speech onset. The renderer uses its last nine
published frames for motion and the mood portrait for identity. An explicit
interrupt or scene change can still cut queued media. The browser rejects
bitmaps decoded after a more recent frame was painted.

`SPARKLIVE_HANDOFF_FRAMES` is how many idle frames to hold ready (default 36). The first speech block can take a second behind other GPU work, which
is 25 frames, and a draft uses up some more. A reply does not wait for them:
the renderer joins earlier and the gateway drops what is left over (up to 48
frames). Zero restores legacy idle trimming at onset.
The setting applies across avatar packs. It does not change LTX scenes.

Compare deltas in `/health` across a call. Increasing
`idle_hold_frames_total` means the queue drained before onset. A larger
refill budget trades some latency for fewer holds. Check `idle_trim_frames_total`,
`speech_gap_frames_total` and browser audio events separately.
Glitter paces short first blocks so that they do not starve playback on a
mobile GPU.

For 24-frame Studio playback the normal gateway passes the generated
frames through, including progressive chunks. Glitter uses a single decoded
home at a clip boundary and conditions the last temporal sample of a silent
FlashHead return on that home. Monitor the deltas of `motion_matches_total`,
`onset_corrections_total` and `settle_corrections_total` in `/health`.
They should stay at zero during ordinary Studio calls.

For comparisons with older engines only, set `SPARKLIVE_LEGACY_HANDOFF=1`
and restart the gateway to enable the previous OpenCV trajectory and pose
corrections. In this mode `SPARKLIVE_MOTION_MATCH=0` disables trajectory
matching while retaining pose corrections. Explicit scene transitions and
overlays keep their own timing.

The paired browser player schedules listening frames within the existing
88 ms audio lead. It keeps their presentation times in order during packet
bursts. Long network stalls can still cause held or skipped frames.

### Replaying a transition check

Use a test session with permission to record. In a paired WebSocket receiver,
save each type-3 message's JPEG after its 10-byte header and PCM payload.
Write the JPEGs in order to `run.mjpg`. Save one matching row per pair to
`run.csv` without headers. Fields are receive time in milliseconds, sequence
number, flags, PCM byte count and JPEG byte count. Use a 44.1 kHz connection.
With NumPy and OpenCV available, run

```sh
python tools/check_call_motion.py run --sheet boundaries.jpg
```

The tool checks sequence numbers, PCM size and the median movement of tracked
features per frame, measured at 512 px width. It returns failure above the
default 8 px review threshold. Inspect the contact sheet for double images,
intentional gestures and changes of expression. Also review the browser
recording at normal speed. Arrival times include packet bursts and cannot
establish what the browser painted. Keep test media out of version control.

For at least six complete listening windows, the audit also checks that
the avatar moves. It tracks displacement over 12 frame intervals (480 ms),
skipping the 24 frames immediately after each speech segment. The median
must reach 1.5 pixels at 512 px width, so a single nod cannot disguise
a still portrait. This is a review threshold, not a target for animation
speed. Use `--idle-floor 0` for a deliberately still reference. Include
a stretch of uninterrupted listening and judge it at playback speed.


The tool also flags 18 consecutive speaking frames (720 ms) with less than
0.2 px movement per frame. This can reveal a silent synthesis even with
perfect packet delivery. Verify the waveform and spoken words. A deliberate
still pose can also trigger this heuristic. Use `--frozen-frames 0` to
disable just this check.

### Reviewing a local Lite call

For a test station, set `SPARKLIVE_REVIEW_AVATAR` to one registered Lite
pack ID in the gateway environment and restart the gateway. Leave it unset
on shared systems. Only a same-origin localhost Studio call for that pack
offers this capture, including over a local SSH tunnel. Tell everyone on
the call before using it.

The caller sees a transcript notice with a **Discard** button. **End call**
downloads one dated JSON file to the browser. Closing the tab loses the
in-memory capture. The browser may ask where to save the file. Treat it as
private and delete it after review. It contains recognized or typed caller
words, speech segments submitted for playback, interruptions, tool names and
status, and timing relative to the call. A segment may be cut off in playback.
The file stops at 5,000 events and indicates truncation. Drafts, tool arguments,
attachments, raw audio and provider errors are excluded. The capture is never
sent back to the runtime or used as memory.

For hybrid VAD, a pause following 2.2 seconds of accumulated audio now
allows up to 680 ms for a second clause. Drafting still starts immediately
at the eager threshold. Short replies use the usual commit threshold.
Set `SPARKLIVE_VAD_CLAUSE_MS=0` for a fixed cutoff and the original in-turn energy threshold.

### Add lookup gestures to a Studio export

Use the same environment as Avatar Studio, with the engine running locally
and no active viewer. For a verified Studio export with a home portrait and
compiled bank, run the following on the engine host.

```sh
python -m studio.guided.extend ./sable-avatar ./reviewed lookup-phone lookup-scroll \
  --engine http://127.0.0.1:8080
```

You can also add listening clips, for example `idle-curious idle-think
idle-smile`, in place of the phone gestures. Use canonical IDs that the
bank does not already contain. A mood on the home portrait shares the
quiet base clips. Its own listening clip adds occasional movement when
the expression changes. One-shot actions stay out of this rotation.
Explicit `idle_mood_families` entries take precedence.

The output directory must be new. The command films, reviews and encodes
the motions, checks the output pack and leaves the original unchanged.
Preview the MP4s in `reviewed/sable-avatar/clips` before installing. Motion
checks cannot guarantee a believable hand or prop. A registered pack still
requires an offline operator update with a verified digest. While a job
runs the bridge picks the gesture that suits it, and another every few
seconds until the result is there.

### Live video while talking

Ask an avatar whose mind runs here to dream. It can be somewhere else itself,
in other clothes and another light, where the host paints images. On a host with
LTX video and the local prompt encoder it can also show a scene without itself in
it. The avatar may do either on its own, and comes home when asked. Each change
drifts in while the conversation goes on. A dream of itself keeps moving between
lines. Leaving the call ends it.

To start a scene yourself, open **Express → Dream a scene**, describe a world
and select **Start dream**. Use **Cancel** during staging or **Wake up** once it
appears.
Hanging up also requests a return to the avatar. If a browser crashes,
use the existing `POST /v1/live/wake` endpoint to return to the studio.

The avatar's mind is told the words of the scene while it is on screen, so
you can talk about where you are together. Speech becomes a voiceover: a
reply starts over the pictures already queued, and an interruption stops
the voice without changing the picture. Concurrent video generation uses
GPU time and may slow replies. While two lines are still waiting to be spoken,
the voice and the picture come before the writing of further ones.

### Talking over the avatar

What a sound made over the avatar's voice means decides whether it stops the
avatar. "Mm-hm", "wow" and laughter do not, however long. A soft "wait" does.
There is no list of words, so this works in any language the speech recognizer
knows. The avatar lowers its voice as soon as the sound is long enough. The
sound is transcribed on this host, a quick score says what it means, and the
avatar goes on at full voice or stops. That takes about 0.15 seconds. If no
score comes, the length of the sound and the number of words decide.

A runtime that keeps the conversation is told how much of the reply was heard,
so it can go on from there.

### Giving the caller space

A runtime that advertises `callMoments` is free to speak when it wants to. Once
queued speech has drained and nobody has spoken for a while, the bridge offers
it the lull: a `session/prompt` without words, with the seconds of quiet under
`sparklive/lull` in `_meta`. It may say something or nothing. The bridge asks
again as long as the call lasts, each time after twice the wait, up to 20
seconds, until the caller speaks. A new turn cancels whatever was about to be said.

The same runtime may cut in. While the caller talks, a quick score says whether
the reply it has drafted can wait until they have finished or comes too late
then. The caller cuts the avatar off as at any other time. A line that breaks in
gives them a moment to notice before what they say counts as an interruption.

A Lite runtime that advertises `callPause` is also asked for a single word when a
gesture would not work, and before a job that says it takes `long`, ahead of the
avatar's hands. What is found soon is not talked over: an answer cannot be
written while the avatar speaks.

How long the quiet lasts at first belongs to the avatar: `pause` in the `manner` of its
pack (2.5 seconds if it says nothing, minimum 0.8, and 0 for one who never speaks up). Generation,
voice direction and playout take additional time.

On detailed video streams, the gateway spaces out video packet fragments
for each peer within the first 23 ms of each 40 ms picture. The first
packet, audio and control messages pass immediately. The detailed H.264
sender limits adaptation to 4 Mbps to bound the packet train. Set `SPARKLIVE_RTP_PACING=0` to compare the transport's original
behavior. This leaves the audio clock and frame rate unchanged.

The CPU (x264, `veryfast`) encodes the pictures and follows the bitrate the
browser asks for, picture by picture, without starting over.
