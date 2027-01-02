<!-- SPDX-License-Identifier: Apache-2.0 -->
# Live perception

Automatic familiarity is on by default for Runtime and Lite calls on the matched gateway. The optional vocal event and affect heads have separate switches. Calls retain the existing transcription interface, camera controls, interim captions, tools and VAD settings. The optional acoustic models run on the existing Glitter ASR stream or on bounded CPU workers. The gateway does not load CUDA or PyTorch. Use one gateway per privacy boundary.

## Matched build

Use checkouts containing the corresponding changes to Glitter and enntity-runtime-lite. The normal tagged build continues to track the published dependencies. For a coordinated build use the following commands on a GB10 with Docker BuildKit. Set GLITTER and LITE to the checkout roots. Set HEADS to the supplied model directory and PACKS to your normal SparkLive packs directory. Use the offline compiler environment described in Glitter's tools/perception/README.md.

```sh
python3 tools/build_perception.py --glitter "$GLITTER" --lite "$LITE"
python3 "$GLITTER/tools/perception/prepare.py" "$HEADS" "$PACKS/perception" --download --compile --stream --voices
```

The optional prepare flags allow smaller deployments. Without flags only the 24 KiB intensity probe is installed. The compiler verifies hashes and never downloads a plan. Use the same TensorRT version as the engine. Run the compiler in an isolated environment. Do not store enrollment files inside a repository, the web root, packs, or a Docker build context.

For a trial, use separate ports and state from any live service. Set these values in the selected Compose environment, alongside your existing profile settings. The paths on the right are inside the containers.

```sh
SPARKLIVE_GLITTER_IMAGE=sparklive-glitter:perception
SPARKLIVE_GATEWAY_IMAGE=sparklive-gateway:perception
GLITTER_VOICE_PROBE=/packs/perception/voice.bin
GLITTER_PERCEPTION_PLAN=/packs/perception/perception.plan
SPARKLIVE_PERCEPTION=1
SPARKLIVE_PERCEPTION_DIR=/packs/perception
SPARKLIVE_VOCAL_EVENTS=1
```

For the lean path leave GLITTER_PERCEPTION_PLAN, SPARKLIVE_PERCEPTION_DIR and SPARKLIVE_VOCAL_EVENTS unset. This reuses Nemotron encoder features on the CPU for raised voice only. The plan adds affect, intensity, laughter and breath cues to transcriptions. The directory enables CPU recurrent observers when installed. SPARKLIVE_VOCAL_EVENTS adds short independent event windows, at most four per second during activity. Omit it to minimize GPU use. Start with the existing bin/sparklive up command for your profile.

## Learning people automatically

Use the matched build above with the updated Runtime or Lite. No caller enrollment, gallery, shared-call setting, acoustic plan or extra model request is needed. The regular Dockerfile still references the previously published Lite until a matching release exists. For a source launch install the CPU dependencies from deploy/Dockerfile.gateway and run `python tools/people_models.py "$SPARKLIVE_PEOPLE_DIR"` before starting. Set that variable to a private model directory. The image defaults to `/opt/sparklive/people`. The installer checks three SHA-256 pins. Provisioning requires access to the upstream releases. Review the separate model terms before distributing an image.

* CAMPPlus compares recent speech with voice vectors in this avatar's local state. YuNet and SFace examine at most one camera frame per 450 ms. Each lane has at most one outstanding request. The bridge never waits for them to begin a reply.
* A clear English introduction such as “Hi, I’m Robin” or “My name is Robin” can attach a label. Without one a voice or face can still become familiar. A name appears on a later match. Namesakes stay separate. Homophones, quotations, ASR errors and similar voices can fool this heuristic.
* A sustained single face can be remembered silently. A visible face has to coincide with the voice across two distinct confirmed turns before it can corroborate a speaker. Two faces, a stale frame or a stopped camera cannot supply that evidence. A view alone describes someone visible. It does not identify a speaker. Strong disagreement or an ambiguous match withholds attribution. Two people repeatedly sharing one camera can still cause a false association. There is no liveness check or source separation.
* The version 1 `sparklive/perception.person` observation carries a random track ID, whether this person is familiar, a possible name and the matching channel and score. A conflict carries only `via=uncertain`. Generic bots do not receive these fields. Runtime checks a unique known alias against the current relationship before adding a recent, already accessible moment to the fast voice context. Within a SparkLive conversation, Lite scopes caller statements to separate temporary notebooks. The bound CLI ignores LITE_MEMORY. Closing the call discards voice and face tracks, labels and notes. No previous Lite notebook or gallery is loaded. Older files stay untouched for the owner to manage.
* A name or match cannot grant access. Every participant can hear what the entity says. Tell people that recognition is active before using it around them. Use one gateway and one writer per private state directory. Do not expose this setup as a public demo.

Only kept full Runtime bindings use durable recognition. Private `people/` files under gateway state contain biometric vectors and first names in plaintext, with owner-only permissions. Protect that directory and any backups. This component saves no audio, photos or transcripts. The separate Runtime, tool and media retention policies still apply. Each namespace is capped at 128 tracks. Entries older than 180 days are pruned when that namespace next opens. Pinned bindings use kind, pack and subject. A transient binding never opens a saved gallery. Clear the corresponding state before recycling a pack name.

A matched speaker can say “Please forget my face and voice.” A conflicting self-introduction also withdraws a disputed association. A fresh introduction establishes a new one. Removing a track leaves existing memories and notebook records in place. Hangup and clear-history remove temporary context only. To erase all recognition records administratively, stop the gateway, remove only the dedicated `people/` directory and handle any backups separately. Set `SPARKLIVE_PEOPLE=0` to disable automatic learning. The explicit legacy gallery and anonymous modes below take precedence when configured. To disable all matching also unset those modes.

## Groups and privacy

SPARKLIVE_SHARED_CALL=1 enables short group replies and suppresses persistent personal memory in Runtime Lite. It also permits a rate-limited English request to repeat when substantial voiced speech has no usable words and no recent sound event. Tools and camera access still follow the existing host permissions. Only enable tools suitable for everyone in the room.

SPARKLIVE_GROUP_TIMING=1 independently starts eager work after 100 ms and disables interim reads. The ordinary commit timer and clause checks are preserved. Leave this unset if you want interim captions. Direct gateway launches can still override SPARKLIVE_VAD_EAGER_MS, SPARKLIVE_VAD_COMMIT_MS and SPARKLIVE_INTERIM_STT.

Both legacy matching modes require an opted-in shared call, SPARKLIVE_PERCEPTION, SPARKLIVE_PERCEPTION_DIR, voice.onnx and the local Runtime Lite call owner. Use SPARKLIVE_ANONYMOUS_VOICES=1 for up to eight ephemeral labels. Uncertain matches may be left unlabelled or split into separate speakers. Hangup and clear-history discard these references. For named matching, use a permissioned gallery instead. Every caller on this installation may hear a matched name. Keep it off on public endpoints.

Administer the gallery offline. Use a trusted owner account, Python with ONNX Runtime, kaldi-native-fbank and NumPy, three to eight distinct mono 16 kHz PCM16 WAVs per consenting speaker and short first-name labels. Use a separate private state folder for each deployment. The CLI stores normalized vectors in a mode 0600 file. These are sensitive voiceprints. The operator controls access, backup retention, withdrawal and deletion of the original samples.

```sh
python3 tools/voices.py "$STATE/voices.json" enroll Alex a.wav b.wav c.wav --models "$PACKS/perception" --consent
python3 tools/voices.py "$STATE/voices.json" list
python3 tools/voices.py "$STATE/voices.json" forget Alex
```

Set SPARKLIVE_VOICE_GALLERY=/state/voices.json for named matching. Restart the gateway after any edit. Named galleries take precedence over anonymous matching. Do not authorize actions, unlock tools or select personal notebooks with a voice match. Conversation history within a group is shared. This verifier considers a recent speech window and can abstain. It does not separate overlapping speech or assign every word to a speaker.

## Runtime behavior and checks

The bridge combines timestamped camera and audio cues for each turn. A camera stop revokes pending frames. Audio expires after four seconds and camera evidence after fifteen. Playback clears rolling sound state. The gateway never waits for a speaker job or a rolling request before answering. Unknown versions, optional model failures and late cues do not block transcription. One extra read is possible only for empty, short, digitally padded final turns. A nonempty transcript always wins.

ACP receives version 1 sparklive/perception metadata alongside the existing sparklive/delivery string. Cue age is in milliseconds at prompt construction. Scores have different meanings for different heads. An event margin is not a probability. Only a short tentative hint reaches generic adapters through their normal ephemeral prompt context. Fixed gallery matches are restricted to local Lite. Automatic familiarity requires an active Runtime or Lite binding. Do not enable perception for an external provider unless sharing this context is appropriate. Existing adapter logging and retention policies still apply. No independent Q4 request is added. The responding model handles jokes, irony and the final request in context. It can still miss them.

Check startup for missing model warnings. Test with at least two distinct WAVs that contain a second or more of speech, on an idle instance. The benchmark alternates the order of the two passes and fails on any difference in text or prosody.

```sh
python3 tools/bench_perception.py --output pairs.json sample-a.wav sample-b.wav
TEST_LITE_CLI="$LITE/src/cli.js" python3 -m pytest -q tests
python3 -m pytest -q tests/test_picture_track.py tests/test_perception.py
node --test tests/*.mjs
```

To roll back, unset the new SPARKLIVE and GLITTER options and recreate the two services using your original image tags. No pack manifest, database migration, identity binding or client update is required. Unsetting only SPARKLIVE_PERCEPTION suppresses the optional acoustic cues but keeps an explicitly loaded plan resident and leaves independent group policies in effect.

## Model credits

The optional readers use [Isocue Voice Emotion v0.1.0](https://huggingface.co/isocue/isocue-voice-emotion/tree/v0.1.0), [Voice RCS v0.2.0](https://huggingface.co/isocue/isocue-voice-rcs/tree/v0.2.0) and the advanced 16 kHz [3D-Speaker CAMPPlus](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced/summary) model exported for sherpa-onnx. Observe the separate model licenses and [RCS attribution](https://huggingface.co/isocue/isocue-voice-rcs/blob/v0.2.0/ATTRIBUTION.tsv). See the Glitter perception guide for encoder and training data credits.

## Field evaluation of familiarity

A voice-only similarity of 0.55 supports internal clustering. Reusing a name or notebook by voice alone requires at least 0.60. A previously paired, consistent face permits a voice score down to 0.48. Ambiguity and disagreement still suppress attribution. Do not interpret these scores as probabilities. Single-turn adaptation requires 0.55. Two distinct, consistent, committed voice samples within 60 seconds can refine a sparse unpaired cluster without exposing its identity on either turn. The conversation verifier trims quiet edges and uses up to four seconds of speech on the existing worker. The fixed gallery keeps its previous window. These are research settings evaluated on a small set of AMI meeting participants. A misheard introduction can persist even when different speakers are correctly separated.

## Person context and recall

The gateway sends evidence about the current speaker. It never sends an archive of personal statements. Runtime and Runtime Lite use the same speaker-context module. An unlabelled track can accumulate first-person claims. Giving a name later keeps the original key. Matching names, pets or topics cannot merge people. Face-only observations and uncertain matches cannot retrieve voice notes.

Lite holds the working context for a single bound conversation. Full Runtime keeps up to eight short self-reports per speaker separately in its entity's private hot memory. The admission rules recognize a limited set of English statements about preferences, pets, activities and work. Explicit requests for private treatment or forgetting clear this small collection for the recognized speaker. Normal transcript, relationship and notebook retention remain independent. For deletion, account for the entity's hot/speakers.json and its backups as well as the gateway's people directory. Never reuse a Runtime state directory for a different entity.

## Joining a group as a participant (experimental, Runtime Lite)

Run a separate local Lite gateway with both `SPARKLIVE_SHARED_CALL=1` and
`SPARKLIVE_CONFERENCE=1`. Use the matching Lite build and a bound avatar with the
People models installed. No enrolled roster is required. Open the web client
with `?seats=3` for three empty caller slots, or omit the query and let the row
grow. The count affects layout only. It does not limit recognition.

The gateway listens to a mixed microphone, keeps interim transcription and
waits for a committed turn before asking Lite to participate. The last voice
window may take up to 80 ms extra when recognition is behind transcription.
This mode suppresses the one-to-one greeting, speculative replies and lull
prompts. Do not enable personal tools in a room of untrusted speakers.

On an exclusive Lite call, `bridge.hello.conference` signals participation.
`call.speaker` carries a one-based call-local `caller` and `via`. A tentative
event can highlight an existing slot only. A committed event precedes
`user.transcript`. Its `introduced` is a self-report in that utterance and
`name` is a tentative association from recognition. Uncertain audio has no
caller number. No embedding, notebook key or probability is sent to the UI.
Clear the display at disconnect. A label does not authenticate anyone.
