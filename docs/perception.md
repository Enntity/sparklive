<!-- SPDX-License-Identifier: Apache-2.0 -->
# Live perception

Automatic familiarity is on by default for Runtime and Lite calls on the matched gateway. The gateway image includes a CPU laughter detector. Additional native vocal event and affect heads have separate switches. Calls retain the existing transcription interface, camera controls, interim captions, tools and VAD settings. The optional acoustic models run on the existing Glitter ASR stream or on bounded CPU workers. The gateway does not load CUDA or PyTorch. Use one gateway per privacy boundary.

## Matched build

The gateway and engine Dockerfiles pin matching Lite and Glitter commits. Rebuild both images before recreating the services. A persistent Runtime is a separate installation and must also support group listening. For a coordinated build use the following commands on a GB10 with Docker BuildKit. Set GLITTER and LITE to the checkout roots. The first command builds both images with automatic speaker recognition, face matching and CPU laughter detection. Only run the second command for advanced acoustic cues if you have the separate model weights. Set HEADS to that model directory and PACKS to your normal SparkLive packs directory. Use the offline compiler environment described in Glitter's tools/perception/README.md.

```sh
python3 tools/build_perception.py --glitter "$GLITTER" --lite "$LITE"
python3 "$GLITTER/tools/perception/prepare.py" "$HEADS" "$PACKS/perception" --download --compile --stream --voices
```

The optional prepare flags allow smaller deployments. Without flags only the 24 KiB intensity probe is installed. The compiler verifies hashes and never downloads a plan. Use the same TensorRT version as the engine. Run the compiler in an isolated environment. Do not store enrollment files inside a repository, the web root, packs, or a Docker build context.

For a trial with the optional acoustic heads, use separate ports and state from any live service. Set these values in the selected Compose environment, alongside your existing profile settings. The paths on the right are inside the containers.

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

Use the matched build above with the updated Runtime or Lite. No caller enrollment, gallery, shared-call setting, acoustic plan or extra model request is needed. For a source launch install the CPU dependencies from deploy/Dockerfile.gateway and run `python tools/people_models.py "$SPARKLIVE_PEOPLE_DIR"` before starting. Set that variable to a private model directory. The image defaults to `/opt/sparklive/people`. The installer verifies SHA-256 digests for all four models and the RCS license and credits. Provisioning requires access to the upstream releases. Review the separate model terms before distributing an image.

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

The bridge combines timestamped camera and audio cues for each turn. A camera stop revokes pending frames. Audio expires after four seconds and camera evidence after fifteen. Playback clears rolling sound state. One-to-one calls never wait for speaker jobs. Group calls give the final voice window up to 80 ms. No turn waits for a rolling request. Unknown versions, optional model failures and late cues do not block transcription. One extra read is possible only for empty, short, digitally padded final turns. A nonempty transcript always wins.

ACP receives version 1 sparklive/perception metadata alongside the existing sparklive/delivery string. Cue age is in milliseconds at prompt construction. Scores have different meanings for different heads. An event margin is not a probability. Only a short tentative hint reaches generic adapters through their normal ephemeral prompt context. Fixed gallery matches are restricted to local Lite. Automatic familiarity requires an active Runtime or Lite binding. Do not enable perception for an external provider unless sharing this context is appropriate. Existing adapter logging and retention policies still apply. One-to-one perception adds no independent Q4 request. The responding model handles jokes, irony and the final request in context. It can still miss them.

Check startup for missing model warnings. Test with at least two distinct WAVs that contain a second or more of speech, on an idle instance. The benchmark alternates the order of the two passes and fails on any difference in text or prosody.

```sh
python3 tools/bench_perception.py --output pairs.json sample-a.wav sample-b.wav
TEST_LITE_CLI="$LITE/src/cli.js" python3 -m pytest -q tests
python3 -m pytest -q tests/test_picture_track.py tests/test_perception.py
node --test tests/*.mjs
```

## Model credits

The optional readers use [Isocue Voice Emotion v0.1.0](https://huggingface.co/isocue/isocue-voice-emotion/tree/v0.1.0), [Voice RCS v0.2.0](https://huggingface.co/isocue/isocue-voice-rcs/tree/v0.2.0) and the advanced 16 kHz [3D-Speaker CAMPPlus](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced/summary) model exported for sherpa-onnx. Observe the separate model licenses and [RCS attribution](https://huggingface.co/isocue/isocue-voice-rcs/blob/v0.2.0/ATTRIBUTION.tsv). See the Glitter perception guide for encoder and training data credits.

## Field evaluation of familiarity

A voice-only similarity of 0.55 supports internal clustering. Reusing a name or notebook by voice alone requires at least 0.60. A previously paired, consistent face permits a voice score down to 0.48. Ambiguity and disagreement still suppress attribution. Do not interpret these scores as probabilities. Single-turn adaptation requires 0.55. Two distinct, consistent, committed voice samples within 60 seconds can refine a sparse unpaired cluster without exposing its identity on either turn. The conversation verifier trims quiet edges and uses up to four seconds of speech on the existing worker. The fixed gallery keeps its previous window. These are research settings evaluated on a small set of AMI meeting participants. A misheard introduction can persist even when different speakers are correctly separated.

## Person context and recall

The gateway sends evidence about the current speaker. It never sends an archive of personal statements. Runtime and Runtime Lite use the same speaker-context module. An unlabelled track can accumulate first-person claims. Giving a name later keeps the original key. Matching names, pets or topics cannot merge people. Face-only observations and uncertain matches cannot retrieve voice notes.

Lite holds the working context for a single bound conversation. Full Runtime keeps up to eight short self-reports per speaker separately in its entity's private hot memory. The admission rules recognize a limited set of English statements about preferences, pets, activities and work. Explicit requests for private treatment or forgetting clear this small collection for the recognized speaker. Normal transcript, relationship and notebook retention remain independent. For deletion, account for the entity's hot/speakers.json and its backups as well as the gateway's people directory. Never reuse a Runtime state directory for a different entity.

## Joining a group

Set `SPARKLIVE_CONFERENCE` in the gateway environment.

| Value | Behavior |
| --- | --- |
| `auto` (default) | Start one-to-one. Switch for the rest of the call after distinct introductions on two tracks or two voices each recurring in the last twelve turns. |
| `1` | Start listening immediately, including during introductions. Use for a known group. |
| `0` | Keep one-to-one turn-taking. |

This requires a registered Runtime or Lite advertising `groupListening` and
automatic familiarity. Use a local Glitter language model for the floor
decision. A clear leading address goes directly to the mind. Ambiguous
questions and potential planning conflicts get one short, tool-free local
vote with a 1.3 second deadline. If the vote fails, the participant stays
quiet. A warning has a 20 second cooldown. Incoming speech can interrupt it.
The gateway suppresses speculative replies and lull prompts during a group
call. A turn already drafted as a group becomes apparent can still finish.

Lite and Runtime receive the same versioned observation and keep bounded
working context per anonymous speaker. Listening produces no tool action or
reply. Only Full can promote a qualifying self-report to private speaker
memory. Direct requests can still use previously authorized tools. Disable
personal tools in rooms of untrusted speakers.

The web page shows call-local seats once a group is detected. For a known
group use `?seats=3` to start with three empty slots. The layout does not
supply evidence. `bridge.hello.conference` indicates an initial group.
A committed `call.speaker` can also open the row later. It carries a one-based
`caller`, channel `via`, and optional self-report `introduced` or tentative
`name`. Interim events highlight only existing seats. Unknown voices have
no seat. The UI receives no biometric vector, storage key or probability.
Mixed speech can still cause missed turns or uncertain names. This is a
single mixed microphone without source separation.

## Deployment controls

* `SPARKLIVE_PEOPLE=0` disables automatic familiarity and its group policy.
* `SPARKLIVE_PERCEPTION=0` disables sound and affect cues. In the default
  image, registered calls with familiarity use the pinned Isocue RCS reader.
  Its license and credits are in `/opt/sparklive/people/RCS-LICENSE` and
  `RCS-ATTRIBUTION.tsv`. Explicit model directories take precedence.
* The advanced heads require separately supplied weights. Building from
  Git alone does not install a sigh or affect classifier. A model score
  is evidence for the responding mind, never a diagnosis or ground truth.
* For rollback, retain both previous images and the previous Runtime revision.
  Stop the test call, restore those versions and recreate the services.
  Switching off recognition leaves existing state in place.
