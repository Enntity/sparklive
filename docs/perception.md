<!-- SPDX-License-Identifier: Apache-2.0 -->
# Live perception

This is an opt-in extension for a trusted SparkLive installation. Ordinary calls retain the existing transcription interface, camera controls, interim captions, tools, memory policy and VAD settings. The optional acoustic models run on the existing Glitter ASR stream or on bounded CPU workers. The gateway does not load CUDA or PyTorch. Use one gateway per privacy boundary.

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

## Groups and privacy

SPARKLIVE_SHARED_CALL=1 enables short group replies and suppresses persistent personal memory in Runtime Lite. It also permits a rate-limited English request to repeat when substantial voiced speech has no usable words and no recent sound event. Tools and camera access still follow the existing host permissions. Only enable tools suitable for everyone in the room.

SPARKLIVE_GROUP_TIMING=1 independently starts eager work after 100 ms and disables interim reads. The ordinary commit timer and clause checks are preserved. Leave this unset if you want interim captions. Direct gateway launches can still override SPARKLIVE_VAD_EAGER_MS, SPARKLIVE_VAD_COMMIT_MS and SPARKLIVE_INTERIM_STT.

Both matching modes require an opted-in shared call, SPARKLIVE_PERCEPTION, SPARKLIVE_PERCEPTION_DIR, voice.onnx and the local Runtime Lite call owner. Use SPARKLIVE_ANONYMOUS_VOICES=1 for up to eight ephemeral labels. Uncertain matches may be left unlabelled or split into separate speakers. Hangup and clear-history discard these references. For named matching, use a permissioned gallery instead. Every caller on this installation may hear a matched name. Keep it off on public endpoints.

Administer the gallery offline. Use a trusted owner account, Python with ONNX Runtime, kaldi-native-fbank and NumPy, three to eight distinct mono 16 kHz PCM16 WAVs per consenting speaker and short first-name labels. Use a separate private state folder for each deployment. The CLI stores normalized vectors in a mode 0600 file. These are sensitive voiceprints. The operator controls access, backup retention, withdrawal and deletion of the original samples.

```sh
python3 tools/voices.py "$STATE/voices.json" enroll Alex a.wav b.wav c.wav --models "$PACKS/perception" --consent
python3 tools/voices.py "$STATE/voices.json" list
python3 tools/voices.py "$STATE/voices.json" forget Alex
```

Set SPARKLIVE_VOICE_GALLERY=/state/voices.json for named matching. Restart the gateway after any edit. Named galleries take precedence over anonymous matching. Do not authorize actions, unlock tools or select personal notebooks with a voice match. Conversation history within a group is shared. This verifier considers a recent speech window and can abstain. It does not separate overlapping speech or assign every word to a speaker.

## Runtime behavior and checks

The bridge combines timestamped camera and audio cues for each turn. A camera stop revokes pending frames. Audio expires after four seconds and camera evidence after fifteen. Playback clears rolling sound state. The gateway never waits for a speaker job or a rolling request before answering. Unknown versions, optional model failures and late cues do not block transcription. One extra read is possible only for empty, short, digitally padded final turns. A nonempty transcript always wins.

ACP receives version 1 sparklive/perception metadata alongside the existing sparklive/delivery string. Cue age is in milliseconds at prompt construction. Scores have different meanings for different heads. An event margin is not a probability. Only a short tentative hint reaches generic adapters through their normal ephemeral prompt context. Named matches are restricted to local Lite. Do not enable perception for an external provider unless sharing this context is appropriate. Existing adapter logging and retention policies still apply. No independent Q4 request is added. The responding model handles jokes, irony and the final request in context. It can still miss them.

Check startup for missing model warnings. Test with at least two distinct WAVs that contain a second or more of speech, on an idle instance. The benchmark alternates the order of the two passes and fails on any difference in text or prosody.

```sh
python3 tools/bench_perception.py --output pairs.json sample-a.wav sample-b.wav
TEST_LITE_CLI="$LITE/src/cli.js" python3 -m pytest -q tests
python3 -m pytest -q tests/test_picture_track.py tests/test_perception.py
node --test tests/*.mjs
```

To roll back, unset the new SPARKLIVE and GLITTER options and recreate the two services using your original image tags. No pack manifest, database migration, identity binding or client update is required. Unsetting only SPARKLIVE_PERCEPTION suppresses cues but keeps an explicitly loaded plan resident and leaves independent group policies in effect.

## Model credits

The optional readers use [Isocue Voice Emotion v0.1.0](https://huggingface.co/isocue/isocue-voice-emotion/tree/v0.1.0), [Voice RCS v0.2.0](https://huggingface.co/isocue/isocue-voice-rcs/tree/v0.2.0) and the advanced 16 kHz [3D-Speaker CAMPPlus](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced/summary) model exported for sherpa-onnx. Observe the separate model licenses and [RCS attribution](https://huggingface.co/isocue/isocue-voice-rcs/blob/v0.2.0/ATTRIBUTION.tsv). See the Glitter perception guide for encoder and training data credits.
