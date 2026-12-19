<!-- SPDX-License-Identifier: Apache-2.0 -->
# Nova · Tier 2 Studio Pack

<img src="nova.png" width="184" alt="Nova, a white and gold robot with a cyan smile">

**[Download nova.tar (1.2 MiB)](https://raw.githubusercontent.com/Enntity/sparklive/main/examples/studio-pack/nova.tar)** · [Studio manifest](manifest.json) · [Legacy manifest](manifest.legacy.json) · [Compilation guide](../../docs/AVATAR_STUDIO.md#compile-a-studio-pack)

Nova is a small working example of the files you give SparkLive. The portrait and motion are original 3D renders. The 5.6-second voice sample is synthetic speech from eSpeak NG. Use your own portrait, matching footage and voice for a production avatar. An identity LoRA is optional.

```text
nova-avatar/
├── manifest.json
├── identity/home.png
├── voice/reference.wav
└── clips/
    ├── idle-warm.mp4
    └── nod.mp4
```

The archive contains one manifest. Its paths are relative to the folder that holds it. The two silent, 512 × 512 MP4s run at 25 fps. Nova breathes and blinks for 3.84 seconds in the idle, then returns to the portrait. The nod lasts 1.92 seconds and plays once when requested. The two clips start and end on the same frame.

## Try it without a GPU

From a current SparkLive checkout, run the following with Python 3.10 or newer.

```bash
python3 tools/compile_entity_pack.py --check --pack examples/studio-pack/nova.tar
```

You should see `[nova] Source files OK: 2 clips, voice=yes`. This checks the manifest and file paths. It doesn't load models or encode media.

## Make your own

1. Extract the archive with `tar -xf nova.tar`. Give the avatar a unique `entityId` and a `displayName` in `nova-avatar/manifest.json`.
2. Replace the PNG and both videos. Use the same framing throughout. Start and end each video in the portrait pose so the next clip can follow it cleanly.
3. Replace the WAV with 5–15 seconds of clean speech you have permission to use. Put the exact spoken words in `voice.refText`.
4. Check the edited folder with `python3 tools/compile_entity_pack.py --check --pack nova-avatar`. To share it, run `tar -cf my-avatar.tar nova-avatar` from its parent directory.

For a new pack, use [`clips`](manifest.json). Older packs can keep [`idle` and `emotions`](manifest.legacy.json). To try the older layout, save the legacy example as `manifest.json` in a fresh copy of the extracted folder. Both examples point to the same media. See the [field guide](../../docs/AVATAR_STUDIO.md#source-manifest) for playback options.
