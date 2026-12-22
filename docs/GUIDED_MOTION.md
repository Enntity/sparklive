<!-- SPDX-License-Identifier: Apache-2.0 -->
# Local guided motion for Avatar Studio

Start with a [Studio source pack](AVATAR_STUDIO.md) containing a home portrait and a voice. Both manifest formats work. Use a square, centered head-and-shoulders view with a visible collar, distinct background and relaxed mouth. Check `framing.faceCrop` first. A full-frame portrait uses `[0,0,1,1]`. The legacy default crops into the center.

This optional CLI workflow generates four listening idles, a nod and a head shake. It also accepts existing footage from other generators. The browser's prompt-based motion forge remains available.

### How Studio picks the home frame

On a fresh portrait source, `guided prepare` with a listening idle films one extra LTX listening take. Studio selects a frame from the free performance, before the return. The new frame becomes the common reference for idles, gestures, transitions and the compiled bank. This reduces the change in texture between the moving video and the still portrait. Review the eyes, hair and face in `WORK/input/studio-reference.png`. The source manifest records the seed, selected frame, time and hashes in `studio_reference`. The calibration video stays in `WORK/calibration/` and never enters the reel.

No extra take runs for existing clips, a compiled pack, a source with a selected reference, or a gesture-only job. Pass `--reference source` to keep the supplied home unchanged. A failed selection stops the build so you can check the crop and try another seed. To deliberately change an existing pack's home, start from the original portrait and rebuild all motions together.

For a full seven-clip preview, add `--clips idle-warm idle-warm-b idle-warm-c idle-warm-d nod head-shake laugh` to the prepare step under **Make a pack**. The preview alternates the four idles with a nod, head shake and laugh at 25 fps.

## Rebuild listening clips with the Studio engine

Run this on the engine host with the local LTX-2.5 motion forge and prompt encoder available. Use the Studio Python environment with NumPy, PyAV, Pillow and OpenCV installed. The scratch directory must be visible to Glitter. If you use a container, mount it at the same absolute path. Set `SOURCE` to your Studio folder or source archive. Start with unused work and output directories.

```bash
ENGINE=http://127.0.0.1:8791
python bin/sparklive guided prepare --pack "$SOURCE" --work listener \
  --glitter-url "$ENGINE" --clips idle-warm idle-warm-b idle-warm-c idle-warm-d
python bin/sparklive guided finish --work listener --output listener-pack --source-only
```

This runs the browser's Studio recipe on the cropped portrait. LTX generates the whole movement, including hair, clothing and breath. Preparation requests isolated takes and records each verdict in `idle-takes.jsonl`. For [adaptive cuts](AVATAR_STUDIO.md#choosing-the-cut), compare `performance_frames` with `free_frames` to see how much was kept. A second return attempt reuses the same performance. The source manifest keeps the take history for each filmed idle, including after a partial rebuild. No depth weights, guide renderer or service switch are needed for these clips. Finish checks the joins with retained clips and writes a preview and source archive. Omit `--source-only` and supply `--glitter-url "$ENGINE"` to compile on a Studio engine with both encoders. Source packs are reusable across versions. Start a new work directory when upgrading from the older depth-based idle recipe.

### Resume an interrupted build

If filming stops after Studio has written `WORK/filming.json`, repeat the same `guided prepare` command with `--resume`. Keep the original source, work folder, seed, clip order, reference option and prompt. Studio checks the source files, selected frame, prompt and completed videos against their hashes. It keeps accepted clips and the frame selection, moves incomplete takes aside and starts missing performances with fresh seeds. Rejected takes remain in the review history. An audition cannot resume.

If the connection drops mid-take, the server may still be rendering. Wait for that job to finish or recover the engine before resuming. Studio gives the new request its own export path so a late response cannot replace the resumed take.

A failed calibration produces no checkpoint. Check the portrait and start in a fresh work folder. Once `prepared.json` exists, resume at `guided render --resume` with the same renderer and LTX pack. Only missing or rejected gestures need another render. A new pack still goes through all normal motion and transition checks.

## Install gesture tools once

Use the Linux CUDA/TensorRT build of Glitter with the `ltx25-22b-nvfp4` pack, its prompt encoder and the 512×512 video plans. Build the matching offline executable from an already configured Glitter checkout. The Studio engine needs FlashHead clip encoding and the voice encoder for compilation. Use a separate Python 3.12 environment so these authoring dependencies stay out of the call server.

Run from the SparkLive checkout. Set `GLITTER` to the Glitter source directory and `PACKS` to your installed model directory.

```bash
cmake --build "$GLITTER/build" --target glitter-guided-motion -j4
python3.12 -m venv .venv-guided
source .venv-guided/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r studio/guided/requirements.txt
mkdir -p "$HOME/.cache/sparklive-guided"
CACHE="$HOME/.cache/sparklive-guided"
git clone https://github.com/Lightricks/LTX-2.git "$CACHE/LTX-2"
git -C "$CACHE/LTX-2" checkout c3a7efb18256cba2d76cc32f5b47811d7c9ad642
export PYTHONPATH="$CACHE/LTX-2/packages/ltx-core/src${PYTHONPATH:+:$PYTHONPATH}"
python bin/sparklive guided setup --models "$CACHE/models"
```

The tested torch build uses CUDA 13.0. Use a CUDA build compatible with your device. Setup checks SHA-256 for every download, including the two byte ranges containing the header and video encoder. A server ignoring byte ranges is rejected. Weights come from [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small), [Union Control](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control) and [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3). Review their terms before use. The exported pack contains no model weights. Preparation and rendering use local inference.

## Make a pack

Set `SOURCE` to a clean, trusted source folder or tar archive. Only include material intended for the output, since Studio preserves auxiliary files and voice registers. Set `SCENE_CACHE` to the engine's scene cache on the host. Use a new scratch directory and a new output directory for each build.

```bash
ENGINE=http://127.0.0.1:8791
python bin/sparklive guided prepare --models "$CACHE/models" \
  --pack "$SOURCE" --work work-01 --glitter-url "$ENGINE" \
  --prompt-cache "$SCENE_CACHE/ltx_prompts"
python bin/sparklive guided render --work work-01 \
  --ltx-pack "$PACKS/ltx25-22b-nvfp4" --renderer "$GLITTER/build/glitter-guided-motion"
python bin/sparklive guided finish --work work-01 --output take-01 --glitter-url "$ENGINE"
```

1. **Prepare** snapshots the source, films the requested listening clips with Studio and creates depth guides only for the nod and head shake. For gestures, a cached `--prompt gesture.glit` from the same model can replace `--prompt-cache`. For a fully offline prepare step, also pass `--clips nod head-shake`. The default seed is 12917. Keep the portrait, crop, model build, seed and review file together to reproduce a build.
2. **Render** uses a separate CUDA process for gestures. Skip it for an idle-only build. On a memory-constrained machine, drain calls and pause the engine between prepare and render, then restart it before finish. No service is stopped by the CLI. Studio reviews each take and retries only failed IDs with a new seed. The default limit is three takes per clip. Set `--attempts 1` for a single pass, or run render again with `--resume` to keep successful clips and retry misses. The adapter applies to the offline process only. Scratch space includes raw RGB, guides and a packed adapter. Allow several GB.
3. **Finish** reviews motion before and after easing the quiet edges onto a shared portrait. It checks for held poses, blink-only idles, head and shoulder movement, direction, framing, return and abrupt cuts. Every decoded last frame must match every first frame and the shared portrait at 35 dB PSNR or better. These checks cannot certify realism. Inspect `preview.mp4` at normal speed and review `review.json` before distribution.

For new portrait takes Studio compares the original three-frame return
with longer six- and eight-frame returns when motion stops abruptly.
Only a meaningful reduction in the peak change of velocity qualifies.
Studio checks every additional interval after encoding and can revert to
the original return from the same take. Imported footage keeps its existing
repair rules. No additional model run is needed for this comparison.

The preview uses the call gateway's motion matcher. In `review.json`,
`transitions` lists the successive clips, whether the matcher ran a
correction and the peak change in velocity on entry before and after
correction. Values use the 85th percentile of optical flow changes in
the portrait region in pixels per frame squared at 512 resolution.
The original decoded endpoint checks still run on every pairing.
A live interruption can start much farther from the home pose than
the cuts in this preview. Review a call as well as the pack.

The output includes `source/`, `source.tar.gz` and compiled `banks/`. Each clip runs at 25 fps in multiples of 24 frames. The preview alternates idles with actions. There are no fades between clips. Use `--source-only` to finish without an engine. If compilation fails, the reviewed export remains available. Compile it later on a Studio engine that supports `/v1/live/encode_clip` and `/v1/audio/encode`.

```bash
python tools/compile_entity_pack.py --pack take-01/source.tar.gz --check-motion
python tools/compile_entity_pack.py --pack take-01/source.tar.gz --glitter-url "$ENGINE" --out-dir take-01/banks
```

### Compare a specific video with a reconstructed portrait

To supply your own listening take or test the VAE alternative, start both from the same original Studio source without clips or banks. Studio copies the source, preserves the original portrait and voice, and sets the new home's crop to the full 512 × 512 frame. Find the method and hashes under `studio_reference` in each new manifest. These explicit references skip automatic selection.

* **Video frame** needs a matching square LTX listening take at the same crop, ideally an unblended take at 25 fps. Studio skips the first eight and last twelve frames. It ranks the remaining frames by resemblance to the portrait, eye area, local movement and detail. Check the chosen expression and identity yourself. The score is a visual heuristic.
* **VAE** runs the cropped portrait once through the LTX video encoder and decoder. This requires a build of the guided renderer with the `reference` command. It uses no diffusion or extra filmed take.

```bash
LTX="$PACKS/ltx25-22b-nvfp4"
RENDERER="$GLITTER/build/glitter-guided-motion"
python bin/sparklive guided reference --pack "$SOURCE" --output from-frame --video listening.mp4
python bin/sparklive guided reference --pack "$SOURCE" --output from-vae \
  --ltx-pack "$LTX" --renderer "$RENDERER"
for src in from-frame from-vae; do
  python bin/sparklive guided prepare --audition --seed 12919 --pack "$src" \
    --models "$CACHE/models" --work "$src-test" --glitter-url "$ENGINE" \
    --prompt-cache "$SCENE_CACHE/ltx_prompts"
done
# On memory-constrained hosts, free the Studio engine's GPU memory before render.
for src in from-frame from-vae; do
  python bin/sparklive guided render --work "$src-test" --ltx-pack "$LTX" --renderer "$RENDERER"
done
```

Watch both `audition.mp4` files at 1×. Each contains one listening performance and one guided nod at 25 fps. With adaptive cuts Studio requests a compact performance. Glitter can try another return from the same footage, so the join time can differ. Studio never substitutes a new seed in an audition. A failed take stays visible for diagnosis. Check `audition.json` for misses and raw footage before judging the transition. Auditions cannot be finished into packs. To build, use the preferred source folder in a fresh normal prepare step.

### Repair existing transitions

Run this locally with NumPy, Pillow, PyAV and `opencv-python-headless`. Supply the source directory, an extracted avatar folder with its MP4 clips, or a source tar archive. Use an unused output path outside the input. A compiled bank alone lacks the source frames.

```bash
python bin/sparklive guided repair --pack "$SOURCE" --output repaired --source-only
python tools/compile_entity_pack.py --pack repaired/source.tar.gz --check-motion
```

Watch `repaired/preview.mp4` at 1×. Review the before and after measurements, edge scores and all directed joins in `repaired/review.json`. This leaves the input and active bank untouched. To also compile, replace `--source-only` with `--glitter-url "$ENGINE"`. An existing compiled bank and its checksums from a distributed Studio bundle are excluded from the new source.

Studio keeps compatible clips with clean edges byte for byte. Near-duplicate frames at a clip boundary trigger a check for old fades. Studio removes the affected edge frames, aligns small differences with optical flow and distributes missing samples over the moving edges. The central action stays at 1×. A mismatch, abrupt jump or remaining hold fails review. Repair cannot recover detail lost to a long dissolve or correct an unrelated pose. Regenerate the affected ID if review fails. As with finish, `--skip-rejected-imports` explicitly omits rejected clips.

The current depth-guided nod and shake use the first 72 of 89 generated frames. That keeps the action at the original speed and leaves a short return instead of padding the quiet tail to 96 frames. For newly filmed adaptive idles and laughs, the engine targets the final frame and Studio checks the uncorrected take before applying one correction. No motion estimation runs during calls.

### Replace a single take

Pass `--clips idle-warm-b --seed 7301` to prepare and use the previous export as `--pack`. The other IDs are retained if they pass review. Compatible H.264 clips with matching bookends can be retained byte for byte. Any failed import stops the build by default. To intentionally omit failed imports pass `--skip-rejected-imports` to finish and check the rejection list. If a guided clip exhausts its attempts the build stops. Check `takes.json` in the work directory for the seed and reason for each rejection. The input and active banks remain untouched.

Use `python bin/sparklive guided prepare --help` for the supported IDs. The current guide assumes a stationary, centered portrait. Long hair covering the collar, strong occlusion, non-frontal poses and extreme proportions can confuse depth or motion estimates. Check the eyes, jaw, neck, silhouette and background in the preview.

### Film a fresh laugh

The browser and CLI use the same standard laugh. On engines with [adaptive cuts](AVATAR_STUDIO.md#choosing-the-cut), Studio chooses the cut from the generated performance and gives the laugh 47 to 63 frames to return. Older engines use a 57-frame opening and a 63-frame return. Studio checks the face on both sides just before the last ten frames blend into the portrait. This catches a double exposure that a perfect final frame can hide. The result can be a quiet smile or a larger laugh. Review the performance in context.

```bash
python bin/sparklive guided prepare --pack take-01/source --work work-02 \
  --clips laugh --seed 7301 --glitter-url "$ENGINE"
python bin/sparklive guided finish --work work-02 --output take-02 --glitter-url "$ENGINE"
```

For nods and head shakes, Studio estimates depth relative to the center of the face. This helps when a shoulder is closer to the camera. If the first nod lacks a clear dip and recovery, the next attempt uses a stronger pitch with less sideways tilt. Both guides use the same timing and acceptance checks. The selected guide and seed for each attempt appear in `takes.json`. Re-run prepare in a new directory to enable the alternate guide on an older project.

### Share a selection

Bundle one or more finished directories after compilation. Each must contain `source/`, `banks/`, `review.json` and `preview.mp4`. Keep each build together. The exporter compares clip IDs and lengths but cannot detect a different recording of the same length. Check the source manifest, review records, voices and persona for material you want to share. The optional `--minds /path/to/minds.json` reads only the selected avatars' persona text for export. Each selected avatar must have a nonblank persona in an explicit profiles file. Omit the file to use the source persona. Studio warns when a media-only pack has no persona.

```bash
python bin/sparklive guided bundle --output avatars.zip take-02 another-finished-pack
unzip avatars.zip -d avatars
cd avatars
python3 install.py --state-dir /path/to/deploy/state --check all
python3 install.py --state-dir /path/to/deploy/state all
```

Only run installers from trusted sources. Checksums detect damaged files, not who sent them. Stop Studio before installing. Use the same runtime bindings environment as the server and pass `--banks-dir` if the server uses a custom bank directory. Replace `all` with individual avatar IDs to install a subset. The installer checks for conflicts, adds local direct-chat profiles and copies the selected packs. Studio adopts their compiled banks at startup. No runtime identities or service credentials are provisioned. The preview movies play the motion clips at 25 fps without audio.
