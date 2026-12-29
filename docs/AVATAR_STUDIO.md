<!-- SPDX-License-Identifier: Apache-2.0 -->
# Avatar Studio — Cold-Start Avatar Pack Guide

SparkLive builds a new live 25 fps voice + video avatar from a face and a voice, on the box, with no cloud service. Build time depends on the hardware and installed models. Much of it goes into filming the avatar's idle and gesture clips.

In the browser the studio is four steps in one room: **Face** (describe someone or drop a photo), **Voice** (pick, describe one and roll again, record your own by reading a line aloud, or upload a recording), **Mind** (the name, manner and brain this face is for; see `docs/CONNECTING_BOTS.md`), and **Meet**, which builds the avatar, films the core idle and gesture clips from the portrait when a motion model is loaded, and turns the page into the call. More clips can be made from the ✦ drawer during a call. Making a clip there shows the sentence it is filmed from, to keep or rewrite, and a clip the studio made can be deleted. Describe a person, an animal, a puppet or anything else, in any language and style. The engine's mind makes a portrait for a call out of it, a little different for each of the three. A person is a photo unless you say otherwise. The tiers below describe what is built and the command-line equivalents.

---

## Choose a backdrop before filming

Keep personality in the face, styling and voice. A window, moving water, a detailed room or even out-of-focus lights can change from clip to clip. Use a centered portrait on a plain, evenly lit studio backdrop. Describe the subject and clothing in your prompt. Studio requests charcoal by default unless you name a background or backdrop.

From **Face**, select an uploaded or generated portrait, choose a color and click **Try backdrop**. This adds a separate candidate. Select the original thumbnail again before trying a second color to avoid editing an edit. Check the hairline, facial features, expression and clothing before continuing. The model can change them. A green screen is an opaque green image and will stay visible in the call.

The same edit is available from the SparkLive checkout with a local engine supporting reference images, such as Qwen-Image 2.1 Turbo. Use a square portrait at least 256 pixels wide. Start with the original home image. These commands only write new PNG files.

```bash
python bin/sparklive backdrop --glitter-url "$ENGINE" --image home.png --color slate --output slate.png
python bin/sparklive portrait-edit --glitter-url "$ENGINE" --image slate.png --seed 42 \
  --prompt "Add small polished silver circuit traces at the temples." --output detail.png
```

The backdrop colors are charcoal, pearl, slate, stone, teal and green. Without `--seed` each run picks a new one. Backdrop checks for remaining texture on both sides of the frame. The guided workflow warns about busy source portraits. Its clip reports include `backdrop_detail` and `backdrop_drift`, measured in grayscale levels across the quieter side above shoulder height. They can miss central objects and single-sided motion. Review the actual clips before shipping. A changed portrait needs a new set of matching motion clips.

## Make it real

**Make it real**, on the same step, turns a rendered or drawn portrait into a photograph of the same character: real skin, hair and cloth, with its face, colors and markings kept. It is painted at 1024 pixels in 16 steps, about 20 seconds on a DGX Spark, and is added as a separate candidate. An engine that stops at 8 steps leaves the skin smoother. Try another seed if a detail was lost.

```bash
python bin/sparklive portrait-real --glitter-url "$ENGINE" --image home.png --output real.png
```

## Tier 0 — Face and voice (100% local)

Provide either your own assets or let Glitter generate them on-demand:

1. **Portrait (`identity/home.png`)**:
   - Upload any clear, front-facing head-and-shoulders photo (PNG/JPG), **or**
   - Enter a portrait description in **Avatar Studio (`/studio`)** to generate one locally with the engine's image model, loaded on demand (Qwen-Image-2.1-Turbo in our stack; a `flux2-klein-4b` pack works too).
2. **Voice Seed (`voice/reference.wav`)**:
   - Upload a recording of one person speaking for 5 to 25 seconds, without music. The page takes any audio file the browser can play and needs no transcript: the engine hears the words itself. The API and the command line take a WAV. **Or**
   - Click **Roll New Voice Seed** to mint fresh synthetic 44.1 kHz voices locally via Drama 3 until you find one you like.
3. **Calibrate the voice**
   - Studio keeps the main voice as `warm`. It auditions eight moods on new lines and saves the results in the pack. This runs during the build by default. Set `mint_registers` to `false` to skip it.
4. **Compile & Hot-Register**:
   - Compiles `<slug>_wander_bank.safetensors`, `<slug>_wander_manifest.json`, and `<slug>_voice_ref.json` via `tools/compile_entity_pack.py` and hot-registers the avatar with `/v1/live/register_entity` — **zero server restart required**.

### How Studio films motion

On a fresh browser build with an LTX-2.5 engine advertising `motion_forge`, `adaptive_cut` and `studio_landing`, Studio first looks at the mouth. The home picture is the face an avatar comes back to between its moves, so a laughing portrait is repainted with closed lips. Then it films one listening take. It picks a frame close to the original expression from the moving part, before the return. The selected image becomes `identity/home.png` for the live anchor and subsequent clips. The local build keeps the input in `identity/original.png` and records the frame and seed in the manifest. The calibration take is never played. This costs one extra take during authoring and adds no call-time model work.

The same selection runs with `create --local-motion` and new [guided listening builds](GUIDED_MOTION.md). Use `--reference source` to retain the supplied portrait. Existing packs and partial motion rebuilds keep their home frame.

For repeatable listening idles, nods, head shakes, laughs and installable ZIP exports, use the [guided motion CLI](GUIDED_MOTION.md). It can preserve existing footage, replace individual takes and check every decoded transition before building a new bank.

In the browser’s LTX-2.5 forge, every standard idle and gesture starts from the portrait. The first pass has **no target end frame**. The second pass continues from the first pass’s actual motion and returns to the portrait.

Gestures of the hands are filmed another way: the wave, the thumbs-up, the peace sign, the shrug, the looks at a phone and every move in your own words. The film model rarely gets a hand right from words, and a hand it has to put away at the end melts. So Studio paints the gesture at its height from the portrait and films through that painting, exactly as it does for a gesture [learned on a call](#learned-gestures). The last pass takes the hands down again. Moves of the head and the face, which no still picture shows, stay with the two passes above. So does everything in a hand-made pack whose bank takes no clips.

### Choosing the cut

With an LTX-2.5 engine advertising `capabilities.adaptive_cut`, the browser and guided CLI choose the exit after filming a standard listening idle or laugh for a compiled bank. Studio generates 249 frames for listening or 185 for a laugh. It compares possible cuts every eight frames, favoring slow movement near the opening pose. The laugh gets extra time to settle after the peak of an expression.

The return starts from the two motion latents ending at the chosen cut. Only the return targets the portrait. Studio scores the join and landing on the raw video. If either is weak, it can try a different cut at least 24 frames away, using the same performance. The completed clip fits whole 24-frame playback chunks. The finished length varies. Check `review.takes` for the generated length (`performance_frames`), retained length (`free_frames`), `return_frames` and `return_attempts`.

With `capabilities.studio_landing`, Studio asks for a generated return toward the portrait. It checks the raw pose, framing and motion, removes holds and checks the decoded cuts. Only neighboring samples within a take can be interpolated when fitting whole playback chunks. The compiler supplies the shared opening from the selected portrait. Guided assembly reuses compatible finished takes unchanged. Review `raw_quality`, `raw_endpoint_db` and `quality` in the take history. Older engines keep the previous forge timing.

On engines with `studio_landing`, a failure to hold framing, stay quiet or settle back at the portrait switches the next attempt to 105 frames. A weak or blink-only performance gets another full-length chance. After two misses all adaptive retries use the shorter performance. Studio still chooses the cut after filming. Custom directions, tightly timed gestures and older engines keep their existing timing. The guided nod and head shake continue to use depth guides. This processing happens during authoring and adds no work to calls.

A crisp studio portrait alone is easily taken for a photograph: the film model slowly zooms in on it, and nobody moves. So with an engine that advertises `posed_cut`, Studio first paints the avatar a moment later, in the same framing with the head tilted, turned or leaning back, and the film goes through that picture on its way. The painting is measured before anything is filmed: one that zooms, hardly moves or moves too far is painted again. Each of the four quiet performances starts with another pose.

Which words keep a portrait still differs from one to the next. Studio has a few directions for standard listening idles and uses the one with the best record on this portrait for both passes, across its clips. Without `posed_cut`, to limit a push toward the camera during the return, it can use a fixed two-pass shot with 41 + 55 or 57 + 63 frames. The first pass is still free to move. The second targets the final visible frame. See `short_bridge` and `direction` in the take history. If short returns repeatedly fail, Studio can revisit a previously successful adaptive direction with fresh seeds.

A motion jump confined to the return can trigger a second alignment from the raw take over the last six frames. Studio checks all six intervals against the same cutoff, keeps the original frame count and rejects holds or failed face alignment. If that fails, or the start is abrupt or either end waits, the way out and the way home are played at an even pace, still slightly moving where the next clip takes over. Only then is the take rejected.

**Rest and accents**

- **Rest** cycles through four quiet performances in shuffled order. A blink alone is insufficient. Studio checks the lower face and shoulders, rejects freezes and caps zoom at 3%. A camera takes the head and the shoulders along together, so only what both grow or shrink by counts. Bright hair and textured clothing can change many pixels during a small turn. For large appearance changes, Studio also checks how quickly the face shifts over six frames, how far the head turns and how close the face gets to its starting point before the blend.
- **Accents** are the moves: a deep breath, an easy shrug, a natural shift, and each mood's own performance. One follows each run of rest, never two back to back, taken from a shuffled bag of their own.

### Directing a listening nod

The LTX listening nod lasts 1.92 seconds at 25 fps. Studio gives the model 17 frames to start a single nod freely and 31 frames to return. Only the return pass targets the portrait. Its local home target is frame 31, including the carry from the first pass. The final ten frames ease onto the portrait. No frames play in reverse.

The standard direction is “The person nods yes once in answer to a question. The chin dips down clearly and lifts back up, eyes on the viewer, lips closed.” Studio appends “Static camera, same framing and lighting throughout.” The short first pass limits how far the head can drop. With a longer take, the same words can produce a bow.

A retry keeps the cue and timing and changes the seed. A custom direction uses your words and the engine’s usual gesture duration, so there is room for a slower or repeated action. Preview at normal speed to judge the expression. A measured dip can still look like looking down. The Wan fallback keeps its own direction and timing.

### Automatic motion review

Studio reviews the decoded video before adding it to the bank. This runs locally while building the pack and adds no work to a call.

- **Performance.** Studio tracks the upper face, lower face and shoulders before the final easing frames. Idles need movement beyond the eyes. A nod needs both sides of the face to dip and recover together, with movement relative to the shoulders. The dip must cover at least 2% of the frame height and dominate sideways travel and tilt. Studio adds the larger of those two movements to the dip and rejects totals above 15% to limit bows. A head shake needs two sideways beats, with reversal strength at least 40% of the total horizontal range. A still interval of a second also fails review. Studio checks for much shorter holds at the edges of finished clips.
- **Return.** Studio checks the distance from the starting pose on the raw take and compares the decoded first and last frames at review resolution. The seam must reach 35 dB PSNR. For nods and head shakes, the estimated head displacement on the raw take must be within 3% of the frame and estimated zoom within 4.5%. Rest clips have tighter limits on framing and excursion than accents. For textured portraits Studio checks both cheeks and the center of the face. On clips of at least 192 frames it can also verify the return directly against the opening pose and backwards through the return window. This avoids rejecting a slow lean on accumulated tracking error alone. The framing, pre-blend residual and freeze checks still apply.
- **Sight.** The engine looks at six moments of a standard clip that passed the measurements. Nobody else may be in the picture, the avatar keeps facing the camera, and in an idle the hands stay down. A cartoon can scratch its ear without moving more than a person would. A laugh, and every gesture of the hands, has to be seen for what it is. A nod and other small moves are measured instead.
- **Retries.** Studio tries up to four takes for rest, five for the standard listening nod and the smile, six for the laugh, and three for other moves. A fixed seed gives each rest variation a separate sequence. A guided batch can spend unused attempts from earlier successful rest clips on later ones, up to 16 attempts total for four idles. Older engines alternate 120 and 144 frames at 25 fps with 87 frames for the return. Standard listening clips keep the same direction on both passes, even after framing failures. Studio can rephrase its own direction for head shakes. Your custom words stay in place. The progress stream reports the missed check. The accepted clip’s `review.takes` in `manifest.json` records each seed, the direction text, prompt key, reported lengths, return target and measurements.
- **If all attempts fail**, Studio goes on with the other moves and comes back to this one at the end, with new takes. If those fail too, it reports the missing move. A rejected replacement leaves the previous Studio file and compiled bank intact. Older engines that keep raw clips in memory can still hold their last take until reloaded.

To check an existing source pack without generating, compiling or replacing anything, use the Studio Python environment with NumPy and PyAV installed.

```sh
python tools/compile_entity_pack.py --pack examples/studio-pack/nova.tar --check-motion
```

This works with extracted directories and archives in both manifest formats. It prints one JSON record per video and exits with a nonzero status if any fail. The separate `--check` option still validates files and metadata without decoding.

The checks assume a centered portrait at Studio’s 25 fps. Movement is measured as a fraction of the image. A deep lean of the whole figure can resemble a camera push. The direction tests cover nods and head shakes. Other gestures receive technical checks, so review their meaning and timing at 1× before publishing.

**One light.** The video model's renders differ in exposure and contrast: a clip's return to the portrait comes out darker than its performance, and its first frames darker than the portrait. Played back, that is the light in the room changing every few seconds. Filming with `match_portrait_tone: true` brings every frame onto the portrait's tones: one gain and offset per colour channel, fitted over the parts of the frame that have not moved since the portrait, so a hand passing through does not dim the room. What stands still says nothing about skin, which the video model also lets drift within a clip, so the colour of the face is followed separately and kept to the portrait's.

**Moods.** A mood is an excursion from the same face, not a different still. Curious, thoughtful, playful, smiling and excited have one performance each, filmed from the same portrait. A mood plays its performance as it arrives, then rests on the quiet clips like any other, and its accents alternate between its own performance and the warm ones. A gesture or a change of mood that arrives while she rests takes effect within about two seconds: the engine leaves the rest clip through a short bridge chunk. That chunk, like the first chunk of speech, continues from the last frames shown; nothing is crossfaded, because a blend there ghosts the eyes and mouth. One that arrives during an accent waits for it to come home. A full build, eighteen clips, takes about seven minutes on one Spark (six of them filming); "Meet now" skips ahead and the rest is filmed later.

**Feelings of its own.** Sarcastic, angry and upset belong to the avatar, not to the caller's mood, so only its mind can choose them. It picks one as it begins a reply. The scorer, which chooses for a mind that says nothing, is never offered them. Each has a painted face to speak with, and an avatar that is angry or upset also listens that way until its next line. To give them to an avatar made earlier, film `idle-angry` and `idle-upset` in Studio, then run `calibrate-voice`. Until then it speaks them with a direction and the nearest face it has.

**A home with its eyes open.** The home portrait is a frame of a first listening take, the one nearest to the picture you gave. If it was caught in a blink, Studio films another take, three at most. Eyes that look closed in all of them are taken as they are.

**A dream is a new picture.** So a drawn figure gets a face to speak with there too, as the dream begins. It is kept with the dream.

**A face to speak with.** The engine animates speech from a portrait. Lips it finds and moves. A mouth that is one drawn line, as in anime and flat cartoons, shows it nothing to open, and mostly stays a line. So while it builds, the studio asks the engine how the mouth is drawn. A figure with a line for a mouth is painted in the middle of a word, once as it usually looks and once for each mood, and speaks from those paintings (`face.<mood>` in the bank, `identity/faces/talking/` in the pack). It still rests on its own portrait. Figures with lips are left as they are: on them it makes no difference worth having. If no painting works the avatar speaks from its portrait, and the build says so in `warnings`.

**Clips live in the avatar's bank.** A filmed clip is compiled into the avatar's bank as latents, the form a hand-made pack keeps its clips in, so idle, gesture and speech come out of one decoder and the engine keeps no raw frames (a raw 4.8 s clip is about 94 MB; in the bank it is 1.6 MB). The engine does the encoding as part of filming (`POST /v1/live/forge_gesture` with `bank_latents: true` returns `latent_b64` and `latent_shape`), the studio writes the bank, and the engine is given the new bank once when a round of filming ends. This needs the clip encoder, `ltx_vae_enc33_fp16.plan`, beside the engine's other TensorRT plans (`tools/export_trt_engines.py --only vae_enc33`). An engine without it keeps clips as raw frames, as before, and so does a hand-made pack: the studio writes only to banks it built. In the bank's manifest:

- A rest clip is a base idle (`is_base_idle: true`, mood `warm`); every other idle is an accent. Every mood's family is itself and `warm`, so every mood rests on the same clips.
- An accent is a performance (`playback_style: "performance"`): the engine plays it to its end, where it comes home, before a gesture or a new mood. A rest clip carries no style: it stays near the portrait, so the engine may leave it part-way, as it may a hand-made pack's calm presence clip.
- The engine plays an accent after each 45 to 75 seconds of resting in one mood. That rest follows the moment's energy: the Voice-Call Bridge asks the scorer how lively things are with every turn and every look through the camera, and tells the engine (`energy` on `/v1/live/direct`). A lively moment brings accents in about 20 to 30 seconds; a quiet one, or an empty room, stretches the rest to two or three minutes. Without the scorer the energy stays even and the rest stays 45 to 75 seconds.
- The smile gesture shares its name with the smile mood, so it stays as raw frames: in a bank its name would take the mood's.

Speech still begins on the next chunk whatever the idle is doing. When that is mid-move there is a small step as the face returns to the portrait; a hand-made pack shows the same.

**Voices that suit the face.** Left to itself the voice model gives a woman's voice most of the time. The studio shows the engine the chosen portrait, asks whose voice fits, and rolls voices of that kind, checking the pitch of each and rolling again when it comes out wrong. A face it cannot place (a robot, a creature) gets any voice. `POST /v1/studio/roll-voice` and `/v1/studio/roll-voices-stream` take `portrait_b64` for this, or `kind` (`man` / `woman`) to say it outright.

**Describing a voice.** Type what you want to hear under the voices ("older, gravelly, in no hurry") and roll again. Age, depth and texture follow the words well; pace and accents only sometimes, so roll more than once. The words count for more than the portrait: ask for a woman's voice and you get one, whoever is in the picture. The two routes above take it as `hint`.

### Choosing a voice for conversation

The main reference sets the speaker's everyday voice. Studio gives a rolled voice four chances to read a plain line in its own voice. A recording keeps the person's own delivery. If the audio encoder is installed the main clip is trimmed and levelled. Calibration starts after that choice.

The `conversational-v1` recipe in `studio/calibration.py` runs for curious, playful, excited, soft, thoughtful, sarcastic, angry and upset. Each mood starts with six seeded readings of a short line from the same main voice. The acting cue goes into the speech request. Only spoken words belong in the reference transcript. Studio compares pitch to that speaker in semitones. It looks for emphasis within the phrase, a lift on questions, or a gentler landing and lower energy for a soft response. It checks the recognized words, pace and voiced audio too.

Studio tests the top two references on two or three different lines per mood. Every candidate gets the same lines and seeds as the main voice with the cue and any existing reference. The exact codes tested are saved, using the PCM encoder when available or the native tokens otherwise. A failed line rules out that candidate. The ranking weights the average by 80% and the weakest line by 20%. An existing reference within 0.35 points of the best stays. These acoustic scores are heuristics. Listen to the comparisons when a particular performance matters.

The report in `voice/registers/registers.json` records the recipe, anchor digest, sampler, seeds, scripts, scores and decisions. The selected WAV paths are relative to that file. Keep the compiled `<slug>_voice_ref.json` for exact playback. Fixed seeds make comparisons repeatable on the same engine and hardware. A different model, encoder or hardware can produce different audio.

In anchored mode the gateway loads `delivery` from that avatar's bank. A mood can use its own tested reference or an acting cue on warm. Ordinary speech retains acoustic continuity. Directed reactions start clean. The bridge respects explicit cues and uses the available on-time autonomic decision for automatic delivery. It freezes that decision when staging starts. The live path does no auditions. Older banks without this policy keep their previous behavior. A configured `SPARKLIVE_LITE_REGISTERS` overrides the pack for Lite.

**Following the conversation.** The director can give Q4 the previous committed mood for up to 12 seconds within the same call and avatar. It keeps no transcript. Q4 decides whether that mood still fits. A missing vote leaves the voice at its baseline. Words, punctuation and tool names cannot force a register. The first delivery decision is frozen for stage and commit. A tool result starts a new thought. Look for `q4-tone` on the `assistant.speak_segment` event.

**Live resolution.** Studio compiles the home frame at 512×512. The call sends 1024×1024: the engine enlarges each picture with the `upscale` pack ([API.md](API.md#1024--1024-output)). A larger source portrait alone cannot add detail to the delivered frames. Check the home frame, idle, speech and return at the same scale before changing a pack.

The face is encoded by the engine itself (`POST /v1/live/encode_anchor`: a 512×512 portrait in, the bank's anchor latent out), so a build needs no Python model stack on the box. The engine keeps registered avatars in memory only; when it restarts, the gateway registers a studio-built avatar again the first time someone calls it. Filmed clips belong to one avatar: the engine loads an avatar's clips when it takes the stage and drops the previous avatar's.

A recorded voice is encoded by the engine too (`POST /v1/audio/encode`: a WAV in, the ten codebooks of the voice out, the same codes a rolled voice comes with). The studio first cuts the dead air around the recording and brings it to the level a rolled voice speaks at, since a voice is cloned with its loudness and its pauses, and it keeps the words the engine's listener heard when they are not the line on the page. A recording with under three seconds of voice in it is refused. The encoder is a file of the voice pack (`dac_enc_plan` in its `sparkle.json`, in the published pack since its version 1.1.0, built with `tools/export_trt_engines.py --only dac_enc`); the engine reports it as `capabilities.voice_encode` in `/health`. On a box installed before that, update it ("Updating" in the README); until then the page does not offer a recording, and a build refuses one before anything is made. A recording can be up to 29 seconds; the page stops at 25.

### CLI Equivalent

```bash
./bin/sparklive create \
  --name "Nova" \
  --image ./my_portrait.png \
  --voice ./my_voice_8s.wav \
  --ref-text "Hey there, nice to meet you..." \
  --activate
```

An avatar speaks from its main reference, with its moods as directions. Sarcastic, angry and upset are the exception: a direction barely moves a calm voice there, so those lines are spoken from their own recordings once the voice has been calibrated. If its mood recordings should carry the other moods too, set `"mood_clips": true` under `delivery` in its `<slug>_voice_ref.json`. Mira does: her moods differ more that way. Listen for the speaker changing between moods before you keep it.

For an existing registered avatar, run this on the engine host while the stage is idle. Point `--bank` at the current installed bank in the shared banks directory. The new output directory gets auditions, a portable voice folder and the proposed bank. The command restores the original engine registration after the auditions. It leaves the installed files untouched.

```bash
./bin/sparklive calibrate-voice \
  --entity nova --pack ./avatars/nova-avatar \
  --bank ./banks/nova_voice_ref.json \
  --out-dir ./nova-review --keep excited
```

Repeat `--keep` for each approved reference, or omit it to audition all of them. To update a local Studio avatar in place use `POST /v1/studio/mint-voices`. The older `mint-voices` export command also runs calibration if a local bank is available. Without a bank it can only export unverified samples.

---

### Learned gestures

Any avatar with a portrait and a bank can be asked for a gesture it does not have. Studio paints the pose, with whatever arms the avatar has, looks at it, and films there and home again. The film is on screen while it is made: it starts about 3 seconds after the painting, 4 to 8 seconds after the request, and lasts 7. Whoever asked always sees it. Then studio looks at the film too. One that shows the gesture, and comes home without a cut, is kept in this machine's copy of the pack, so the next request plays at once and a restart keeps it. One that does not is filmed anew the next time. The conversation carries on meanwhile. A gesture made in a dream stays in that dream. The mind is told whether the gesture worked. Nothing is added to the pack the avatar came from. A registered avatar keeps its approved clips as they are.

An avatar keeps 24 learned gestures (`SPARKLIVE_GESTURES_KEPT`). Past that, the one played longest ago is dropped. Standard moves and the clips an avatar came with are never dropped.

**Surprises.** Once in a while an avatar makes a gesture nobody asked for. When a line is over, the bridge asks the engine's autonomic question whether the moment can take a playful gesture. Mostly it cannot. When it can, a learned gesture that is just right for what they talk about is made at once. A new one is only filmed when somebody asks for it, because the chip that films is the one that listens, thinks and talks.

- `surprises` in the avatar's `manner` is how many seconds pass between two of them (120 if it says nothing). The first may come after a quarter of that. Zero turns them off.
- There are none while somebody is sad, while a job runs, or in a dream.
- The mind is not asked. It is told what the hands did once the caller has seen it, so it can answer when they bring it up.

### Manner

How an avatar comes across belongs to its pack, in the `manner` field of `manifest.json`:

```json
"manner": {
  "like": "a gruff old skipper",
  "talk": "Short, dry sentences. Teases, never gushes.",
  "surprises": 300,
  "pause": 5
}
```

- `like` says in a few words who it talks like. Every quick question about how it should look or sound uses it.
- `talk` directs its spoken style and goes to its mind with the persona.
- `surprises` and `pause` are in seconds, 0 for never. `pause` is how long a silence lasts before it may go on by itself.

When a pack has no manner, the engine's mind writes one from the persona, once, before the avatar's next call, and marks it with `from`. It writes a new one when the persona changes. To choose your own, send it with the avatar's mind (`PUT /v1/mind/{slug}` with a `manner`), or put it in the manifest of a pack you ship, without `from`: SparkLive then never touches it. Do not edit the manifest of an avatar that is registered with a Runtime by hand. Its pack is pinned, and the gateway refuses a changed one. An avatar with neither persona nor manner talks naturally and briefly.

### Who can ask for a gesture

Every kind of mind can ask: the built-in one and cloud models with a `gesture` tool, a Runtime or agent with `assistant.direct`. An avatar with a Runtime can also say on the call that a gesture it learned is not like it, and it is deleted, even while it is still being filmed. This needs LTX-2.5 on the engine. Without it, the avatar only has the gestures in its pack.

## Filming a whole pack offline

`tools/film_pack.py` films every standard clip of an avatar with nobody waiting: three takes each, the faulty ones thrown out by measurement and the best of the rest picked by the engine's scorer. The words it uses, and why each one is there, are in `studio/film_kit.py`. This is how Vela was filmed.

```bash
python3 tools/film_pack.py avatar.json out/ --engine http://127.0.0.1:8791
```

It writes MP4 files, not a pack: put the ones you like in a [source manifest](#source-manifest) and compile it. It needs an LTX-2.5 pack with a second, 8-bit set of weights (`finisher_glit`), which is not published. Without it, use the studio in the page.

## Tier 1 — Local Motion Upgrade (~3–5 minutes, 100% local)

Check **Generate local motion clips** in Avatar Studio (or pass `--local-motion` to `sparklive create`). Uses Glitter's on-demand `wan22-ti2v-5b` Sparkle to synthesize short bookended `idle_breathe`, `smile`, `nod`, `think`, and `curious` clips from `home.png` and packs them into `wander_bank.safetensors` for 0%-DiT natural idle breathing and reactions.

---

## Tier 2 — Studio Pack & Optional Identity LoRA (Power Users)

Bring a portrait, a voice sample with a transcript and your own motion clips. The offline compiler turns them into a bank that SparkLive can load. An identity LoRA is a separate training step. You can compile and register the pack without one.

[**Download the Nova example (.tar, 1.2 MiB)**](https://raw.githubusercontent.com/Enntity/sparklive/main/examples/studio-pack/nova.tar) · [See the files and instructions](../examples/studio-pack/) · [Studio JSON](../examples/studio-pack/manifest.json) · [Legacy JSON](../examples/studio-pack/manifest.legacy.json)

### Source manifest

Pass the directory containing `manifest.json` or a tar archive (`.tar`, `.tar.gz`, `.tgz`). In an archive, put one `manifest.json` at the root or inside a single top-level folder. Use regular files and paths relative to that manifest. This is the input format. The generated `*_wander_manifest.json` describes encoded tensors and cannot replace it.

| Field | What to put there |
| --- | --- |
| `entityId`, `displayName` | A unique short slug for filenames and the name to show. `--entity` overrides the slug. |
| `home` | Path to a front-facing portrait, e.g. `identity/home.png`. Older packs can use `assets.base`. A bookended clip's first frame can supply a missing portrait when no home path is set. |
| `framing.faceCrop` | Normalized array `[left, top, right, bottom]` applied to the portrait and every video. Use `[0, 0, 1, 1]` for a pre-framed square. The default is `[0.15, 0.05, 0.85, 0.75]`. |
| `voice.refAudio`, `voice.refText` | WAV path and exact transcript, including only spoken words. Use 5–15 seconds of clean speech. Nova uses mono PCM at 44.1 kHz. Omit both for a visual-only bank. |
| `clips` | Studio's list of source videos. A legacy pack may use `idle` and `emotions` instead. Each entry needs a unique `id` and a relative `video` path. |

For example, this entry plays a nod once.

```json
{
  "id": "nod",
  "video": "clips/nod.mp4",
  "mood": "nod",
  "one_shot": true,
  "is_base_idle": false,
  "bookended": true
}
```

- Use `mood: "warm"` and `is_base_idle: true` for quiet rest. Use `one_shot: true` for a gesture. For an idle accent that should finish before the next move, set `playback_style: "performance"`.
- Set `bookended: true` when the video starts and ends on the same portrait. Supply that return in the footage. The compiler crops to 512 × 512 and resamples to 25 fps. It doesn't generate the return.
- Leave `anchor_mood` at its default of `neutral` for a shared portrait. The compiler uses the home image for both the speech reference and its color target, even when an idle has a different mood. If the home image is absent, the first shared bookend supplies it. A gesture can still interrupt an idle.
- For a separately authored home, set `anchor_mood` to the clip's mood and mark the clip bookended. Use the same home for every idle of that mood. The first bookend of that group supplies its portrait. The pack still needs a neutral home.
- Both layouts accept `anchor_mood` / `anchorMood`, `one_shot` / `oneShot`, `is_base_idle` / `isBaseIdle` and `playback_style` / `playbackStyle`. The snake_case field wins when both spellings occur. In a mixed pack the compiler reads `clips`, then `idle`, then `emotions`, keeping the first occurrence of each ID. There is no required clip count. Omitting all clips yields a minimal portrait bank.

### How a call uses the home frame

The incoming clip owns the shared home frame. An outgoing clip plays through the last moving sample, then the next clip shows home for one tick. Glitter caches a single decoded RGB frame per bookend, so independent MP4 and VAE encodes cannot give two different versions of home inside the engine. Network compression and display scaling can still change pixels.

FlashHead can take over partway through an idle or a gesture. It continues from the last nine frames published by Glitter, using the most recent pose to guide the first speech block. After speech, it generates a silent 24-frame return toward the next bookend. Speech can interrupt that return. The gateway forwards ordinary Studio handoffs without morphing the images. Explicit scene transitions and legacy banks without a usable home reference have separate fallback paths. See [call timing and diagnostics](REGISTERED_CALLS.md).

Earlier offline compilers used the middle of an idle for speech, which could switch head position, clothing and lighting as speech ended. Glitter resolves shared-home idles to the neutral reference when loading those chunked banks. Recompile from source when targeting an older engine.

### Compile a Studio Pack

Run these commands from the SparkLive repository. The first command only checks the manifest and referenced files and needs Python 3.10+.

```bash
python3 tools/compile_entity_pack.py --check --pack examples/studio-pack/nova.tar
```

Choose one encoder. Both accept the same archive or an extracted directory, including the [legacy manifest](../examples/studio-pack/).

**Packaged models.** Use an engine build with `/v1/live/encode_clip`, the FlashHead 33-frame encoder plan and the Drama voice encoder enabled. Run the compiler on the engine host with NumPy, Pillow and PyAV installed. Supply the trusted, loopback-only Glitter HTTP address. This port is separate from the browser gateway. The compiler sends portrait pixels, clip frames and reference audio directly to that address.

```bash
python3 tools/compile_entity_pack.py \
  --pack examples/studio-pack/nova.tar \
  --glitter-url http://127.0.0.1:8791 \
  --out-dir ./banks
```

If the engine returns 404 for `encode_clip`, use a compatible build or the checkpoint option below. There is no automatic fallback.

**Standalone checkpoints.** This option needs a CUDA environment with PyTorch, NumPy, Pillow, PyAV and the FlashHead LTX VAE. Voice encoding also needs the Drama codec, its weights and SoundFile (plus librosa for resampling). Set `FLASHHEAD_ROOT` and `SPARKDRAMA_CODEC_ROOT` to the directories containing the `flash_head` and `sparkdrama` Python packages. Supply your weights directories below.

```bash
python3 tools/compile_entity_pack.py \
  --pack examples/studio-pack/nova.tar \
  --vae-dir /path/to/VAE_LTX \
  --drama-dir /path/to/drama3 \
  --out-dir ./banks
```

Nova produces a full bank with two clips and a voice reference. To register and activate it, use paths the engine can read. For an engine running on the same host, use the following command. With a container, set `banks` to its mount path inside the container.

```bash
banks="$PWD/banks"
./bin/sparklive register \
  --entity nova \
  --voice-ref "$banks/nova_voice_ref.json" \
  --bank "$banks/nova_wander_bank.safetensors" \
  --manifest "$banks/nova_wander_manifest.json" \
  --activate
```

### Optional identity LoRA

For training, use a varied bank of your own footage. Nova's two short clips illustrate the file format. The trainer requires the FlashHead `Model_Lite` directory and reads the **compiled bank**. Registration above does not train or load a LoRA.

```bash
mkdir -p ./loras
python3 tools/train_entity_lora.py \
  --model-dir /path/to/FlashHead/Model_Lite \
  --bank ./banks/nova_wander_bank.safetensors \
  --out ./loras/nova_lora_r16.safetensors
```
