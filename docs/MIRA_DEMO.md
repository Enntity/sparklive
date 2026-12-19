# Make a poster with Mira

This is the local research preview of SparkLive 0.5.0-rc.1. It uses a single RTX Spark, a browser microphone and Runtime Lite 0.4.1. The caller in the recording uses synthetic speech through the microphone input. You can speak normally. No hosted account, provider key, private avatar files or other Enntity checkout is required.

## Before you download

* Use an NVIDIA RTX Spark with SM121, Linux ARM64, and room for the local models. The tested system has 128 GB of memory with 96 GiB assigned to the GPU, Ubuntu 24.04 under WSL2, CUDA 13.4 and TensorRT 10.13.3.9 for ARM64. Free the GPU first. The precompiled TensorRT plans are sensitive to hardware and runtime versions. Smaller profiles, other operating systems and x86 GPUs have not been qualified for this demo.
* Install the NVIDIA driver and matching CUDA and TensorRT libraries. Make sure the dynamic linker can find `libcudart.so.13` and `libnvinfer.so.10`. Use Python 3.12 with venv, Node.js 22.13 or newer, curl, tar and Docker with a working local daemon. Check that `docker info` works as your ordinary user. Allow at least 100 GB of free space for the initial model download, sandbox and cache.
* Review the [model terms](../README.md#models-and-licenses) before running. This demo is for research and evaluation. The model packs have separate terms from the application. The downloaded manifests contain their licenses and notices. Mira is a generated avatar by Enntity, licensed under CC BY 4.0. This edition adds the conversation.4 voice calibration and phone gestures.
* Use a private, single-user machine. With `--tools` the model can start work during a call without a per-command confirmation. Python and shell commands use a disposable, network-disabled Docker container. Public web requests run separately through the host. Avoid sensitive inputs. No Docker socket is mounted inside the workspace. The demo binds both services to loopback. Do not expose them through a public proxy. Leave off `--tools` in both commands for a conversation without project, image or web tools.

## Download and run

Download the full archive. GitHub's automatic source archives omit the runtime, compiled engine and avatar assets.

```bash
base=https://github.com/Enntity/sparklive/releases/download/v0.5.0-rc.1
name=sparklive-mira-0.5.0-rc.1-linux-arm64
curl -fLO "$base/$name.tar.gz"
curl -fLO "$base/SHA256SUMS"
sha256sum -c SHA256SUMS
tar -xzf "$name.tar.gz"
cd "$name"
./bin/sparklive demo setup --tools
./bin/sparklive demo run --tools
```

Setup creates a Python environment, builds the project image, downloads five pinned model packs (81.3 GB decimal) and installs a copy of Mira. Run setup again after an interrupted download. Use `./bin/sparklive demo verify` for a full SHA-256 pass over the release payload and cached models. If you already have the **exact** [pinned packs](../deploy/mira-models.json), add `--packs /path/to/packs` to setup, run and verify. That cache is checked without installing into it. A different plan can have the same name and byte count. Use the default cache to download a clean copy if a checksum fails.

Wait for the **Open** line, then visit [127.0.0.1:8790](http://127.0.0.1:8790/) in Chrome and click Mira. Allow microphone access. From another computer, use `ssh -N -L 8790:127.0.0.1:8790 your-spark` and open the same URL on that computer. Keep the browser on the loopback origin so it can receive tool access. The second port, 8791, is the engine. You can change both with `--port` and `--engine-port` on run. Ctrl-C stops the two local processes.

The private `.mira-demo` folder contains the installed copy of Mira, local mind settings, model cache, environment and saved notes. Use `--data` with a fresh folder on all commands to isolate another installation. Memory is opt-in through spoken requests such as “Remember that my print shop is called Moonrise.” The same browser profile can recall or forget those notes. Keep this folder private. The project container and conversation end with the call.

## Recreate the conversation

1. “Mira, my sister lost a bet. She owes me a car wash.”
2. “Can you draw a vintage car wash poster called Rain Check, with a raccoon washing a red convertible?”
3. While she draws, ask “My sister and I used to wash cars for a dollar. Were we too cheap?”
4. Once the poster is visible, ask “Can you edit that poster and give the raccoon bright blue sunglasses? Keep the title.”
5. Wait for the edit. “Can you use Python to sample the red, blue, gold, cream and black from that edited poster? Show me those five swatches.”
6. “I can only afford two inks for the shirts. Which two would you keep?”

The model chooses its words and calls the tools live. Images, timing, motion and colors vary. If a request misses, try rephrasing it. Name the existing poster when requesting an edit. The palette path checks sampled values against Python output. A nearest pixel is only an approximation if a requested color is missing.

## What is running

The package contains SparkLive, a native Linux ARM64 Glitter build with staged Drama speech and Q4 Bank 2, [Runtime Lite 0.4.1](https://github.com/Enntity/enntity-runtime-lite/releases/tag/v0.4.1), the Docker sandbox recipe and Mira's sealed pack. Parakeet, Drama, FlashHead and Qwen4 stay loaded. The image model loads on demand. Audio uses hybrid voice activity detection and the paired WebSocket browser transport. This profile omits avatar filming and optional embedding and ATD models. The regular Compose instructions serve the other profiles.

A connection uses a single call-scoped Lite process. Lite has no continuous autonomy loop. The model can keep talking while image work runs. When a foreground command takes more than five seconds, the gateway can start a phone gesture. It gives speech and incoming results priority. A fast command can finish without any gesture at all.
