<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkLiveMac — Reference macOS Client

Lightweight, zero-dependency SwiftUI reference desk client for **SparkLive**.

- **Sample-locked 25 fps video + 44.1 kHz audio** over SparkLive's atomic paired binary WebSocket (`/ws/stream?paired=1&pcm_rate=44100`, `0x03` frames).
- **Hardware echo-cancelled microphone** (`AVAudioEngine` Voice Processing I/O → 16 kHz mono int16 PCM streamed over `/ws/call` for sub-30 ms barge-in).
- **Always-on-top floating PiP toggle**, live text composer, and instant interrupt button.

## Build & Run

```bash
cd clients/mac-reference
swift run SparkLiveMac
```

Enter your SparkLive gateway URL (for example `http://127.0.0.1:8790` or `http://<your-spark-ip>:8790`) and click **Connect**.
