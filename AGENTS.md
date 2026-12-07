<!-- SPDX-License-Identifier: Apache-2.0 -->
# Working in SparkLive

- Native inference engine and Sparkle plugin changes belong in `Enntity/glitter` (`sparkles/drama3/`, `sparkles/flashhead/`, `sparkles/parakeet/`, `sparkles/sparkscore/`, and `src/avatar_server.cpp`).
- This repository holds the stateless WebRTC/WS media gateway (`gateway/`), real-time Voice-Call Bridge & streaming bot adapters (`bridge/`), first-run Avatar Studio (`studio/`), browser/Python SDKs (`sdk/`), macOS SwiftUI reference client (`clients/mac-reference/`), WebRTC stage UI (`web/`), CLI (`bin/sparklive`), entity pack compilers (`tools/`), and measured GB10 receipts (`results/`).
- Never commit model weights, `.glit` binaries, `.plan` TensorRT engines, personal/private media, API keys, hostnames, or raw local user paths.
- Keep all `/v1/live/*`, `/v1/audio/*`, `/v1/systemone`, `/ws/stream?paired=1`, and `/offer` endpoints backward-compatible across external runtimes and native clients.
