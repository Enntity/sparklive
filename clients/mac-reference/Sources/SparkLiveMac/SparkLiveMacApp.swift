// SPDX-License-Identifier: Apache-2.0
import AppKit
import SwiftUI

@main
struct SparkLiveMacApp: App {
    var body: some Scene {
        WindowGroup("SparkLive") {
            ContentView()
                .frame(minWidth: 380, minHeight: 500)
        }
        .windowResizability(.contentSize)
    }
}

struct ContentView: View {
    @StateObject private var stream = PairedStreamClient()
    @StateObject private var mic = VoiceCaptureEngine()
    @State private var gatewayURL = "http://127.0.0.1:8790"
    @State private var entitySlug = ""
    @State private var draft = ""
    @State private var floatOnTop = false

    var body: some View {
        VStack(spacing: 12) {
            HStack(spacing: 8) {
                TextField("Gateway URL", text: $gatewayURL)
                    .textFieldStyle(.roundedBorder)
                TextField("Avatar", text: $entitySlug)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 90)
                Button(stream.connected ? "Disconnect" : "Connect") {
                    if stream.connected {
                        mic.stop()
                        stream.disconnect()
                    } else {
                        stream.connect(baseURL: gatewayURL, entity: entitySlug)
                    }
                }
                .buttonStyle(.borderedProminent)
            }

            ZStack(alignment: .bottomLeading) {
                RoundedRectangle(cornerRadius: 16)
                    .fill(Color.black)
                if let img = stream.currentFrame {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                } else {
                    Text(stream.statusText)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                HStack(spacing: 8) {
                    Circle()
                        .fill(stream.speaking ? Color.green : (stream.connected ? Color.cyan : Color.gray))
                        .frame(width: 8, height: 8)
                    Text(stream.speaking ? "Speaking" : stream.statusText)
                        .font(.caption.monospaced())
                        .foregroundStyle(.white)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(.ultraThinMaterial, in: Capsule())
                .padding(10)
            }
            .frame(width: 360, height: 360)

            if !stream.lastTranscript.isEmpty {
                Text(stream.lastTranscript)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(spacing: 8) {
                Button(mic.active ? "Mute Mic" : "Live Mic") {
                    if mic.active {
                        mic.stop()
                    } else {
                        mic.start { pcm in
                            Task { @MainActor in
                                stream.sendMicPCM16k(pcm)
                            }
                        }
                    }
                }
                .disabled(!stream.connected)

                Button("Interrupt") {
                    stream.bargeIn()
                }
                .disabled(!stream.connected)

                Toggle("Float", isOn: $floatOnTop)
                    .toggleStyle(.checkbox)
                    .onChange(of: floatOnTop) { _, pinned in
                        NSApplication.shared.windows.first?.level = pinned ? .floating : .normal
                    }
            }

            HStack(spacing: 8) {
                TextField("Say or type a message…", text: $draft)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(submitDraft)
                Button("Send", action: submitDraft)
                    .disabled(!stream.connected || draft.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(14)
        .preferredColorScheme(.dark)
    }

    private func submitDraft() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        draft = ""
        stream.sendText(text)
    }
}
