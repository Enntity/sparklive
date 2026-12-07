// SPDX-License-Identifier: Apache-2.0
import AppKit
@preconcurrency import AVFoundation
import Foundation

/// Connects to SparkLive's atomic paired `0x03` binary WebSocket (`/ws/stream?paired=1&pcm_rate=44100`)
/// and plays 25 fps JPEG frames locked 1:1 with 44.1 kHz mono int16 PCM audio.
@MainActor
final class PairedStreamClient: ObservableObject {
    @Published var currentFrame: NSImage?
    @Published var connected = false
    @Published var speaking = false
    @Published var statusText = "Disconnected"
    @Published var lastTranscript = ""

    private var streamTask: URLSessionWebSocketTask?
    private var callTask: URLSessionWebSocketTask?
    private var readStreamLoop: Task<Void, Never>?
    private var readCallLoop: Task<Void, Never>?

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let audioFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44100, channels: 1, interleaved: false)!
    private var audioStarted = false

    func connect(baseURL: String, entity: String) {
        disconnect()
        let clean = baseURL.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard !clean.isEmpty else { return }
        let wsBase = clean.replacingOccurrences(of: "https://", with: "wss://")
            .replacingOccurrences(of: "http://", with: "ws://")

        let entQ = entity.isEmpty ? "" : "&entity=\(entity.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? entity)"
        guard let streamURL = URL(string: "\(wsBase)/ws/stream?paired=1&pcm_rate=44100\(entQ)"),
              let callURL = URL(string: "\(wsBase)/ws/call") else {
            statusText = "Invalid URL"
            return
        }

        startAudioOutput()
        statusText = "Connecting…"

        let session = URLSession(configuration: .default)
        let st = session.webSocketTask(with: streamURL)
        let ct = session.webSocketTask(with: callURL)
        streamTask = st
        callTask = ct
        st.resume()
        ct.resume()
        connected = true
        statusText = "Live"

        readStreamLoop = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    let msg = try await st.receive()
                    if case .data(let data) = msg {
                        self?.handlePairedPacket(data)
                    }
                } catch {
                    await MainActor.run {
                        self?.connected = false
                        self?.statusText = "Stream closed"
                    }
                    break
                }
            }
        }

        readCallLoop = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    let msg = try await ct.receive()
                    if case .string(let text) = msg {
                        self?.handleCallEvent(text)
                    }
                } catch {
                    break
                }
            }
        }
    }

    func disconnect() {
        readStreamLoop?.cancel()
        readCallLoop?.cancel()
        streamTask?.cancel(with: .goingAway, reason: nil)
        callTask?.cancel(with: .goingAway, reason: nil)
        streamTask = nil
        callTask = nil
        connected = false
        speaking = false
        statusText = "Disconnected"
        player.stop()
    }

    func sendText(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let ct = callTask else { return }
        let payload: [String: Any] = ["type": "user.text", "text": trimmed]
        if let data = try? JSONSerialization.data(withJSONObject: payload),
           let str = String(data: data, encoding: .utf8) {
            ct.send(.string(str)) { _ in }
        }
    }

    func sendMicPCM16k(_ data: Data) {
        callTask?.send(.data(data)) { _ in }
    }

    func bargeIn() {
        player.stop()
        player.play()
        guard let ct = callTask else { return }
        ct.send(.string("{\"type\":\"user.barge_in\"}")) { _ in }
    }

    private func startAudioOutput() {
        guard !audioStarted else {
            if !player.isPlaying { player.play() }
            return
        }
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: audioFormat)
        do {
            try engine.start()
            player.play()
            audioStarted = true
        } catch {
            statusText = "Audio init error"
        }
    }

    private func handlePairedPacket(_ data: Data) {
        // Atomic 0x03 frame format: [0x03:u8][seq:u32 LE][flags:u8][pcm_len:u32 LE][pcm44][jpeg]
        guard data.count > 10, data[0] == 0x03 else { return }
        let flags = data[5]
        let pcmLen = data.subdata(in: 6..<10).withUnsafeBytes { $0.load(as: UInt32.self) }
        let pcmStart = 10
        let pcmEnd = pcmStart + Int(pcmLen)
        guard pcmEnd <= data.count else { return }

        speaking = (flags & 1) != 0
        if pcmLen >= 2 {
            enqueuePCM16(data.subdata(in: pcmStart..<pcmEnd))
        }
        if pcmEnd < data.count {
            let jpeg = data.subdata(in: pcmEnd..<data.count)
            if let img = NSImage(data: jpeg) {
                currentFrame = img
            }
        }
    }

    private func enqueuePCM16(_ pcmData: Data) {
        let sampleCount = pcmData.count / 2
        guard sampleCount > 0,
              let buf = AVAudioPCMBuffer(pcmFormat: audioFormat, frameCapacity: AVAudioFrameCount(sampleCount)),
              let dst = buf.floatChannelData?[0] else { return }
        buf.frameLength = AVAudioFrameCount(sampleCount)
        pcmData.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Int16.self)
            for i in 0..<sampleCount {
                dst[i] = Float(src[i]) / 32768.0
            }
        }
        if !player.isPlaying { player.play() }
        player.scheduleBuffer(buf, completionHandler: nil)
    }

    private func handleCallEvent(_ text: String) {
        guard let data = text.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = obj["type"] as? String else { return }
        if type == "user.transcript", let t = obj["text"] as? String {
            lastTranscript = "You: \(t)"
        } else if type == "assistant.turn_end", let t = obj["text"] as? String {
            lastTranscript = "Avatar: \(t)"
        } else if type == "call.barge_in" {
            player.stop()
            player.play()
        }
    }
}
