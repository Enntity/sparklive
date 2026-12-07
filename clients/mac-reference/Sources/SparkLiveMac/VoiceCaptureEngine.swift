// SPDX-License-Identifier: Apache-2.0
@preconcurrency import AVFoundation
import Foundation

/// Captures microphone audio with macOS hardware Voice Processing (AEC) enabled,
/// downsamples to 16 kHz mono int16 PCM, and streams chunks to SparkLive `/ws/call`.
final class VoiceCaptureEngine: ObservableObject {
    @Published var active = false
    private let engine = AVAudioEngine()
    private let targetFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    private var converter: AVAudioConverter?

    func start(onPCM: @escaping @Sendable (Data) -> Void) {
        stop()
        let input = engine.inputNode
        try? input.setVoiceProcessingEnabled(true)
        let hwFormat = input.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, let conv = AVAudioConverter(from: hwFormat, to: targetFormat) else { return }
        converter = conv

        input.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { [targetFormat] buf, _ in
            let ratio = targetFormat.sampleRate / hwFormat.sampleRate
            let outFrames = AVAudioFrameCount(Double(buf.frameLength) * ratio + 32)
            guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outFrames) else { return }
            var err: NSError?
            var consumed = false
            conv.convert(to: outBuf, error: &err) { _, status in
                if consumed {
                    status.pointee = .noDataNow
                    return nil
                }
                consumed = true
                status.pointee = .haveData
                return buf
            }
            if err == nil, outBuf.frameLength > 0, let ptr = outBuf.int16ChannelData?[0] {
                let bytes = Data(bytes: ptr, count: Int(outBuf.frameLength) * 2)
                onPCM(bytes)
            }
        }
        do {
            try engine.start()
            DispatchQueue.main.async { self.active = true }
        } catch {
            stop()
        }
    }

    func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        converter = nil
        DispatchQueue.main.async { self.active = false }
    }
}
