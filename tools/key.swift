// Offline, duration-preserving key changes for the local arrangement.
import AVFoundation
import Foundation

func render(_ path: String, to destination: String, shift: Float) throws {
    let input = try AVAudioFile(forReading: URL(fileURLWithPath:path))
    let format = input.processingFormat
    let engine = AVAudioEngine()
    let player = AVAudioPlayerNode()
    let unit = AVAudioUnitTimePitch()
    unit.pitch = shift * 100
    unit.rate = 1
    unit.overlap = 8
    engine.attach(player)
    engine.attach(unit)
    engine.connect(player, to: unit, format: format)
    engine.connect(unit, to: engine.mainMixerNode, format: format)
    try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 4096)
    let output = try AVAudioFile(forWriting: URL(fileURLWithPath: destination), settings: format.settings)
    let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity:4096)!
    player.scheduleFile(input, at:nil)
    try engine.start()
    player.play()
    var remaining = input.length + 8192
    var retries = 0
    while remaining > 0 {
        let count = AVAudioFrameCount(min(remaining,4096))
        let result = try engine.renderOffline(count, to:buffer)
        if (result == .success || result == .insufficientDataFromInputNode) && buffer.frameLength > 0 {
            try output.write(from:buffer)
            remaining -= Int64(buffer.frameLength)
            retries = 0
        } else {
            retries += 1
            if retries > 10 {throw CocoaError(.fileWriteUnknown)}
        }
    }
    player.stop()
    engine.stop()
}
try render(CommandLine.arguments[1],to:CommandLine.arguments[2],shift:Float(CommandLine.arguments[3])!)
