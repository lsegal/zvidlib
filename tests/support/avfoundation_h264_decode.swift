// Opens an MP4 with AVFoundation and decodes every frame of its video track,
// for `tests/native_h264_software_encoder.rs` (issue #747): a Main H.264
// track with B-frames stores its frames in decoding order with composition
// offsets, and AVFoundation has to present them in order from time zero.
//
// Usage: swift avfoundation_h264_decode.swift <file.mp4>
//
// Prints `key=value` lines describing what AVFoundation saw and exits nonzero
// if the asset cannot be opened or read to the end. Whether what it saw is
// right is the calling test's decision.

import AVFoundation
import CoreMedia
import Foundation

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("avfoundation: \(message)\n".utf8))
    exit(1)
}

func seconds(_ time: CMTime) -> String {
    String(format: "%.3f", time.seconds)
}

guard CommandLine.arguments.count == 2 else {
    fail("usage: swift avfoundation_h264_decode.swift <file.mp4>")
}
let asset = AVURLAsset(url: URL(fileURLWithPath: CommandLine.arguments[1]))

do {
    guard let video = try await asset.loadTracks(withMediaType: .video).first else {
        fail("no video track")
    }
    print("track_decodable=\(try await video.load(.isDecodable))")
    let videoRange = try await video.load(.timeRange)
    print("video_start=\(seconds(videoRange.start))")
    print("video_duration=\(seconds(videoRange.duration))")
    if let audio = try await asset.loadTracks(withMediaType: .audio).first {
        let audioRange = try await audio.load(.timeRange)
        print("audio_start=\(seconds(audioRange.start))")
        print("audio_duration=\(seconds(audioRange.duration))")
    }

    // Output settings make the reader decode every sample through
    // VideoToolbox, returning pictures in presentation order.
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(
        track: video,
        outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String:
                kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        ])
    output.alwaysCopiesSampleData = false
    reader.add(output)
    guard reader.startReading() else {
        fail("startReading: \(reader.error.map { "\($0)" } ?? "unknown error")")
    }
    var times: [String] = []
    while let buffer = output.copyNextSampleBuffer() {
        guard CMSampleBufferGetImageBuffer(buffer) != nil else { continue }
        let time = CMSampleBufferGetPresentationTimeStamp(buffer)
        times.append("\(time.value)/\(time.timescale)")
    }
    guard reader.status == .completed else {
        fail("reading stopped after \(times.count) frames: \(reader.error.map { "\($0)" } ?? "status \(reader.status.rawValue)")")
    }
    print("decoded_frames=\(times.count)")
    print("presentation_times=\(times.joined(separator: ","))")
} catch {
    fail("\(error)")
}
