# zvidlib

**Frame-exact video and sample-exact audio for Rust and the browser.**

[Website and live demo](https://lsegal.github.io/zvidlib/) ·
[API docs](https://lsegal.github.io/zvidlib/zvidlib/) ·
[crates.io](https://crates.io/crates/zvidlib) ·
[docs.rs](https://docs.rs/zvidlib) ·
[Releases](https://github.com/lsegal/zvidlib/releases/latest)

[![Maintainability](https://qlty.sh/gh/lsegal/projects/zvidlib/maintainability.svg)](https://qlty.sh/gh/lsegal/projects/zvidlib)
[![Code Coverage](https://qlty.sh/gh/lsegal/projects/zvidlib/coverage.svg)](https://qlty.sh/gh/lsegal/projects/zvidlib)

zvidlib decodes, encodes and muxes video and audio: H.264, HEVC, AV1, VP8 and VP9 video and AAC, Opus, Vorbis, FLAC, MP3, Apple Lossless (ALAC) and uncompressed PCM audio, in MP4 and WebM (and Matroska for PCM, MP3 and ALAC, and plain `.mp3` files for MP3). It runs natively and in WebAssembly from one API. Ask for frame `n` with `get(n)` and you get exactly frame `n`, even in streams full of B-frames and long groups of pictures. Ask for a sample range and you get exactly those samples. Write frame `n` with `put(n)` and zvidlib encodes it, keeps the audio aligned to it, and muxes the result into a file any player can open.

It's built for apps that treat video as data: editors, compositors, recorders, timeline UIs, thumbnailers, and render pipelines that draw into a GL or WebGL canvas and need the file to match what was drawn.

- **Frame-exact indexed `get` and `put`.** Every read returns the frame you asked for, never the nearest keyframe. zvidlib keeps decoded frames and decoder state between requests, so sequential access stays fast. A seek-preview tier answers scrubs instantly while the exact frame decodes behind it.
- **Sample-exact audio.** AAC, Opus, Vorbis and MP3 decode and encode alongside the video, and FLAC and ALAC encode losslessly. Read any exact sample range (`AudioSampleReader` natively, `AudioStream.getRange()` in the browser), or exactly the samples covered by a video frame. Priming, padding and edit lists are handled, so gapless round trips come back sample for sample, and audio is muxed in sync with the video into MP4 and WebM.
- **One API, native and WebAssembly.** The same concepts work in Rust on Windows, macOS and Linux, and in JavaScript through a `wasm-bindgen` package with BigInt-safe frame indices, `Blob` and stream I/O, and stable error codes.
- **Hardware first, pure Rust always.** zvidlib uses NVDEC, Media Foundation (NVENC, Quick Sync, AMF), VideoToolbox and browser WebCodecs when they're available. When they aren't, it falls back to its own pure-Rust codecs, which are checked against libvpx, libdav1d and FFmpeg.
- **No FFmpeg dependency.** No C toolchain, no system codec packages, no GPL. Codecs and containers are Rust crates you can trim down to what your app uses with [Cargo features](#choosing-codecs).

## Built with zvidlib

### [zvid](https://zvid.app)

[zvid](https://github.com/lsegal/zvid) is a collaborative, canvas-based video editor for the browser and desktop (Tauri). Its MP4 export runs on zvidlib: the editor draws each frame onto a canvas, and zvidlib encodes HEVC or AV1 with AAC audio and writes the file, in the browser and in the native app. Its DAW capture plugin, ZVID Capture, records cameras from inside Ableton Live through zvidlib's encoders and muxer.

[Open zvid](https://zvid.app) · [Source](https://github.com/lsegal/zvid)

Building something with zvidlib? Open a pull request to add it here.

## Support

### Video codecs

| Codec | Decode (pure Rust) | Decode (hardware) | Encode (pure Rust) | Encode (hardware) | Browser (`web` feature) |
| --- | --- | --- | --- | --- | --- |
| **H.264 / AVC** | Constrained Baseline, Main, High: 8-bit 4:2:0 and monochrome (4:0:0, decoded as gray); High 10 and High 10 Intra: 9- and 10-bit 4:2:0; High 4:2:2 and High 4:2:2 Intra: 8- to 10-bit 4:2:2; frame-coded and interlaced (field pictures and MBAFF) | NVDEC (Windows, Linux), Media Foundation (Windows), VideoToolbox (macOS): Baseline, Main, High, 8-bit 4:2:0. High 10 and High 4:2:2 (8- and 10-bit): NVDEC where the GPU reports the format, VideoToolbox where the Mac decodes it in hardware | Constrained Baseline (CAVLC): IDR and P frames with 16x16 down to 4x4 inter partitions; Main (CABAC): adds B-frames with output reordering, their macroblocks direct or split down to 8x8 partitions; High: Main plus 8x8 transforms and Intra8x8 prediction with flat scaling matrices; High 10: High with 10-bit 4:2:0 samples (`Yuv420p10` input); High 4:2:2: High with 8-bit (`Rgba8`/`Bgra8` input) or 10-bit (`Yuv422p10` input) 4:2:2 chroma; Intra4x4 and Intra16x16 prediction; in-loop deblocking, fixed QP or target bitrate | Media Foundation: NVENC, Quick Sync, AMF (Windows); VideoToolbox (macOS). High 10 and 8-bit High 4:2:2 only where the host's hardware encoder reports the profile | Decode: WebCodecs (`avc1.*`; High 10 `avc1.6E…` and High 4:2:2 `avc1.7A…` where `isConfigSupported` accepts them), falling back to pure Rust. Encode: WebCodecs |
| **HEVC / H.265** | Main, Main 10; Range Extensions: Main 12, Main 4:2:2 10 and 12, Main 4:4:4 (8-, 10- and 12-bit) and Monochrome (8- and 12-bit) | Main, 8-bit 4:2:0: NVDEC (Windows, Linux), Media Foundation (Windows), VideoToolbox (macOS) | Main, Main 10 and Range Extensions (Main 12, Main 4:2:2 10 and 12, Main 4:4:4 8-, 10- and 12-bit): lossless, fixed QP or target bitrate, I, P and B pictures | Main and Main 10: Media Foundation: NVENC, Quick Sync, AMF (Windows); VideoToolbox (macOS) | Decode: WebCodecs, falling back to pure Rust. Encode: WebCodecs (Main and Main 10), with Main 10 falling back to pure Rust |
| **AV1** | Main (8- and 10-bit 4:2:0 and monochrome), High (8- and 10-bit 4:4:4) and Professional (8- and 10-bit 4:2:2; 12-bit 4:2:0, 4:2:2, 4:4:4 and monochrome) | Main, 8- and 10-bit 4:2:0: NVDEC (Windows, Linux), Media Foundation (Windows), VideoToolbox (macOS) | Main, 8-bit 4:2:0 and monochrome and 10-bit 4:2:0, key and inter frames, lossless or quantized | Main, 8-bit 4:2:0: Media Foundation: NVENC, Quick Sync, AMF (Windows); VideoToolbox (macOS, where the media engine has an AV1 encoder) | Decode: WebCodecs, falling back to pure Rust. Encode: WebCodecs |
| **VP8** | All bitstream versions | NVDEC (Windows, Linux), Media Foundation (Windows) | Key and inter frames, fixed quantizer or target bitrate | — | Decode: WebCodecs, falling back to pure Rust. Encode: WebCodecs |
| **VP9** | Profile 0 (8-bit 4:2:0), profile 1 (8-bit 4:2:2, 4:4:0, 4:4:4 and RGB), profile 2 (10- and 12-bit 4:2:0) and profile 3 (10- and 12-bit 4:2:2, 4:4:0, 4:4:4 and RGB) | Profile 0 and 10-bit profile 2: NVDEC (Windows, Linux), Media Foundation (Windows), VideoToolbox (macOS); 12-bit profile 2: NVDEC | Profile 0 and 10-bit profile 2, key and inter frames | Media Foundation, such as Quick Sync (Windows); VideoToolbox (macOS) | Decode: WebCodecs, falling back to pure Rust. Encode: WebCodecs |

Every decoder returns the same pixels whichever backend runs it. `HardwarePreference::Prefer` picks the fastest backend the host has, `Require` refuses to fall back, and `Avoid` always runs pure Rust. The pure-Rust decoders are checked against reference decoders: bit for bit on libvpx's VP8 and VP9 test vectors, frame for frame against libdav1d for AV1, and frame for frame against FFmpeg for H.264, on x264 streams and on every 8-bit 4:2:0 stream of the ITU-T H.264.1 conformance suite and its monochrome streams, frame-coded and interlaced, its 10-bit 4:2:0 High 10 and High 10 Intra streams, and every 8- and 10-bit 4:2:2 stream of its High 4:2:2 and professional profiles sets. The [platform tables](#platform-expectations) list the order each factory tries its backends in.

### Audio codecs

| Codec | Decode (native) | Encode (native) | Decode (browser) | Encode (browser) |
| --- | --- | --- | --- | --- |
| **AAC-LC** | Media Foundation (Windows), AudioToolbox (macOS), Symphonia in pure Rust (Linux and other targets) | Media Foundation (Windows), AudioToolbox (macOS), zvidlib's own pure-Rust encoder (Linux and other targets, mono through 5.1) | WebCodecs, falling back to Symphonia in pure Rust (mono or stereo) | WebCodecs |
| **HE-AAC v1 (SBR) and v2 (PS)** | AudioToolbox (macOS), `rusty_aac` in pure Rust (Windows, Linux and other targets) | AudioToolbox (macOS), mono or stereo (v2 stereo only). Windows' Media Foundation AAC encoder is asked too, but the stock one rejects HE-AAC, and zvidlib's pure-Rust encoder has no SBR or PS yet, so Windows, Linux and other targets report `Unsupported` | WebCodecs (`mp4a.40.5`, `mp4a.40.29`), falling back to `rusty_aac` in pure Rust (mono or stereo) | WebCodecs (`mp4a.40.5`, `mp4a.40.29`) where `isConfigSupported()` accepts it |
| **Opus** | `opus-pure`, a pure-Rust port of libopus | `opus-pure` (mono, stereo, and 3 to 8 channels up to 7.1 as mapping family 1 multistream) | WebCodecs, falling back to pure Rust | WebCodecs, falling back to pure Rust (also when WebCodecs refuses more than two channels) |
| **Vorbis** | Pure Rust (Symphonia-derived, up to 8 channels) | Pure-Rust port of libvorbis 1.3.7, bit-identical packets | WebCodecs, falling back to pure Rust | Pure Rust |
| **FLAC** | Pure Rust (Symphonia's FLAC decoder, up to 8 channels, lossless to 24 bits) | zvidlib's own pure-Rust lossless encoder (16- or 24-bit, up to 8 channels) | WebCodecs, falling back to pure Rust | Pure Rust |
| **MP3** (MPEG-1, 2 and 2.5 Layer III; Layers I and II too) | Symphonia in pure Rust (mono or stereo) | zvidlib's own pure-Rust Layer III encoder (MPEG-1 at 32, 44.1 and 48 kHz and MPEG-2 at 16, 22.05 and 24 kHz, mono or joint stereo, constant or variable bit rate) | WebCodecs (`mp3`), falling back to pure Rust | None |
| **PCM** (uncompressed: 8-, 16-, 24- and 32-bit integers, 32- and 64-bit floats; G.711 A-law and μ-law) | Pure Rust (up to 8 channels, lossless to 24-bit integers and 32-bit floats; G.711 codes expand exactly per ITU-T G.711) | Pure Rust (little-endian 16-, 24- or 32-bit integers, 32- or 64-bit floats, up to 8 channels) | Pure Rust | Pure Rust |
| **AC-3** (Dolby Digital) | AudioToolbox (macOS) and Media Foundation (Windows), up to 5.1; zvidlib's own pure-Rust A/52 decoder (mono through 5.1) on every other target and wherever the platform decoder refuses a stream (Windows Server and N editions, whose Dolby MFT does not decode) | zvidlib's own pure-Rust A/52 encoder (mono through 5.1, 32, 44.1 and 48 kHz, 32 to 640 kb/s), or Media Foundation's Dolby Digital encoder (Windows) where it is installed | WebCodecs (`ac-3`), falling back to pure Rust | None |
| **E-AC-3** (Dolby Digital Plus) | AudioToolbox (macOS) and Media Foundation (Windows), up to 7.1; zvidlib's own pure-Rust E-AC-3 decoder (mono through 7.1, with spectral extension, enhanced coupling and the adaptive hybrid transform) on every other target and wherever the platform decoder refuses a stream (Windows Server and N editions). Reduced sample rates (`fscod` 3, now reserved by ETSI TS 102 366) are `Unsupported` | zvidlib's own pure-Rust E-AC-3 encoder (mono through 5.1, and 7.1 as a 5.1 independent substream with a dependent substream; 32, 44.1 and 48 kHz; 32 to 6144 kb/s; standard coding tools, no spectral extension, enhanced coupling or adaptive hybrid transform), or Media Foundation's Dolby Digital Plus encoder (Windows) where it is installed | WebCodecs (`ec-3`), falling back to pure Rust | None |
| **ALAC** (Apple Lossless) | Pure Rust (derived from Symphonia's ALAC decoder; 16, 20, 24 and 32 bits, up to 8 channels, lossless to 24 bits) | zvidlib's own pure-Rust lossless encoder (16- or 24-bit, up to 8 channels) | WebCodecs (`alac`) where the browser decodes it, falling back to pure Rust | None |

### Containers

| Container | Read | Write | Video | Audio |
| --- | --- | --- | --- | --- |
| **MP4** (ISO BMFF) | Ordinary and fragmented files, edit lists, cover art | Seekable MP4 with edit lists, gapless audio trims and generated or supplied cover art | H.264 (`avc1`, `avc3`), HEVC, AV1, VP9 (`vp09`) | AAC, Opus, FLAC (`fLaC`), PCM (`ipcm`, `fpcm`; QuickTime `lpcm`, `sowt`, `twos`, `raw `, `in24`, `in32`, `fl32` and `fl64` read too; G.711 A-law and μ-law read only, QuickTime `alaw` and `ulaw`); MP3 (`mp4a` with `esds` object type `0x6B` or `0x69`; QuickTime `.mp3` read too); AC-3 (`ac-3` with `dac3`; `mp4a` with `esds` object type `0xA5` read too); E-AC-3 (`ec-3` with `dec3`; `mp4a` with `esds` object type `0xA6` read too); ALAC (`alac`, with a `chan` layout for more than two channels; QuickTime `.mov` read too) |
| **WebM** | Seekable files and live `MediaRecorder` captures (unknown-size segments and clusters, every lacing mode) | Seekable WebM with `Cues`, which browsers can seek | AV1, VP8, VP9; H.264 and HEVC read from Matroska | Opus, Vorbis; PCM (Matroska `A_PCM/INT/LIT`, `A_PCM/INT/BIG`, `A_PCM/FLOAT/IEEE`, written with the `matroska` document type; G.711 A-law and μ-law read only, Matroska `A_MS/ACM` with `WAVEFORMATEX` tag `0x0006` or `0x0007`); FLAC (`A_FLAC`, Matroska and WebM) read only; AAC-LC and HE-AAC read only (Matroska `A_AAC`, and the legacy `A_AAC/MPEG2/LC` and `A_AAC/MPEG4/LC` with or without `/SBR`); MP3 (Matroska `A_MPEG/L3`, written with the `matroska` document type and a `CodecDelay` of the encoder's 1105 samples); AC-3 (Matroska `A_AC3`, written with the `matroska` document type and a `CodecDelay` of the encoder's 256 samples); E-AC-3 (Matroska `A_EAC3`, written with the `matroska` document type and a `CodecDelay` of the encoder's 256 samples); ALAC (Matroska `A_ALAC`, written with the `matroska` document type) |
| **MP3** (plain `.mp3` stream) | Not read (MP3 tracks are read from MP4 and Matroska) | `Mp3Muxer`: Layer III frames behind a Xing (variable bit rate) or Info (constant) frame with a seek table and a LAME tag carrying the encoder delay and padding, so players trim to exactly the samples encoded | None | MP3 |

zvidlib detects the container from the bytes, never from a file name or MIME type.

### Platforms

| Target | Status |
| --- | --- |
| Windows (CI: x86_64) | Every codec. Hardware: NVDEC (64-bit), Media Foundation (D3D11), NVENC, Quick Sync, AMF |
| macOS (CI: Apple silicon) | Every codec. Hardware: VideoToolbox, AudioToolbox |
| Linux (CI: x86_64) | Every codec. Hardware: NVDEC (64-bit); encoding is pure Rust |
| Browsers (`wasm32-unknown-unknown`) | Chrome, Edge, Firefox and Safari through WebCodecs, falling back to the pure-Rust decoders. No threads or cross-origin isolation required |

## Quick start

### Rust

```sh
cargo add zvidlib
```

Read exactly frame 400 of a video track:

```rust,ignore
use zvidlib::io::MemorySource;
use zvidlib::{
    CancellationToken, CodecProfile, ColorRange, ExactFrameReader, FrameIndex, HardwarePreference,
    Limits, Mp4Demuxer, Mp4DemuxerOptions, PixelFormat, TrackKind, VideoDecoderConfig,
    native_av1_video_decoder_factory,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `pollster` (or any executor) drives zvidlib's async I/O; in-memory sources never wait.
    let source = MemorySource::new(std::fs::read("clip.mp4")?);
    let movie = pollster::block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default()))?;
    let track = movie.tracks.iter().find(|t| t.kind == TrackKind::Video).ok_or("no video")?;

    let limits = Limits::default();
    let samples = pollster::block_on(track.to_encoded_video_samples(&source, &limits))?;
    let config = VideoDecoderConfig {
        codec: track.codec,
        profile: CodecProfile::Av1Main,
        coded_dimensions: track.dimensions.ok_or("no dimensions")?,
        output_format: PixelFormat::Rgba8,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Prefer,
        configuration: track.decoder_config.clone(),
    };
    let factory = native_av1_video_decoder_factory();
    let mut reader = ExactFrameReader::new(&factory, config, samples, limits)?;

    // Exactly presentation frame 400, never the nearest keyframe.
    let frame = reader.get(FrameIndex(400), &CancellationToken::new())?;
    println!("{}x{} {:?}", frame.dimensions.width, frame.dimensions.height, frame.pixel_format);
    Ok(())
}
```

Encode 90 RGBA frames to a VP9 MP4, in hardware where the host has a VP9 encoder:

```rust,ignore
use zvidlib::io::MemorySink;
use zvidlib::mp4::{Mp4Muxer, Mp4TrackConfig, Mp4TrackFormat};
use zvidlib::{
    Codec, CodecProfile, ColorRange, CpuFrameSource, FrameIndex, FrameSource, HardwarePreference,
    Limits, Orientation, PixelFormat, Plane, VideoDimensions, VideoEncoderConfig,
    VideoEncoderFactory, VideoFrame, native_vp9_video_encoder_factory,
};
use pollster::block_on;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let size = VideoDimensions::new(640, 360, &limits)?;
    let mut encoder = native_vp9_video_encoder_factory().create(
        &VideoEncoderConfig {
            codec: Codec::Vp9,
            profile: CodecProfile::Vp9Profile0,
            coded_dimensions: size,
            input_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Prefer,
            timescale: 30,
            frame_duration: 1, // 30 fps
            configuration: Vec::new(),
            color_description: None,
        },
        &limits,
    )?;
    let track = Mp4TrackConfig {
        encoder: encoder.config().clone(),
        format: Mp4TrackFormat::Video(size),
    };
    let mut muxer = block_on(Mp4Muxer::new(MemorySink::new(), vec![track], 1_000))?;

    for n in 0..90_u64 {
        let rgba = vec![(n * 3) as u8; 640 * 360 * 4]; // your renderer's pixels
        let plane = Plane { data: rgba, stride: 640 * 4 };
        let frame = VideoFrame::new(size, PixelFormat::Rgba8, ColorRange::Limited, vec![plane], &limits)?;
        let source = FrameSource::Cpu(CpuFrameSource { frame: &frame, orientation: Orientation::TopLeft });
        for sample in block_on(encoder.encode(FrameIndex(n), source))? {
            block_on(muxer.write_sample(0, sample))?;
        }
    }
    for sample in block_on(encoder.finish())? {
        block_on(muxer.write_sample(0, sample))?;
    }
    std::fs::write("out.mp4", block_on(muxer.finish())?.into_inner())?;
    Ok(())
}
```

`MediaOutput` wraps the same encoder and muxer contracts for synchronized video and audio, enforcing consecutive `put_video(n)` and `put_audio(n)` indices and frame-aligned audio. `WebmDemuxer` and `WebmMuxer` are drop-in replacements for the MP4 types. [`examples/`](examples/README.md) has runnable native OpenGL playback with audio, scrubbing and seek previews.

### JavaScript

Install the browser package from npm:

```sh
npm install zvidlib
```

Open a file and read an exact frame:

```js
import init, { MediaInput, errorCode } from "zvidlib";

await init();

const input = await MediaInput.open(await (await fetch("clip.mp4")).blob());
const video = input.video(0);
try {
  const frame = await video.get(400n); // BigInt frame index, exact
  ctx.putImageData(new ImageData(new Uint8ClampedArray(frame.pixels), frame.width, frame.height), 0, 0);
} catch (error) {
  console.log(errorCode(error)); // e.g. "UNSUPPORTED" when no decoder can handle the track
}
input.close();
```

Play and seek a remote MP4 or WebM without downloading it: `OnDemandPlayback` reads only the container's header and index and the compressed samples playback reaches, with HTTP range requests (or from a `Blob`), into byte-budgeted caches. No call waits on the network; one that needs a sample not loaded yet throws `WOULD_BLOCK`, and `prefetch()` loads it:

```js
import init, { OnDemandPlayback, errorCode } from "zvidlib";

await init();

const playback = await OnDemandPlayback.open("https://example.com/clip.mp4", {
  audioContext: new AudioContext(), // its clock times playback: create it in a click handler
  videoBudgetBytes: 16 * 1024 * 1024,
});
function render() {
  try {
    if (!playback.isPlaying) playback.play();
    const { picture } = playback.present(); // null until the clock reaches a new frame
    if (picture) ctx.putImageData(new ImageData(new Uint8ClampedArray(picture.pixels), picture.width, picture.height), 0, 0);
  } catch (error) {
    if (errorCode(error) !== "WOULD_BLOCK") throw error;
    playback.prefetch();
  }
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```

Playback is addressed by time: `playback.seek(12.5)` moves it to 12.5 seconds, and `present()` gives the `time` of the frame it returns. A WebM with `Cues` opens from its header and `Cues` alone, however long it is, and its blocks are indexed as playback reaches them, so its `frameCount` is `null`. The server must answer range requests and, cross-origin, expose `Content-Range` through CORS. Video decodes through WebCodecs when the browser supports the track, and on zvidlib's software decoders otherwise (`playback.videoDecoder` says which); AAC, Opus, Vorbis, FLAC, ALAC and MP3 audio decode through WebCodecs or zvidlib's software decoders, and PCM audio through zvidlib's software decoder. AC-3 and E-AC-3 audio decode through WebCodecs (`ac-3`, `ec-3`) where the browser supports them, and through zvidlib's pure-Rust decoders elsewhere. A video with no audio track needs no `audioContext`: it plays on `performance.now()`, or on the context's clock when one is given.

Record a canvas to WebM (or `"mp4"`) with synchronized Opus audio:

```js
import init, { AudioBuffer, CreateOptions, MediaOutput, SampleRange, VideoFrame } from "zvidlib";

await init();

const options = new CreateOptions("webm");
options.videoCodec = "vp9"; // "av1", "vp8" or "vp9" for WebM; "av1", "h264", "hevc", "hevc-main10" or "vp9" for MP4
options.setTimeline(30, 1, 48_000); // 30 fps video, 48 kHz audio
const output = await MediaOutput.create(options);

for (let n = 0n; n < 90n; n++) {
  draw(ctx, n);
  const { data } = ctx.getImageData(0, 0, width, height);
  await output.video(0).put(n, VideoFrame.rgba(width, height, data));
  const start = n * 1600n; // 48 000 / 30 samples per frame
  await output.audio(0).put(n, new AudioBuffer(new SampleRange(start, start + 1600n), 48_000, 2, pcm(start)));
}

const blob = await output.finish(); // Blob { type: "video/webm" }
```

The [landing page demo](https://lsegal.github.io/zvidlib/#demo) does both live in your browser, and [`examples/web_canvas`](examples/web_canvas) and [`examples/web_encode`](examples/web_encode) are complete WebGL playback and encoding pages.

## Reference

### Data paths

Video frames support two families of destination and source:

- CPU-backed planes with explicit pixel format, dimensions, stride, color space, and transfer metadata.
- GPU-backed images associated with a GL texture or framebuffer on native targets, and a WebGL texture or framebuffer in browsers.

GPU interop is capability-based. A backend may share an image without a copy, copy on the GPU, or fall back through CPU memory. Callers can require a particular behavior and receive an unsupported-capability error instead of an implicit expensive fallback.

Audio buffers carry their sample format, channel layout, sample rate, exact timeline interval, and any priming or padding information needed for gapless synchronization.

### Platform expectations

| Capability | Native | WebAssembly/browser |
| --- | --- | --- |
| Input/output | Files, memory, caller storage | `Blob`, streams, memory, File System Access handles when supplied |
| Video acceleration | Pluggable software or platform backend | WebCodecs when available, otherwise the pure-Rust software decoder |
| Graphics | OpenGL-family context supplied by caller | WebGL context supplied by caller |
| Audio | Raw buffers and default-device PCM output | Web Audio buffers/nodes supplied by caller |
| Concurrency | Worker threads where safe | Async tasks; workers/threads only when browser isolation permits |

Codec and hardware availability varies by browser and operating system. Opening media reports capabilities explicitly, so supporting a container doesn't mean every platform can encode or decode every codec it carries.

The native HEVC Main backends each factory can select, in the order it tries them. `Avoid` always takes the pure-Rust backend; `Require` takes only the hardware ones.

| HEVC Main | Windows | macOS | Linux |
| --- | --- | --- | --- |
| Decode (`native_hevc_video_decoder_factory`) | NVDEC (64-bit), Media Foundation (D3D11), then pure Rust | VideoToolbox, then pure Rust | NVDEC (64-bit), then pure Rust |
| Encode (`native_hevc_video_encoder_factory`) | Media Foundation hardware (NVENC, Quick Sync, AMF), then Media Foundation software, then pure Rust | VideoToolbox hardware, then pure Rust | pure Rust |

To tag HEVC output as HDR10 or HLG, set `VideoEncoderConfig::color_description` to `ColorDescription::HDR10`, `ColorDescription::HLG`, or any other ITU-T H.273 primaries, transfer and matrix. The pure-Rust, VideoToolbox and Media Foundation HEVC encoders write it into the SPS VUI and convert RGB input with its matrix (BT.601, BT.709 or BT.2020), and `Mp4Muxer` copies it into an `nclx` `colr` box, which `Mp4Demuxer` reports as `Track::color_description` and `Track::color_range`. Leaving it `None` keeps output unsignaled.

The HEVC decoder also takes HEVC Main 10 (`CodecProfile::HevcMain10`, 8- to 10-bit 4:2:0) and the HEVC Range Extensions profiles (`CodecProfile::HevcRext`, 8- to 12-bit 4:0:0, 4:2:0, 4:2:2 and 4:4:4, such as 10-bit 4:2:2 camera recordings) on every platform, always in pure Rust. The HEVC encoder takes Main 10 too, in pure Rust: from `PixelFormat::Yuv420p10` input or from limited-range `Rgba8` or `Bgra8` converted to 10-bit 4:2:0, at every operating point Main takes. It also encodes the HEVC Range Extensions profiles (`CodecProfile::HevcRext`) in pure Rust, at every operating point: Main 12 from `Yuv420p12`, Main 4:2:2 10 and 12 from `Yuv422p10` and `Yuv422p12`, Main 4:4:4 10 and 12 from `Yuv444p10` and `Yuv444p12`, and 8-bit Main 4:4:4 from limited-range `Rgba8` or `Bgra8`, converted with full-resolution chroma. The lossless operating point keeps every sample, and zvidlib's decoder and FFmpeg decode the streams identically. For target-bitrate Main 4:2:2 10, Main 4:4:4 10 and 8-bit Main 4:4:4, `Prefer` and `Require` use a hardware encoder where the host has one that codes the profile (see the encoder table below); otherwise, and for the 12-bit profiles, `Prefer` takes the pure-Rust encoder and `Require` reports `HardwareUnavailable`. An input format no Range Extensions profile is coded from, such as `Yuv420p10` (Main 10's), is `UnsupportedProfile`; the AV1 encoder encodes 10-bit Main the same way, from `Yuv420p10` input or, when its configuration's fourth byte is `10`, from limited-range `Rgba8` or `Bgra8`, with key and inter frames, lossless or quantized; for target-bitrate configurations `Prefer` and `Require` use a hardware Main 10 encoder where the host has one (see the encoder table below). The VP9 decoder takes VP9 profile 2 (`CodecProfile::Vp9Profile2`, 10- and 12-bit 4:2:0) on every platform in pure Rust too, and the VP9 encoder encodes 10-bit profile 2 in pure Rust: from `PixelFormat::Yuv420p10` input or from limited-range `Rgba8` or `Bgra8` converted to 10-bit 4:2:0, with the key and inter frames and quantizer settings of profile 0. Its `vpcC`, and the MP4 `colr` box and WebM `Colour` element written from it, declare the configuration's `color_description`, such as `ColorDescription::HDR10`; `Prefer` and `Require` use a hardware encoder that codes profile 2 where the host has one. VP9 profiles 1 and 3 (`CodecProfile::Vp9Profile1` and `CodecProfile::Vp9Profile3`: 8-, 10- and 12-bit 4:2:2, 4:4:0 and 4:4:4, and RGB) always decode in pure Rust. The AV1 decoder decodes AV1 High (`CodecProfile::Av1High`, 4:4:4) and Professional (`CodecProfile::Av1Professional`, 4:2:2 and 12-bit) tracks in pure Rust on every platform; only Main-profile 8- and 10-bit 4:2:0 tracks use the hardware decoders.

**Dolby Vision profile 5.** The pure-Rust HEVC decoder reconstructs Dolby Vision profile 5 by default. A profile 5 base layer is coded in Dolby's IPT-PQ-c2 signal rather than YCbCr, and shows a green and purple cast when displayed as it is. When a track's samples carry profile 5 RPUs (HEVC NAL unit type 62), `native_hevc_video_decoder_factory()` applies each frame's RPU reshaping curves (the polynomial and MMR pieces) and its IPT-to-LMS and LMS-to-RGB matrices, so `Yuv420p10` frames come back as HDR10 Y'CbCr (PQ transfer, BT.2020 primaries, limited range) and `Rgba8` frames as PQ-coded BT.2020 R'G'B'. RPUs that reuse an earlier RPU's mapping are resolved in decode order. `zvidlib::dolby_vision::Profile5Reshaper` and `Profile5Reshaping::apply` do the same for a base-layer frame you decoded yourself. Limits: this is Dolby's reference reconstruction, not tone mapping for a particular display; [`zvidlib::tone_map`](#tone-mapping) does that. Chroma is upsampled by repeating samples, not with the RPU's resampling filters. Only 10-bit single-layer HEVC streams are covered, so AV1 profile 10.0, which also uses IPT-PQ-c2, is not. A frame whose RPU zvidlib cannot parse keeps the previous frame's reshaping, or stays the raw base layer when there is none. Profile 5 is recognized from the RPUs themselves, whatever the track's sample entry says. zvidlib's hardware HEVC backends never decode 10-bit streams, so profile 5 always takes the pure-Rust path, and the browser's `WebCodecs` decoder does not reconstruct it.

Decoded frames say what color they are coded in. A reader opened on a container track (the on-demand player, and `ExactFrameReader::with_color_description(track.coded_color_description())` for your own reader) tags every `VideoFrame` with a `color_description`: the track's MP4 `colr` box, or else the primaries, transfer and matrix its `hvcC` VUI, `av1C` sequence header or `vpcC` signals, so HDR10 and HLG video comes back tagged `ColorDescription::HDR10` or `ColorDescription::HLG`. A frame from a stream that signals nothing has `None`.

Decoders return `Rgba8` frames by default. For 10-bit AV1, HEVC Main 10 or H.264 High 10, set `output_format: PixelFormat::Yuv420p10` and `native_av1_video_decoder_factory()`, `native_hevc_video_decoder_factory()` or `native_h264_video_decoder_factory()` returns the decoded Y, U and V samples unchanged, each in a little-endian 16-bit word (FFmpeg's `yuv420p10le` layout), so HDR and other 10-bit video keeps its full precision. Only 10-bit 4:2:0 AV1, HEVC and H.264 High 10 (`CodecProfile::H264High10`) tracks accept that format; HEVC decodes them in software, and H.264 on the backends the table below lists. 10-bit 4:2:2 and 4:4:4 AV1 tracks and 12-bit ones take the matching `Yuv422p10`, `Yuv444p10`, `Yuv420p12`, `Yuv422p12` or `Yuv444p12` format the same way (a monochrome track takes the 4:2:0 one, with neutral chroma). 10-bit 4:2:2 H.264 High 4:2:2 tracks (`CodecProfile::H264High422`) take `Yuv422p10` the same way, decoded in software.

| Decode | Windows | macOS | Linux |
| --- | --- | --- | --- |
| H.264 Baseline, Main, High (`native_h264_video_decoder_factory`) | NVDEC (64-bit), Media Foundation (D3D11), then pure Rust | VideoToolbox, then pure Rust | NVDEC (64-bit), then pure Rust |
| H.264 High 10, 10-bit 4:2:0 (`native_h264_video_decoder_factory`) | NVDEC (64-bit) where the GPU's decode caps report the format, then pure Rust | VideoToolbox where the Mac decodes the format in hardware, then pure Rust | NVDEC (64-bit) where the GPU's decode caps report the format, then pure Rust |
| H.264 High 4:2:2, 8- and 10-bit 4:2:2 (`native_h264_video_decoder_factory`) | NVDEC (64-bit) where the GPU's decode caps report the format, then pure Rust | VideoToolbox where the Mac decodes the format in hardware, then pure Rust | NVDEC (64-bit) where the GPU's decode caps report the format, then pure Rust |
| VP8 (`native_vp8_video_decoder_factory`) | NVDEC (64-bit), Media Foundation (D3D11), then pure Rust | pure Rust | NVDEC (64-bit), then pure Rust |
| VP9 profile 0 (`native_vp9_video_decoder_factory`) | NVDEC (64-bit), Media Foundation (D3D11), then pure Rust | VideoToolbox, then pure Rust | NVDEC (64-bit), then pure Rust |
| AV1 Main, High, Professional (`native_av1_video_decoder_factory`) | NVDEC (64-bit), Media Foundation (D3D11), then pure Rust | VideoToolbox, then pure Rust | NVDEC (64-bit), then pure Rust |

Media Foundation's H.264 decoder outputs 8-bit 4:2:0 only, so it never takes a High 10 or High 4:2:2 track, and 9-bit tracks, which no platform surface format carries, always decode in pure Rust. A backend that takes one of these tracks reads its 10-bit or 4:2:2 picture back and converts it with the pure-Rust decoder's own conversion, so the frames are the same whichever backend decodes them. An Apple M1, for one, decodes both formats in VideoToolbox.

Every native encoder, by operating system, and what does the encoding. A *hardware* encoder runs on the GPU or media engine. A *platform* encoder is the operating system's own codec; it reports `CodecImplementation::Hardware` because zvidlib runs none of the codec itself. A *software* encoder is zvidlib's own pure-Rust code and reports `CodecImplementation::Software`. `VideoEncoder::implementation()` and `backend_name()` report which one a created video encoder is.

| Encoder | Windows | macOS | Linux |
| --- | --- | --- | --- |
| HEVC Main (`native_hevc_video_encoder_factory`) | **Hardware**: Media Foundation (NVENC, Quick Sync, AMF) for `Prefer`/`Require` target-bitrate configurations, with `Prefer` falling back to Media Foundation's **software** HEVC encoder. **Software**: pure Rust for `Avoid`, lossless, fixed QP, and the last `Prefer` fallback | **Hardware**: VideoToolbox for `Prefer`/`Require` target-bitrate configurations (`Rgba8`/`Bgra8`, even dimensions). **Software**: pure Rust for `Avoid`, lossless, fixed QP, and the `Prefer` fallback | **Software**: pure Rust; `Require` reports `HardwareUnavailable` |
| H.264 Baseline, Main or High (`native_h264_video_encoder_factory`) | **Hardware**: Media Foundation (NVENC, Quick Sync, AMF) for `Prefer`/`Require` target-bitrate configurations, with `Prefer` falling back to Windows' **software** H.264 Media Foundation encoder. **Software**: pure Rust (Constrained Baseline with CAVLC, Main with CABAC and B-frames, or High, which adds 8x8 transforms) for `Avoid` and for what Media Foundation does not take, with `Avoid` falling back to Media Foundation's software encoder for what pure Rust does not take, such as `Yuv420p8` input | **Hardware**: VideoToolbox for `Prefer`/`Require` target-bitrate configurations (`Rgba8`/`Bgra8`, even dimensions). **Software**: pure Rust (Constrained Baseline, Main or High) for `Avoid`, fixed QP, and the `Prefer` fallback | **Software**: pure Rust (Constrained Baseline, Main or High); `Require` reports `HardwareUnavailable` |
| H.264 High 10, 10-bit 4:2:0 (`native_h264_video_encoder_factory`) | **Hardware**: Media Foundation (NVENC, Quick Sync, AMF) on adapters whose encoder accepts `eAVEncH264VProfile_High10`, for `Prefer`/`Require` target-bitrate configurations (`Yuv420p10` fed as P010). **Software**: pure Rust (High 10 with CABAC, B-frames and 8x8 transforms, `Yuv420p10` input) for `Avoid`, fixed QP, and `Prefer` without one | **Hardware**: VideoToolbox on Macs whose hardware encoder lists a High 10 profile level (none does yet), for `Prefer`/`Require` target-bitrate configurations (`Yuv420p10`). **Software**: pure Rust otherwise, as on Windows | **Software**: pure Rust; `Require` reports `HardwareUnavailable` |
| H.264 High 4:2:2, 8- and 10-bit 4:2:2 (`native_h264_video_encoder_factory`) | **Hardware**: Media Foundation (NVENC, Quick Sync, AMF) on adapters whose encoder accepts `eAVEncH264VProfile_422` with ARGB32 input, for `Prefer`/`Require` 8-bit target-bitrate configurations (`Rgba8`/`Bgra8`). **Software**: pure Rust (High 4:2:2 with CABAC, B-frames and 8x8 transforms, `Rgba8`/`Bgra8` input at 8 bits or `Yuv422p10` at 10) for `Avoid`, fixed QP, 10-bit, and `Prefer` without one | **Hardware**: VideoToolbox on Macs whose hardware encoder lists `kVTProfileLevel_H264_High422_AutoLevel`, for `Prefer`/`Require` 8-bit target-bitrate configurations (`Rgba8`/`Bgra8`, even dimensions). **Software**: pure Rust otherwise, as on Windows | **Software**: pure Rust; `Require` reports `HardwareUnavailable` |
| AV1 Main, 8-bit 4:2:0 and monochrome and 10-bit 4:2:0 (`native_av1_video_encoder_factory`) | **Hardware**: Media Foundation (NVENC on RTX 40 and later, Quick Sync on Arc and later, AMF on RDNA 3 and later) for `Prefer`/`Require` quantized configurations (nonzero `base_q_idx`; `Rgba8`/`Bgra8`/`Yuv420p8`, limited range, even dimensions). **Software**: pure Rust for `Avoid`, lossless, `Gray8`, `Yuv420p10`, and for `Prefer` without one | **Hardware**: VideoToolbox for `Prefer`/`Require` quantized configurations (`Rgba8`/`Bgra8`, limited range, even dimensions) on Macs whose media engine encodes AV1. **Software**: pure Rust for `Avoid`, lossless, `Gray8`, `Yuv420p10`, and for `Prefer` without one | **Software**: pure Rust; `Require` reports `HardwareUnavailable` |
| HEVC Main 10 (`native_hevc_video_encoder_factory` with `CodecProfile::HevcMain10`) | **Hardware**: Media Foundation (NVENC, Quick Sync, AMF) on adapters whose encoder offers Main 10, for `Prefer`/`Require` target-bitrate configurations (`Rgba8`/`Bgra8`/`Yuv420p10`, even dimensions; `Yuv420p10` is fed as P010). `Prefer` without one falls back to the pure-Rust encoder | **Hardware**: VideoToolbox on Macs whose media engine encodes Main 10, for `Prefer`/`Require` target-bitrate configurations (`Rgba8`/`Bgra8`/`Yuv420p10`, even dimensions). `Prefer` without one falls back to the pure-Rust encoder | Pure Rust only; `Require` reports `HardwareUnavailable` |
| HEVC Range Extensions: Main 12, Main 4:2:2 10 and 12, Main 4:4:4 8-, 10- and 12-bit (`native_hevc_video_encoder_factory` with `CodecProfile::HevcRext`) | **Hardware**: Media Foundation (NVENC, Quick Sync, AMF) on adapters whose encoder offers the profile, for `Prefer`/`Require` target-bitrate Main 4:2:2 10 (`Yuv422p10`, fed as Y210), Main 4:4:4 10 (`Yuv444p10`, fed as Y410) and 8-bit Main 4:4:4 (`Rgba8`/`Bgra8`, fed as AYUV), even dimensions. **Software**: pure Rust for `Avoid`, the 12-bit profiles, lossless, fixed QP, and for `Prefer` without one | **Hardware**: VideoToolbox on Macs whose media engine encodes the profile (an Apple M1 does), for `Prefer`/`Require` target-bitrate Main 4:2:2 10 (`Yuv422p10`), Main 4:4:4 10 (`Yuv444p10`) and 8-bit Main 4:4:4 (`Rgba8`/`Bgra8`), even dimensions. **Software**: pure Rust for `Avoid`, the 12-bit profiles, lossless, fixed QP, and for `Prefer` without one | Pure Rust only; `Require` reports `HardwareUnavailable` |
| VP8 (`native_vp8_video_encoder_factory`) | **Software**: pure Rust; `Require` reports `HardwareUnavailable` | **Software**: pure Rust; `Require` reports `HardwareUnavailable` | **Software**: pure Rust; `Require` reports `HardwareUnavailable` |
| VP9 profiles 0 and 2 (`native_vp9_video_encoder_factory`) | **Hardware**: Media Foundation (for example Quick Sync) for `Prefer`/`Require` where the adapter has a VP9 encoder. **Software**: pure Rust for `Avoid`, and for `Prefer` without one | **Hardware**: VideoToolbox for `Prefer`/`Require` on Macs with a VP9 encoder. **Software**: pure Rust for `Avoid`, and for `Prefer` without one | **Software**: pure Rust; `Require` reports `HardwareUnavailable` |
| AAC-LC (`native_aac_audio_encoder_factory`, `aac_audio_encoder_factory`) | **Platform**: Media Foundation AAC encoder MFT (44.1 or 48 kHz, mono or stereo). **Software**: zvidlib's pure-Rust AAC-LC encoder for `Avoid`, other rates, and three to six channels | **Platform**: AudioToolbox (mono or stereo). **Software**: the pure-Rust encoder for `Avoid` and three to six channels | **Software**: the pure-Rust encoder (every MPEG-4 rate, mono through 5.1); `Require` reports `HardwareUnavailable` |
| HE-AAC v1 and v2 (the same factories with `CodecProfile::AacHighEfficiency` or `AacHighEfficiencyV2`) | **Platform**: the Media Foundation AAC encoder MFT when it accepts an HE-AAC profile (44.1 or 48 kHz); the stock MFT rejects them, so this is normally `HardwareUnavailable`. No software fallback: `Avoid` reports `UnsupportedProfile` | **Platform**: AudioToolbox (16 to 48 kHz, mono or stereo; v2 stereo only). No software fallback: `Avoid` reports `UnsupportedProfile` | None: `HardwareUnavailable`, or `UnsupportedProfile` for `Avoid` |
| Opus (`native_opus_audio_encoder_factory`) | **Software**: `opus-pure`, a pure-Rust port of libopus (48 kHz, mono or stereo, or 3 to 8 channels in the Vorbis order as a mapping family 1 multistream) | **Software**: `opus-pure` | **Software**: `opus-pure` |
| Vorbis (`native_vorbis_audio_encoder_factory`) | **Software**: zvidlib's port of the libvorbis 1.3.7 encoder (mono or stereo, every rate libvorbis supports) | **Software**: the libvorbis port | **Software**: the libvorbis port |
| FLAC (`native_flac_audio_encoder_factory`) | **Software**: zvidlib's pure-Rust FLAC encoder (16- or 24-bit, one to eight channels, any FLAC rate) | **Software**: the pure-Rust FLAC encoder | **Software**: the pure-Rust FLAC encoder |
| AC-3 (`native_ac3_audio_encoder_factory`, `ac3_audio_encoder_factory`) | **Platform**: Media Foundation's Dolby Digital encoder MFT for `Prefer`/`Require` where it is installed and accepts the configuration. **Software**: zvidlib's pure-Rust A/52 encoder for `Avoid` and wherever the MFT is missing or refuses (mono through 5.1, 32, 44.1 and 48 kHz, 32 to 640 kb/s) | **Software**: the pure-Rust encoder; `Require` reports `HardwareUnavailable` | **Software**: the pure-Rust encoder; `Require` reports `HardwareUnavailable` |
| E-AC-3 (`native_eac3_audio_encoder_factory`, `eac3_audio_encoder_factory`) | **Platform**: Media Foundation's Dolby Digital Plus encoder MFT for `Prefer`/`Require` where it is installed and accepts the configuration. **Software**: zvidlib's pure-Rust E-AC-3 encoder for `Avoid` and wherever the MFT is missing or refuses (mono through 5.1 and 7.1, 32, 44.1 and 48 kHz, 32 to 6144 kb/s) | **Software**: the pure-Rust encoder; `Require` reports `HardwareUnavailable` | **Software**: the pure-Rust encoder; `Require` reports `HardwareUnavailable` |
| ALAC (`native_alac_audio_encoder_factory`) | **Software**: zvidlib's pure-Rust ALAC encoder (16- or 24-bit, one to eight channels, any rate) | **Software**: the pure-Rust ALAC encoder | **Software**: the pure-Rust ALAC encoder |
| MP3 (`native_mp3_audio_encoder_factory`, `mp3_audio_encoder_factory`) | **Software**: zvidlib's pure-Rust Layer III encoder (mono or stereo; MPEG-1 at 32, 44.1 and 48 kHz, 32 to 320 kb/s; MPEG-2 at 16, 22.05 and 24 kHz, 8 to 160 kb/s; constant or variable bit rate) | **Software**: the pure-Rust MP3 encoder | **Software**: the pure-Rust MP3 encoder |
| PCM (`native_pcm_audio_encoder_factory`) | **Software**: pure Rust (little-endian 16-, 24- or 32-bit integers or 32- or 64-bit floats, one to eight channels, any rate) | **Software**: pure Rust | **Software**: pure Rust |

| Audio decoder | Windows | macOS | Linux |
| --- | --- | --- | --- |
| AAC-LC (`NativeAacDecoder`) | **Platform**: Media Foundation AAC decoder MFT (mono or stereo) | **Platform**: AudioToolbox (mono or stereo) | **Software**: Symphonia's AAC decoder (mono or stereo) |
| HE-AAC v1 and v2 (`NativeAacDecoder`) | **Software**: `rusty_aac`'s AAC decoder (mono or stereo; v2's mono core decodes to stereo) | **Platform**: AudioToolbox (mono or stereo; v2's mono core decodes to stereo) | **Software**: `rusty_aac`'s AAC decoder (mono or stereo; v2's mono core decodes to stereo) |
| Opus (`NativeOpusDecoder`) | **Software**: `opus-pure` | **Software**: `opus-pure` | **Software**: `opus-pure` |
| Vorbis (`NativeVorbisDecoder`) | **Software**: vendored Symphonia Vorbis decoder | **Software**: vendored Symphonia Vorbis decoder | **Software**: vendored Symphonia Vorbis decoder |
| FLAC (`NativeFlacDecoder`) | **Software**: Symphonia's FLAC decoder | **Software**: Symphonia's FLAC decoder | **Software**: Symphonia's FLAC decoder |
| MP3 (`NativeMp3Decoder`) | **Software**: Symphonia's MPEG audio decoder (mono or stereo) | **Software**: Symphonia's MPEG audio decoder | **Software**: Symphonia's MPEG audio decoder |
| PCM (`NativePcmDecoder`) | **Software**: pure Rust | **Software**: pure Rust | **Software**: pure Rust |
| AC-3 and E-AC-3 (`NativeAc3Decoder`) | **Platform**: Media Foundation's Dolby decoder MFT (up to 5.1, 7.1 for E-AC-3); on Windows Server and N editions, whose MFT does not decode, both fall back to zvidlib's pure-Rust decoders | **Platform**: AudioToolbox (up to 5.1, 7.1 for E-AC-3), falling back to the pure-Rust decoders | **Software**: zvidlib's pure-Rust AC-3 (mono through 5.1) and E-AC-3 (mono through 7.1) decoders |
| ALAC (`NativeAlacDecoder`) | **Software**: pure-Rust ALAC decoder derived from Symphonia's | **Software**: pure-Rust ALAC decoder derived from Symphonia's | **Software**: pure-Rust ALAC decoder derived from Symphonia's |

What each backend accepts, how it is verified, and the full browser API surface are described in the [backend and API reference](ARCHITECTURE.md#appendix-backend-and-api-reference) at the end of `ARCHITECTURE.md`.

### Dolby Vision

`zvidlib::dolby_vision` detects Dolby Vision streams and reads, edits and writes the per-frame Dolby Vision metadata, the reference processing unit (RPU), on every target, WebAssembly included, in pure Rust. Apart from profile 5 reconstruction and profile 7 composition (below), it does not decode or reshape Dolby Vision pictures: any other Dolby Vision track decodes as its base layer's codec, the way any other HEVC, AV1 or H.264 track does. `zvidlib::tone_map` tone maps decoded pictures, as [Tone mapping](#tone-mapping) describes.

| | Supported |
| --- | --- |
| Detection in MP4 / MOV | A `dvcC`, `dvvC` or `dvwC` box in the sample entry: `dvh1` and `dvhe` (HEVC), `dav1` (AV1), `dva1` and `dvav` (H.264), and `hvc1`, `hev1`, `av01`, `avc1` and `avc3` entries that carry one |
| Detection in Matroska / WebM | A track's `BlockAdditionMapping` whose `BlockAddIDType` is `dvcC`, `dvvC` or `dvwC` |
| Detection in MPEG-TS | `DolbyVisionDescriptor::parse` reads a `DOVI_video_stream_descriptor` (tag `0xB0`). zvidlib has no transport stream demuxer yet, so the parser is there for one to call |
| Stream info | `Track::dolby_vision` holds the configuration record as a `DolbyVisionConfig`: version, profile, level, RPU, enhancement-layer and base-layer flags, and base-layer signal compatibility ID. `DolbyVisionConfig::profile_kind` names the profile, taking profile 8's and 10's sub-profile from the compatibility ID: 5, 7, 8.1, 8.2, 8.4, 9, 10, 10.1, 10.2 and 10.4, and any other pair as `DolbyVisionProfile::Other`. Its `Display` form is the usual name, such as `8.1` |
| Remux and trim | On all targets, pass `&[(0, track.dolby_vision.unwrap())]` to `Mp4Muxer::new_for_remux` or `WebmMuxer::new_for_remux` for output track 0. Copy complete HEVC (profiles 4, 5, 7, 8) or AV1 (10) samples starting at a sync point and rebase timestamps. Matroska carries the mapping. Profile 7 stays dual-layer in its original stream. Conversion to 8.1 and separate enhancement tracks are unsupported. |
| Base layer | For an explicit strip, write `dolby_vision::base_layer_sample(&track, data)?` for each sample with an empty mapping list. Fresh encodes use the ordinary constructor. Profile 5 needs color conversion before conventional playback. |
| Carriage | HEVC NAL units of type 62 (`hevc_sample_rpu` for MP4 and Matroska samples, `hevc_annex_b_rpu` for Annex B access units, `Rpu::from_hevc_nal` and `Rpu::to_hevc_nal`); AV1 ITU-T T.35 metadata OBUs with Dolby's EMDF wrapper (`av1_temporal_unit_rpu`, `Rpu::from_av1_t35`, `Rpu::to_av1_t35` and `Rpu::to_av1_metadata_obu`) |
| RPU syntax | `rpu_type` 2: the header and sequence information, polynomial and MMR mapping curves, linear dead-zone NLQ parameters, and the display-management payload with its content mapping version 2.9 and 4.0 extension blocks. That covers the RPUs of profiles 5, 7, 8 and 10 |
| Typed levels | L1 (frame min/max/avg PQ), L2 (trims per target peak), L5 (active area), L6 (MaxCLL, MaxFALL and mastering luminance) and L8 (content mapping version 4.0 trims per target display, with its optional mid-contrast, clip trim, saturation and hue fields) through `DmData::level1` and its siblings, edited with `DmData::set` |
| Other levels | L3, L4, L9, L10, L11, L254, L255 and unknown ones are kept as raw `ExtBlock` payload bits and written back unchanged |
| Round trip | An RPU parsed and written without edits is byte-identical; `Rpu::to_bytes` recomputes `rpu_data_crc32` after edits, and parsing rejects an RPU whose CRC does not match |

Profiles 8.1 (HDR10), 8.2 (SDR) and 8.4 (HLG) over HEVC, and 10.1, 10.2 and 10.4 over AV1, are supported through their cross-compatible base layer, on every platform and backend that decodes the codec. `Track::coded_color_description` reports, and readers opened on the track tag every decoded frame's `VideoFrame::color_description` with, the color the compatibility ID names, whatever the bitstream's own VUI or sequence header says (an HLG base layer often signals the plain BT.2020 transfer there for older decoders):

| Profile | Frames are tagged |
| --- | --- |
| 8.1, 10.1 | `ColorDescription::HDR10`: BT.2020 primaries and matrix, PQ transfer |
| 8.4, 10.4 | `ColorDescription::HLG`: BT.2020 primaries and matrix, HLG transfer |
| 8.2, 10.2 | `ColorDescription::BT709` |
| 5 | `ColorDescription::HDR10` when the pure-Rust HEVC decoder reconstructs it from its RPUs (see above), which tags the frames itself; otherwise `None` |
| 10.0 | `None`: the base layer is in Dolby's own IPT-PQ-c2 signal, which no ITU-T H.273 code point names |
| 7 | Whatever the base layer's bitstream signals, as for a track without Dolby Vision, when the base layer is decoded as a plain HEVC track (for composition with the enhancement layer, see below) |

`Track::coded_color_description` is `None` for profiles 5 and 10.0, so a reader leaves a reconstructed profile 5 frame's own HDR10 tag alone.

`ColorDescription::dolby_vision_base_layer` gives the same mapping from a profile and compatibility ID. Decode to `PixelFormat::Yuv420p10` to keep the base layer's samples as coded; `Rgba8` output is converted with the BT.2020 matrix its SPS signals.

Known gaps: linear-interpolation mapping pieces and NLQ methods other than the linear dead zone, which no Dolby Vision profile uses, report `ErrorKind::Unsupported`.

#### Profile 7 composition

With the `hevc-decoder` feature, `zvidlib::dolby_vision` also decodes **profile 7** (dual layer, base layer plus enhancement layer) in pure Rust on every platform: `Profile7Decoder` decodes both layers with the native HEVC decoder and `Profile7Composer` composes them. The base layer is reshaped through the RPU's polynomial and MMR mapping curves, the enhancement layer's residual is dequantized through its linear dead-zone NLQ parameters, and the sum comes out as full-range `Yuv420p12` (the RPU's 12-bit VDR signal), tagged PQ and BT.2020. Both carriages work: single-track, with the enhancement layer in type 63 NAL units of the base layer's samples (`split_profile7_sample` splits them), and dual-track, with the enhancement layer in a second track. The RPU may travel in either.

- **FEL and MEL.** A full enhancement layer (FEL) adds its residual (`Enhancement::Full`). A minimal enhancement layer (MEL), or an RPU with `disable_residual_flag` set, composes to the reshaped base layer alone (`Enhancement::Minimal`) and needs no enhancement-layer picture.
- **Fallback.** When a picture cannot be composed, the base layer comes back unchanged, tagged HDR10 (PQ and BT.2020, which profile 7's base layer is), with `CompositionOutcome::BaseLayerOnly` and a `FallbackReason`: no RPU, no enhancement layer where the RPU needs one, an RPU that reuses mapping data not seen yet (such as after a seek), mismatched layers, or unsupported RPU syntax.
- **Limits.** Only YCbCr 4:2:0 mapping with a single partition and a 10- or 12-bit VDR signal is composed. An enhancement layer must be the base layer's size or half of it, and a half-size one is upsampled by sample replication rather than the RPU's explicit resampling filters. Chroma-site MMR uses the mean of four luma samples. Composition is checked against a floating-point reference on synthetic, losslessly coded streams, not against Dolby's reference decoder. Profiles 5, 8 and tone mapping are not part of this path, and hardware decoders never compose.

#### Platform decode paths

`dolby_vision::dolby_vision_video_decoder_factory(config)` opens a Dolby Vision track on the platform's own Dolby Vision decoder where the platform reports one, and on the pure-Rust decoder otherwise. Native readers opened on a profile 8 HEVC track with `HardwarePreference::Prefer` or `Require` use it; `DolbyVisionDecoder::path` reports the `DolbyVisionDecodePath` a decoder's pictures come from.

| Platform | Dolby Vision path | Profiles | Chosen when |
| --- | --- | --- | --- |
| macOS | VideoToolbox: the `dvh1` codec type, with the track's `hvcC` and Dolby Vision records as sample description extensions | 8.1, 8.2, 8.4 | `VTIsHardwareDecodeSupported('dvh1')` reports it and a hardware session opens |
| Windows | Media Foundation: a synchronous, D3D11-aware decoder MFT registered for the `dvhe` input subtype, on an adapter with the HEVC Main 10 decoder profile | 8.1, 8.2, 8.4 | `MFTEnumEx` finds one; Windows' own HEVC decoder takes no Dolby Vision subtype |
| Browsers | WebCodecs: the `dvh1.08.LL`, `dav1.10.LL` or `dva1.09.LL` codec string (`dolby_vision::webcodecs_codec_string`) | 8.x, 10.x, 9 | `VideoDecoder.isConfigSupported` accepts it; `VideoStream.dolbyVisionDecodePath` reports `"WebCodecs"` |
| Everywhere | Pure Rust | every profile | always available, and the fallback for everything above |

- **Fallback.** A track no platform path takes, a platform that does not report Dolby Vision decoding, and a platform decoder that fails to open all fall back to the pure-Rust decoder; under `Require` they are refused instead. A platform decoder that opens but fails before its first picture (VideoToolbox's does on a stream whose samples carry no RPU) is replaced by the pure-Rust decoder, which replays the samples submitted so far. In the browser, a Dolby Vision codec string the browser refuses leaves the track to the plain codec's WebCodecs decoder, or to pure Rust, as before.
- **Output.** The native platform paths return the base layer's 10-bit samples, read back as 10-bit 4:2:0 and returned as `Yuv420p10` unchanged or converted to `Rgba8` exactly as the pure-Rust HEVC decoder converts Main 10: on a Mac that reports the path, frames from the profile 8.1 RPU fixture match the pure-Rust decode bit for bit. The RPU is not applied, so frames are tagged with the base layer's color, as above.
- **Not on a platform path.** Profile 5, whose IPT-PQ-c2 base layer only the pure-Rust reconstruction turns into viewable pictures, and profile 7, which only the pure-Rust composition decodes, always decode in pure Rust, as do AV1 profile 10 and H.264 profile 9 outside the browser. The Media Foundation path is built against the `dvhe` subtype without a Windows host that registers a Dolby Vision decoder to verify it on, so on the CI runners it reports itself unavailable and the track falls back.

#### Tone mapping

`zvidlib::tone_map` converts decoded HDR frames (10- or 12-bit planar YUV, BT.2020) to SDR (8-bit 4:2:0, BT.709, a 100-nit display) or to HDR10 (10-bit 4:2:0 PQ for a display of a given peak). It runs on every platform, WebAssembly included.

- **Dolby Vision metadata**: `tone_map_dolby_vision` takes a PQ frame: a profile 8.1 base layer, a profile 5 frame as the HEVC decoder or `Profile5Reshaping::apply` reconstructs it (`Yuv420p10`, PQ BT.2020), or a composed profile 7 picture (`Profile7Composer`, `Yuv420p10` or full-range `Yuv420p12`), and its RPU's `DmData::tone_map_metadata()`. Each frame's level 1 minimum and maximum set the source range of an ITU-R BT.2390 EETF, which maps the maximum of each pixel's R, G and B to the target and scales all three channels alike. The target's level 8 trim, or else its level 2 trim, then applies its slope, offset and power, saturation gain and chroma weight. A level 8 trim is matched by target display index: index 1 is the predefined 100-nit SDR target, and other indexes need the RPU's level 10 block.
- **HDR10 static metadata**: `Hdr10Metadata::from_dolby_vision` gives the ST 2086 mastering display and CTA-861.3 MaxCLL/MaxFALL for the output, from level 6 or else from the RPU's source range and the largest level 1 values. Its `payload()` methods return the bytes of the SEI messages and `mdcv`/`clli` boxes.
- **Fallback**: `tone_map` uses the Dolby Vision path when the frame has an RPU with level 1 metadata and a PQ base layer. Otherwise (no RPU, no display-management metadata, or an HLG base layer such as profile 8.4's) it tone maps from the stream's static metadata, as `tone_map_static` does. For PQ the source peak is MaxCLL, or the mastering peak, or 1000 nits. For HLG it is the BT.2100 1000-nit reference display.

Known gaps: the curve is zvidlib's own, built from BT.2390 and the published meaning of each metadata level. It is not Dolby's proprietary display management, so output is close to a certified Dolby Vision display but does not match it. Level 2 and 8 `ms_weight`, level 8's mid-contrast, clip trim and saturation and hue vectors, and levels 3, 9 and 11 are not applied. Trims apply only to a target within 20 PQ codes of their own; zvidlib does not interpolate between trims. MaxFALL estimated from level 1 averages PQ values rather than light.

### Using a release

zvidlib is published to [crates.io](https://crates.io/crates/zvidlib), with API documentation on
[docs.rs](https://docs.rs/zvidlib). For a native build, depend on the `zvidlib` crate:

```toml
[dependencies]
zvidlib = { version = "<version>" }
```

with the latest version from crates.io in place of `<version>`, or run
`cargo add zvidlib`. The workspace's `zvidlib-*` crates are published
alongside `zvidlib` at the same version, but they are implementation crates that `zvidlib`
re-exports; depend on `zvidlib` only. The native API requires Rust 1.85 or later, as recorded by
`rust-version` in `Cargo.toml`; platform codec adapters retain their documented platform capability
checks.

To pin a release tag, or to use a commit that is not yet on crates.io, use a Git dependency
instead, with the release version in place of `X.Y.Z`:

```toml
[dependencies]
zvidlib = { git = "https://github.com/lsegal/zvidlib.git", tag = "vX.Y.Z" }
```

Each GitHub release also attaches the `.crate` archives it published, such as `zvidlib-X.Y.Z.crate`,
for inspection or offline packaging.

#### Choosing codecs

Every native codec is a Cargo feature, one per codec and direction, and the
default features enable all of them along with the platform hardware backends.
An application that needs only some codecs turns the defaults off and names the
ones it uses, and builds none of the others:

```toml
[dependencies]
# Decode VP9 only, in software.
zvidlib = { version = "<version>", default-features = false, features = ["vp9-decoder"] }
# Both AV1 directions and the HEVC encoder, with hardware acceleration.
zvidlib = { version = "<version>", default-features = false, features = ["av1", "hevc-encoder", "hardware"] }
```

| Codec | Decoder | Encoder | Both |
| --- | --- | --- | --- |
| H.264 | `h264-decoder` | `h264-encoder` | `h264` |
| AV1 | `av1-decoder` | `av1-encoder` | `av1` |
| VP8 | `vp8-decoder` | `vp8-encoder` | `vp8` |
| VP9 | `vp9-decoder` | `vp9-encoder` | `vp9` |
| HEVC | `hevc-decoder` | `hevc-encoder` | `hevc` |
| Opus | `opus-decoder` | `opus-encoder` | `opus` |
| Vorbis | `vorbis-decoder` | `vorbis-encoder` | `vorbis` |
| AAC | `aac-decoder` | `aac-encoder` | `aac` |
| FLAC | `flac-decoder` | `flac-encoder` | `flac` |
| MP3 | `mp3-decoder` | `mp3-encoder` | `mp3` |
| PCM | `pcm-decoder` | `pcm-encoder` | `pcm` |
| AC-3 and E-AC-3 | `ac3-decoder` | `ac3-encoder` | `ac3` |
| ALAC | `alac-decoder` | `alac-encoder` | `alac` |

- `all` enables every codec feature in the table. The default features are
  `all` and `hardware`.
- `hardware` builds the platform backends (NVDEC, Media Foundation,
  VideoToolbox) for whichever enabled codecs have one. Without it the enabled
  codecs are pure Rust: `HardwarePreference::Require` reports
  `HardwareUnavailable`, and `Prefer` falls back to software, as it does on a
  host with no backend.
- Features are additive and mix freely. The containers, the codec traits and
  the configuration records the containers read and write (`OpusHead`,
  `VorbisConfig`, `FlacConfig`, `AlacConfig`, `PcmConfig`, the AV1, VP9 and HEVC syntax) are built in every
  configuration, so MP4 and WebM files with any track open regardless; a track
  whose codec is not enabled has no native decoder or encoder.
- The pure-Rust H.264 decoder decodes 8-bit 4:2:0 and monochrome (4:0:0)
  streams, the latter as gray, 4:2:0 High 10 streams of up to 10 bits, and
  4:2:2 High 4:2:2 streams of up to 10 bits only: a 4:4:4 or deeper one is
  refused with `Unsupported` unless a
  hardware backend takes it. Interlaced streams decode to woven frames (both fields
  interleaved), as the hardware backends return them; they are not
  deinterlaced.
- The AAC decoder runs AAC-LC on the operating system's decoder on macOS and
  Windows and on Symphonia's elsewhere, the browser build included, and
  HE-AAC on AudioToolbox on macOS and `rusty_aac`'s elsewhere. The AAC-LC encoder runs on the operating
  system's encoder on macOS and Windows and on zvidlib's own pure-Rust
  encoder elsewhere. HE-AAC v1 and v2 encode only on AudioToolbox on macOS
  (and on Media Foundation where its AAC encoder accepts HE-AAC, which the
  stock Windows one does not).
- In a `web` build, a codec whose feature is off has no software fallback
  behind `WebCodecs`.
- `native` gates no library code. It only keeps the native-only examples out of
  `wasm32` builds, so applications do not need it for the native codecs.

#### Browser package

The browser package is published to npm as [`zvidlib`](https://www.npmjs.com/package/zvidlib), with
a provenance attestation tying each version to the release workflow that built it:

```sh
npm install zvidlib
```

Each [GitHub release](https://github.com/lsegal/zvidlib/releases/latest) also carries the identical
package as `zvidlib-web-vX.Y.Z.tgz`, which `npm install ./zvidlib-web-vX.Y.Z.tgz` installs offline.

The package contains `zvidlib.js`, `zvidlib.d.ts`, and `zvidlib_bg.wasm` generated by
`wasm-pack --target web`; import it as an ES module and call `await init()` once before using an
exported class. Browser and Cargo consumers must use the same release version when they exchange
media or API contracts.

#### Versioning

zvidlib follows pre-1.0 semantic versioning: patch releases preserve documented public API and
behavior, while a minor release may make breaking API changes. Every release publishes its Rust
crates to crates.io and attaches its browser package to the GitHub release; release notes call out
any platform capability change. The crates are uploaded after the GitHub release is created and
paced to crates.io's rate limits, so a release whose crates are new names can take a few hours to
appear on crates.io.

### Building the library

Install stable Rust with the `wasm32-unknown-unknown` target, then run:

```console
cargo check --workspace --features native
cargo check --target wasm32-unknown-unknown --features web
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --features native -- -D warnings
```

These commands validate the library on both targets. The repository is a
Cargo workspace: `zvidlib` at the root, which is the only crate to depend on,
and the codec, container and shared-core crates it is built from under
`crates/` (see `ARCHITECTURE.md`). Without `--workspace` or `-p <crate>`, a
cargo command at the root covers the root package only; `cargo test -p
zvidlib-vp8` runs one crate's tests, `cargo test --workspace --features native`
every package's.

The VP9 decoder is additionally checked against every VP9 test vector
of profiles 0 to 3 libvpx's own test suite decodes, which CI downloads from the WebM project. To
run that check locally, download the vectors named in
`crates/zvidlib-vp9-decoder/tests/fixtures/libvpx_vp9_test_vectors.txt`, each with its `.md5` file,
from `https://storage.googleapis.com/downloads.webmproject.org/test_data/libvpx/`
into one directory, then:

```console
ZVIDLIB_VP9_VECTORS=/path/to/vectors cargo test -p zvidlib-vp9-decoder --lib vp9_dec::tests::libvpx_test_vectors -- --ignored
```

### Building, testing, and using WebAssembly

The `web` feature excludes native-only integrations. Install the Rust target and verify it directly:

```console
rustup target add wasm32-unknown-unknown
cargo check --target wasm32-unknown-unknown --features web
```

Install [`wasm-pack`](https://rustwasm.github.io/wasm-pack/installer/) and create a browser-ready ES module package:

```console
cargo install wasm-pack
wasm-pack build --target web --out-dir pkg --features web
python -m http.server 8000
```

The build creates `pkg/zvidlib.js`, `pkg/zvidlib.d.ts`, `pkg/zvidlib_bg.wasm`, and package metadata. Open `http://localhost:8000/` and import the generated module with `import init, { ... } from "./pkg/zvidlib.js"`. Call `await init()` exactly once before using an exported class. Deploy the generated JavaScript and WASM files together, with the server returning `application/wasm` for the `.wasm` file. Browser security rules require HTTP(S); opening a page as a `file:` URL will not work reliably.

For the browser examples, `examples/web_canvas/package.json` and `examples/web_encode/package.json` wrap the `wasm-pack build` and serving steps above into one `pnpm dev` command; see [examples/README.md](examples/README.md#web-canvas-web_canvas).

Run the browser integration suite in an installed Chrome browser with:

```console
wasm-pack test --headless --chrome --features web
```

The suite verifies Blob and stream input, cancellation, reader-lock cleanup, BigInt range handling, typed-array copy lifetimes, browser-object ownership, stable errors, Blob output, decoding the bundled HEVC sample and a VP9 track through WebCodecs, and the software fallback for browsers whose WebCodecs cannot decode a track. The base build does not require WASM threads or cross-origin isolation.

The `web` feature's video decoder uses `web-sys`'s `WebCodecs` bindings, which that crate gates behind `--cfg=web_sys_unstable_apis` because the spec is still evolving. `.cargo/config.toml` sets that flag for the `wasm32-unknown-unknown` target automatically, so the `cargo`/`wasm-pack` commands above need no extra flags.

### Website

The [project website](https://lsegal.github.io/zvidlib/) lives in [`site/`](site/). The Docs workflow builds it with the WebAssembly package and the rustdoc API documentation into one GitHub Pages artifact and deploys it on every push to `main`. The API documentation stays at [`/zvidlib/`](https://lsegal.github.io/zvidlib/zvidlib/), with [`/api/`](https://lsegal.github.io/zvidlib/api/) redirecting to it. To preview the site locally, build the package into `site/pkg` and serve the directory:

```console
wasm-pack build --target web --out-dir site/pkg --features web
mkdir -p site/media && cp examples/media/BigBuckBunny.av1.mp4 site/media/
python -m http.server 8000 --directory site
```

### Repository layout

`src/` is the `zvidlib` crate: the public API, synchronized output, playback control, the seek-preview tier, and the browser (`web`) boundary. `crates/` holds the shared core (errors, timeline, media values, I/O, codec traits), the MP4 and WebM containers, one crate per codec and direction, and the platform hardware backends. `examples/` has runnable native and browser examples, `benches/` the criterion benchmarks, and `site/` the project website. [ARCHITECTURE.md](ARCHITECTURE.md) describes component boundaries, seeking and caching behavior, container responsibilities, and portability constraints.

## Roadmap

zvidlib's core is complete: exact reads, synchronized writes, two containers, seven codecs, and hardware backends on every desktop platform. The remaining work is breadth and polish:

1. **More AV1 encoding tools.** The native AV1 encoder codes 8- and 10-bit 4:2:0 color and 8-bit monochrome key frames and inter frames predicted from the previous frame. More references, compound prediction, the loop filters and adaptive entropy coding come next. Browsers already encode AV1 with every tool through WebCodecs.
2. **More HEVC encoding tools.** The software HEVC encoder codes IDR, P and B pictures from one reference per list with 16x16 coding units. More references, coding-unit and transform splits and AMP come next. Hardware HEVC encoders already use them.
3. **Playback backends.** A browser `Playback` backend over a `MediaInput` (`Playback.play()` and `present()` report `UNSUPPORTED` today; `OnDemandPlayback` plays a URL or `Blob` read on demand, and [`examples/web_canvas`](examples/web_canvas) shows the equivalent loop built from `get(n)` and Web Audio), and portable native audio devices beyond default-device PCM output.
4. **More hardware.** Hardware encoders on Linux and hardware HEVC Main 10 decoding.
5. **Fragmented MP4 writing** for streaming and crash-safe recording.
6. **WebM VP8 alternate-reference frames.** A VP8 frame the encoder hid as a separate block is currently indexed as a frame of its own, and reading it fails.
7. **1.0.** Stabilize the Rust and JavaScript APIs after cross-platform conformance testing.

## License

zvidlib is released under the [MIT License](LICENSE). Third-party code it vendors or ports is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
