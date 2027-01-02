# Changelog

All notable changes to zvidlib will be documented in this file.

## Unreleased
- H.264 High 10 and High 4:2:2 encode in hardware where the host supports them: `native_h264_video_encoder_factory()` sends `Prefer` and `Require` target-bitrate configurations of `CodecProfile::H264High10` (`Yuv420p10` input) and 8-bit `CodecProfile::H264High422` (`Rgba8` or `Bgra8` input) to VideoToolbox on macOS when the Mac's hardware encoder lists the profile, and to a hardware Media Foundation encoder on Windows that accepts it. Each answer is probed once and kept for the life of the process, and a hardware stream is used only when its `avcC` declares the same profile, chroma format and bit depth as the pure-Rust encoder's, so the codec string's profile is the same whichever encoder runs. Everything else, including 10-bit 4:2:2 and every Linux encode, uses the pure-Rust encoder, and `Require` reports `HardwareUnavailable` without hardware (issue #1014).
- The pure-Rust H.264 encoder writes High 4:2:2 streams: configure `native_h264_video_encoder_factory()` with `CodecProfile::H264High422` and it codes 4:2:2 chroma, keeping every row that 4:2:0 halves, with High's tools, at a fixed QP or a target bit rate: 8-bit from `Rgba8` or `Bgra8` frames, which it converts to 4:2:2, or 10-bit from `Yuv422p10` frames. The `avcC` record declares High 4:2:2 (`profile_idc` 122, codec string `avc1.7A00xx`), and FFmpeg and zvidlib's own decoder reproduce the encoder's pictures exactly (issue #1013).
- MP3 encodes in pure Rust on every target, `wasm32` included. `native_mp3_audio_encoder_factory()` and `mp3_audio_encoder_factory(Mp3RateControl)`, behind the new `mp3-encoder` feature (the `mp3` shorthand now includes it), write MPEG-1 Layer III at 32, 44.1 and 48 kHz and MPEG-2 at 16, 22.05 and 24 kHz, mono or joint stereo with mid/side, at a constant bit rate or a variable one by quality (0 to 9, as LAME's `-V`). MP4 output writes an `mp4a` sample entry naming MPEG-1 (`0x6B`) or MPEG-2 (`0x69`) audio, Matroska output an `A_MPEG/L3` track, and the new `Mp3Muxer` a plain `.mp3` stream behind a Xing or Info frame whose LAME tag carries the encoder delay and padding, so every container trims back to exactly the samples encoded (issue #1001).
- Dolby Vision tracks decode through the platform's own Dolby Vision decoder where there is one, with the pure-Rust decoder as the fallback. The new `dolby_vision::dolby_vision_video_decoder_factory(config)` opens a profile 8 HEVC track on VideoToolbox's Dolby Vision decoder (`dvh1`) on macOS, or on a Media Foundation decoder MFT registered for the `dvhe` subtype on Windows, when the platform reports one; anything else, or a platform decoder that fails to open or fails before its first picture, decodes in pure Rust, and `Require` refuses it instead. `DolbyVisionDecoder::path` reports the `DolbyVisionDecodePath` taken. Native readers opened on a profile 8 HEVC track with a platform decoder allowed use it. In the browser, a Dolby Vision track is offered to `WebCodecs` as its `dvh1.08.LL`, `dav1.10.LL` or `dva1.09.LL` codec string (`dolby_vision::webcodecs_codec_string`) first, and `VideoStream.dolbyVisionDecodePath` reports whether that was taken. `DolbyVisionConfig` gains `to_record` and `box_type`, which write its 24-byte configuration record and name the box it goes in.

- MP4 and Matroska can preserve Dolby Vision on sample copies and trims or write the stripped base layer (#978).

## 0.5.1039 - 2027-01-02
- The HEVC encoder uses hardware for the Range Extensions profiles where the host has it. For target-bitrate Main 4:2:2 10 (`Yuv422p10`), Main 4:4:4 10 (`Yuv444p10`) and 8-bit Main 4:4:4 (`Rgba8` or `Bgra8`), `Prefer` and `Require` pick VideoToolbox on Macs whose media engine encodes the profile, such as an Apple M1, and the hardware Media Foundation encoders that offer it. A hardware stream whose `hvcC` does not declare the requested profile is refused rather than passed off as Main. Without such hardware, and for the 12-bit profiles, `Prefer` still encodes in pure Rust and `Require` still reports `HardwareUnavailable` (issue #1019).

## 0.5.1038 - 2027-01-02

## 0.5.1037 - 2027-01-02
- HE-AAC v1 (SBR) and v2 (parametric stereo) encoding. The AAC encoder factories take the new `CodecProfile::AacHighEfficiency` and `CodecProfile::AacHighEfficiencyV2` and encode them through AudioToolbox on macOS, from mono or stereo input (v2 stereo only) at the output sample rate. In the browser, `CreateOptions.audioCodec` takes `"he-aac"` and `"he-aac-v2"`, encoded through `WebCodecs` (`mp4a.40.5`, `mp4a.40.29`) where `isConfigSupported()` accepts them, and `audioEncodeSupport()` accepts the same names. MP4 tracks carry an explicit, hierarchical `AudioSpecificConfig` naming SBR (and PS) and the doubled output rate, so zvidlib, FFmpeg and browsers read the right sample rate and channel count. The edit list also trims the SBR decoder's 961-frame delay, so the audio round-trips sample-exact. Windows' stock Media Foundation AAC encoder rejects HE-AAC, and zvidlib's pure-Rust AAC encoder has no SBR or PS yet, so `HardwarePreference::Avoid`, Windows, Linux and other targets report HE-AAC as unsupported, and HE-AAC v2 with anything but two channels is `Unsupported` (issue #1000).
- In the browser, `WasmOnDemandPlayback` frames decoded by `WebCodecs` now carry `VideoFrame::color_description` from `Track::coded_color_description()`, just as frames from the software decoder and from native readers do (issue #1022).
- `zvidlib::tone_map` tone maps HDR video to SDR (BT.709, 100 nits) and to HDR10 (PQ at a chosen peak), tagging each output frame's `color_description` to match. Dolby Vision frames are mapped using each frame's RPU level 1 range, with the target's level 8 or level 2 trims (slope, offset, power, saturation gain and chroma weight). `DmData::tone_map_metadata()` gets that metadata from an RPU. `Hdr10Metadata::from_dolby_vision` derives the HDR10 mastering display and MaxCLL/MaxFALL from level 6 or from the per-frame levels. Video without a usable RPU (none, no level 1, or an HLG base layer) falls back to a BT.2390 tone map from its static PQ or HLG metadata (issue #982).

## 0.5.1036 - 2027-01-02
- The pure-Rust HEVC decoder converts `Rgba8` output with the matrix the stream's SPS signals: BT.709 and BT.2020 non-constant luminance video, including HDR10, HLG and Dolby Vision 8.1 and 8.4 base layers, no longer comes back with BT.601 colors. Streams that signal BT.601, another matrix or none decode as before. **Breaking:** `zvidlib_color::color_convert`'s conversion functions take the new `StudioMatrix` as their first argument (issue #1021).

## 0.5.1035 - 2027-01-02
- The pure-Rust H.264 encoder writes High 10: `native_h264_video_encoder_factory()` takes `CodecProfile::H264High10` with limited-range `Yuv420p10` input and codes it like High (CABAC, B-frames, 8x8 transforms) with 10-bit samples, fixed QP or target bitrate, on every target. Its `avcC` record declares High 10 4:2:0 at 10 bits, so the WebCodecs codec string is `avc1.6E00xx`, and zvidlib's and FFmpeg's decoders reproduce its reconstruction bit for bit. A target bitrate can steer it to quantizers below QP 0, down to -12. No platform encoder takes High 10 yet, so `Require` reports `HardwareUnavailable`. Baseline, Main and High output is unchanged (issue #1012).

## 0.5.1034 - 2027-01-02
- E-AC-3 (Dolby Digital Plus) encoding: `native_eac3_audio_encoder_factory()` and `eac3_audio_encoder_factory(HardwarePreference)`, in the `ac3-encoder` feature, with the new `CodecProfile::Eac3`. zvidlib's pure-Rust encoder writes E-AC-3 frames on every target: mono through 5.1, and 7.1 as a 5.1 independent substream (whose surrounds mix the side and back pairs, so 5.1 decoders still play every channel) plus a dependent substream for the side and back pairs; 32, 44.1 and 48 kHz (other rates are `Unsupported`); and 32 to 6144 kb/s, with packets of shorter frames above about 1 Mb/s. On Windows, Media Foundation's Dolby Digital Plus encoder is used for `Prefer` and `Require` where it is installed. `Mp4Muxer` writes E-AC-3 tracks as `ec-3` sample entries with a `dec3` box, and `WebmMuxer` as Matroska `A_EAC3` tracks. `Eac3Config::from_frames` no longer counts a dependent substream once per frame when a packet holds several frames of it (issue #1002).
- The native Opus encoder encodes surround: `native_opus_audio_encoder_factory()` now takes 3 to 8 channels (up to 7.1) in the Vorbis channel order and writes them as a channel mapping family 1 multistream with the standard RFC 7845 stream layout, so 5.1 and 7.1 sources such as AAC or AC-3 transcode to Opus in WebM and MP4. `OpusHead` (in WebM `CodecPrivate` and the MP4 `dOps` box) carries the matching mapping table, and the new `OpusHead::vorbis_surround` builds it. The bit rate is shared as libopus shares it: coupled pairs get about twice a mono stream's share and the LFE, coded narrowband, the least; without a configured bit rate a surround stream gets 32 kb/s a full-range channel and 8 kb/s for the LFE. Mono and stereo output is unchanged, and more than eight channels is `Unsupported`. In the browser, a multichannel Opus track is coded by the pure-Rust encoder when the `WebCodecs` `AudioEncoder` refuses its channel count (issue #999).

## 0.5.1033 - 2027-01-02
- Decoded video frames carry the color they are coded in: `VideoFrame` has a new `color_description` field, which readers opened on a container track fill from the new `Track::coded_color_description()` (the MP4 `colr` box, or else the `hvcC`, `av1C` or `vpcC` color signal), and `ExactFrameReader::with_color_description` sets for a reader of your own. Dolby Vision profiles 8.1, 8.4 and 10 decode through their cross-compatible base layer with frames tagged BT.2020 with PQ (8.1, 10.1) or HLG (8.4, 10.4), and 8.2 and 10.2 with BT.709, from the track's compatibility ID; `ColorDescription::dolby_vision_base_layer` gives the mapping. Profile 5 frames the pure-Rust HEVC decoder reconstructs, and `Profile5Reshaping::apply` output, are tagged `ColorDescription::HDR10`, as are `Profile7Composer::compose` frames. **Breaking:** `VideoFrame` has a new public field, so code that builds one with a struct literal must set it (issue #979).

## 0.5.1032 - 2027-01-02
- The pure-Rust HEVC encoder encodes the Range Extensions profiles: `CodecProfile::HevcRext` codes Main 12 from `Yuv420p12`, Main 4:2:2 10 and 12 from `Yuv422p10` and `Yuv422p12`, Main 4:4:4 10 and 12 from `Yuv444p10` and `Yuv444p12`, and 8-bit Main 4:4:4 from `Rgba8` or `Bgra8` with full-resolution chroma. Every operating point works: lossless, fixed QP and target bitrate, with I, P and B pictures. Streams declare `general_profile_idc` 4 with the profile's constraint flags in their parameter sets and `hvcC`, and decode identically in zvidlib's decoder and FFmpeg. These profiles always encode in pure Rust, so `Require` reports `HardwareUnavailable`, and other input formats under `HevcRext` are `UnsupportedProfile` (issue #1004).

## 0.5.1031 - 2027-01-02
- zvidlib detects Dolby Vision. `Mp4Demuxer` reads the `dvh1`, `dvhe`, `dav1`, `dva1` and `dvav` sample entries, which it refused as unsupported before, as HEVC, AV1 and H.264 tracks, and reads a `dvcC`, `dvvC` or `dvwC` box in those and in `hvc1`, `hev1`, `av01`, `avc1` and `avc3` entries. `WebmDemuxer` reads a Matroska track's Dolby Vision `BlockAdditionMapping`. The new `Track::dolby_vision` field holds the record as a `DolbyVisionConfig`: profile, level, RPU, enhancement-layer and base-layer flags, and base-layer compatibility ID, with `DolbyVisionConfig::profile_kind` naming the profile (5, 7, 8.1, 8.2, 8.4, 9, 10, 10.1, 10.2 or 10.4). `DolbyVisionDescriptor::parse` reads an MPEG-TS `DOVI_video_stream_descriptor`, ready for a transport stream demuxer. Detection does not change how a track decodes. Files without Dolby Vision read as before. **Breaking:** `Track` has a new `dolby_vision` field (issue #976).

## 0.5.1030 - 2027-01-02
- Dolby Vision profile 7 (dual layer) decodes in pure Rust. `dolby_vision::Profile7Decoder`, behind the `hevc-decoder` feature, decodes a profile 7 stream's base and enhancement layers with the native HEVC decoder, from single-track samples (enhancement layer in type 63 NAL units) or a pair of tracks. `Profile7Composer` reshapes the base layer through the RPU's mapping curves, adds the enhancement layer's dequantized residual, and returns full-range 12-bit PQ BT.2020 pictures. Minimal enhancement layers compose to the reshaped base layer. A picture that cannot be composed, such as one whose enhancement layer is missing, comes back as the base layer tagged HDR10, with the reason reported (issue #981).

## 0.5.1029 - 2027-01-02

## 0.5.1028 - 2027-01-02
- Dolby Vision profile 5 decodes with the right colors in pure Rust: `native_hevc_video_decoder_factory()` reshapes each frame's IPT-PQ-c2 base layer by its RPU and converts it to PQ BT.2020, so `Yuv420p10` output is HDR10 Y'CbCr and `Rgba8` output is PQ-coded BT.2020 R'G'B', without the base layer's green and purple cast. `dolby_vision::Profile5Reshaper`, `Profile5Reshaping` and `is_profile5_rpu` expose the reconstruction for frames decoded some other way (issue #980).

## 0.5.1027 - 2027-01-02
- Dolby Vision RPUs: the new `zvidlib::dolby_vision` module parses, edits and writes the per-frame Dolby Vision metadata HEVC streams carry in NAL units of type 62 and AV1 streams in ITU-T T.35 metadata OBUs, in pure Rust on every target. `Rpu` holds the header, the mapping curves and NLQ parameters, and the display-management payload; levels 1, 2, 5, 6 and 8 are typed (`Level1`, `Level2`, `Level5`, `Level6`, `Level8`) and every other level is kept as raw bits. An unedited RPU writes back byte for byte, and edits recompute its CRC. `hevc_sample_rpu`, `hevc_annex_b_rpu` and `av1_temporal_unit_rpu` find a frame's RPU in an MP4 or Matroska sample, an Annex B access unit or an AV1 temporal unit (issue #977).

## 0.5.1026 - 2026-12-27
- The AAC and AC-3 encoders' Media Foundation backends, the FLAC and ALAC encoders, the H.264 decoder and encoder's 8x8 inverse transform, and the AV1 and VP9 encoders' no-hardware fallbacks now share one implementation each instead of duplicated copies. Encoded output and error messages are unchanged (issue #972).

## 0.5.1025 - 2026-12-26
- AC-3 (Dolby Digital) encoding: `native_ac3_audio_encoder_factory()` and `ac3_audio_encoder_factory(HardwarePreference)`, behind a new `ac3-encoder` feature that the `ac3` shorthand (and so `all`) now includes. zvidlib's own pure-Rust A/52 encoder runs on every target: mono through 5.1, 32, 44.1 and 48 kHz, and constant bit rates from 32 to 640 kb/s, with block switching, stereo rematrixing and the same bit allocation as zvidlib's AC-3 decoder. On Windows, Media Foundation's Dolby Digital encoder is used for `Prefer` and `Require` where it is installed. `Mp4Muxer` writes AC-3 tracks as `ac-3` sample entries with a `dac3` box, and `WebmMuxer` as Matroska `A_AC3` tracks with the encoder's 256-sample delay as their `CodecDelay` (issue #962).

## 0.5.1024 - 2026-12-26
- zvidlib encodes Apple Lossless (ALAC) audio. `native_alac_audio_encoder_factory()`, behind the new `alac-encoder` feature (now part of the `alac` shorthand and so of `all`), is a pure-Rust encoder for 16- and 24-bit audio of one to eight channels that runs on every target, WebAssembly included. Its output decodes bit-exactly with zvidlib's and FFmpeg's ALAC decoders. `Mp4Muxer` writes it as an `alac` sample entry, with a `chan` layout for more than two channels, and `WebmMuxer` as a Matroska `A_ALAC` track. `Mp4Demuxer` now keeps an `alac` sample entry's sibling `chan` layout in the track's ALAC configuration (issue #960).

## 0.5.1023 - 2026-12-26
- The native Opus decoder decodes channel mapping families 2 and 3 (ambisonics, RFC 8486), which 360-degree and spatial-audio video carries, and 255 (discrete channels), which multitrack recordings use; it reported them `Unsupported` before (issue #961). Family 2 and 255 streams take any stream counts and channel mapping table, and family 3 streams are mixed to their ambisonic channels by the demixing matrix in their header. `OpusHead` reads and writes that matrix in both its `OpusHead` and MP4 `dOps` forms, and the new `OpusHead::channel_layout` reports a stream's channels as `OpusChannelLayout::Speakers`, `Ambisonic` (with its order and whether a non-diegetic stereo pair follows) or `Unassigned`. In the browser these streams always decode through the software decoder when the build has one, because `WebCodecs` gives no channel order for them and a browser can accept a family 3 stream without applying its matrix. Families other than 0, 1, 2, 3 and 255 are still `Unsupported`. **Breaking:** `OpusHead` has a new `demixing_matrix` field, and an ambisonic header whose channel count is not `(order + 1)²` or `(order + 1)² + 2`, or whose stream counts total more than 255 channels, is now rejected as `MALFORMED_MEDIA`.

## 0.5.1022 - 2026-12-26
- The native AV1 encoder encodes in hardware when `HardwarePreference::Prefer` or `Require` asks for it: through Media Foundation on Windows (NVENC on RTX 40 and later, Quick Sync on Arc and later, AMF on RDNA 3 and later) and through VideoToolbox on Macs whose media engine has an AV1 encoder. It produces 8-bit 4:2:0 AV1 Main with an `av1C` (and WebM `CodecPrivate`) built from the encoder's sequence header, rate controlled by quality from the configured `base_q_idx`. Hardware encoders do not encode losslessly, at 10 bits, or with a color description, so the default lossless configuration and those stay in software; `Prefer` falls back to the pure-Rust encoder when no hardware encoder is usable, and `Require` reports `HardwareUnavailable`. `VideoEncoder::implementation()` and `backend_name()` report the backend (issue #957).

## 0.5.1021 - 2026-12-26
- The pure-Rust H.264 encoder writes High profile streams: `native_h264_video_encoder_factory` now takes `CodecProfile::H264High` on Linux, in WebAssembly, under `Avoid` and wherever no platform encoder takes a configuration. High streams are coded like Main ones, with CABAC and B-frames, and add 8x8 transforms and Intra8x8 prediction, chosen macroblock by macroblock where they cost less, so they are smaller at the same QP and look better at the same bit rate. Their `avcC` declares High profile, 4:2:0 at 8 bits. Baseline and Main output is unchanged (issue #959).

## 0.5.1020 - 2026-12-26
- The pure-Rust VP9 encoder encodes VP9 profile 2 (10-bit 4:2:0), so WebM and MP4 output can carry 10-bit and HDR video. `native_vp9_video_encoder_factory` selects it with `CodecProfile::Vp9Profile2`, from `PixelFormat::Yuv420p10` input or limited-range `Rgba8` or `Bgra8` converted to 10 bits, with the key frames, inter frames and quantizer configuration of profile 0. The stream's `vpcC` declares profile 2 at 10 bits with the configuration's `color_description`, which the MP4 muxer also writes as a `colr` box and the WebM muxer as its `Colour` element, with `BitsPerChannel`. `Prefer` and `Require` use a Media Foundation or VideoToolbox VP9 encoder that codes profile 2 where the host has one. Profile 0 output is unchanged (issue #958).

## 0.5.1019 - 2026-12-26
- The pure-Rust AV1 encoder encodes 10-bit AV1 Main (`high_bitdepth = 1`), so 10-bit and HDR video no longer has to be cut to 8 bits. `native_av1_video_encoder_factory()` encodes `PixelFormat::Yuv420p10` input as 10-bit, and limited-range `Rgba8` or `Bgra8` input too when the configuration ends in a bit-depth byte of `10` (`vec![base_q_idx, interval_high, interval_low, 10]`), converting it to 10-bit 4:2:0 as the HEVC Main 10 encoder does. Every operating point the 8-bit encoder has works at 10 bits: key and inter frames, lossless and quantized; lossless streams decode to exactly the input in libdav1d. The encoder now writes `VideoEncoderConfig::color_description` into the sequence header at either bit depth, and `Mp4Muxer` and `WebmMuxer` copy an AV1 track's color description into an MP4 `colr` box and a WebM `Color` element with its bit depth. 8-bit encoding is unchanged (issue #956).

## 0.5.1018 - 2026-12-24

## 0.5.1017 - 2026-12-24

## 0.5.1016 - 2026-12-24
- `Mp4Demuxer::open` now rejects an MP4 whose sample tables or movie-fragment runs declare more samples than the file has bytes, or whose fixed-size `stsz` describes more data than the file holds. It also checks each track's fragment sample limit as every `trun` is read. A crafted file of a few hundred bytes could otherwise make the demuxer allocate gigabytes and run out of memory, because the limits only checked each allocation on its own (issue #948).

## 0.5.1015 - 2026-12-21
- The pure-Rust HEVC decoder stores decoded picture samples as 16-bit values instead of 32-bit ones, halving the memory each picture in the decoded picture buffer and the output queue takes; the 8440x1056 JCT-VC `PICSIZE_A_Bossen_1` stream's peak footprint drops from about 490 MB to about 300 MB, and decoded output is unchanged. `zvidlib_color::color_convert` now takes `u16` sample planes instead of `i32` ones.

## 0.5.1014 - 2026-12-21

## 0.5.1013 - 2026-12-21

## 0.5.1012 - 2026-12-21

## 0.5.1011 - 2026-12-21
- The pure-Rust HEVC decoder decodes streams that use long-term reference pictures and reference picture list modification correctly. Pictures that refer to long-term references, reorder their reference lists, or predict motion from a picture that used a long-term reference were decoded with the wrong references, so the JCT-VC conformance streams LTRPSPS_A, RPLM_A and RPS_E drifted from the correct output a few frames in; they now decode bit-exact (issue #929).

## 0.5.1010 - 2026-12-21
- The pure-Rust HEVC decoder outputs pictures as the specification's output process (Annex C.5.2) does: an IRAP picture with `no_output_of_prior_pics_flag`, or a CRA picture after an end-of-sequence NAL unit, discards the pictures still waiting for output, and the decoded picture buffer's size and latency limits bump pictures out. Streams that use them, such as the BUMPING_A, NoOutPrior_A and NoOutPrior_B conformance streams, no longer gain extra frames (issue #926). `engine::output::OutputQueue` runs the same process for callers that drive `engine::sequence::SequenceDecoder` themselves. **Breaking:** `DecodedFrame` has a new `output_context` field, and `SequenceDecoder::finish` and `decode_annexb_sequence` return only the pictures that are output.

## 0.5.1009 - 2026-12-21

## 0.5.1008 - 2026-12-21
- The pure-Rust HEVC decoder no longer fails with "inter prediction is not reconstructed by the intra path" on streams whose slices differ within a picture, use reference picture list modification, refer back to long-term reference pictures, or restart at a CRA picture after an end-of-sequence NAL unit; a reference picture missing from the stream is now generated rather than failing the pictures that use it. The JCT-VC conformance streams RPLM_B_qualcomm_4 and RPS_D_ericsson_6 now decode bit-exactly, and every picture of RAP_B_Bossen_2 decodes correctly (issue #931).

## 0.5.1007 - 2026-12-21
- The pure-Rust HEVC decoder keeps only the pictures still used for reference in its decoded picture buffer. It used to keep every picture of a coded video sequence, so memory grew with the length of a GOP: a 500-frame 1080p conformance stream peaked at about 3 GB and now stays near 100 MB (issue #932).

## 0.5.1006 - 2026-12-21

## 0.5.1005 - 2026-12-21
- The pure-Rust HEVC decoder now applies each slice's own deblocking settings (`slice_deblocking_filter_disabled_flag`, `slice_beta_offset_div2`, `slice_tc_offset_div2`) and QP values (`slice_qp_delta`, `slice_cb_qp_offset`, `slice_cr_qp_offset`) to that slice, instead of the first slice's values to the whole picture. Pictures whose slices set these differently decode bit-exact, as in the DBLK_A, DBLK_B and DBLK_C conformance streams (issue #927).

## 0.5.1004 - 2026-12-20

## 0.5.1003 - 2026-12-20

## 0.5.1002 - 2026-12-20

## 0.5.1001 - 2026-12-19
- `native_hevc_video_encoder_factory` encodes HEVC Main 10 (`CodecProfile::HevcMain10`) on the hardware encoders, VideoToolbox on macOS and Media Foundation (NVENC, Quick Sync, AMF) on Windows, from `Rgba8`, `Bgra8` or `Yuv420p10` input; `Yuv420p10` keeps its full 10-bit precision. Under `Prefer`, a host without a hardware Main 10 encoder falls back to the pure-Rust encoder, and `Require` reports `HardwareUnavailable` (issue #896).

## 0.5.1000 - 2026-12-19
- The browser build encodes HEVC Main 10: set `CreateOptions.videoCodec` to `"hevc-main10"` and put RGBA, BGRA or the new 10-bit `VideoFrame.yuv420p10` frames. It encodes through WebCodecs (`hvc1.2.4.*`) where the browser can, and through zvidlib's own HEVC encoder where it cannot; `videoEncodeSupport(undefined, "hevc-main10")` reports it (issue #897).

## 0.5.999 - 2026-12-19

## 0.5.998 - 2026-12-19
- The pure-Rust H.264 decoder decodes High 4:2:2 and High 4:2:2 Intra streams (8- to 10-bit 4:2:2 camera footage such as XAVC and AVC-Intra), reported as `CodecProfile::H264High422`. They decode to `Rgba8`, or, for 10-bit streams, to the new `PixelFormat::Yuv422p10` with the samples unchanged; like High 10, they always decode in software (issue #900).

## 0.5.997 - 2026-12-19
- The pure-Rust HEVC encoder encodes HEVC Main 10 (`CodecProfile::HevcMain10`): 10-bit 4:2:0 from `Yuv420p10` input, or from `Rgba8` and `Bgra8` input converted to 10-bit, losslessly, at a fixed QP or at a target bitrate, with I, P and B pictures. Its streams declare Main 10 and 10-bit samples in their parameter sets and `hvcC` (issue #895).
- HEVC encoders can tag their output's color, so HDR10 (BT.2020 / PQ) and HLG video plays back with the right colors (issues #898 and #913). **Breaking:** `VideoEncoderConfig` has a new `color_description: Option<ColorDescription>` field; set it to `None` to keep the previous output. With a `ColorDescription` (for example `ColorDescription::HDR10` or `ColorDescription::HLG`), the pure-Rust, VideoToolbox and Media Foundation (NVENC, Quick Sync, AMF and Microsoft's software encoder) HEVC encoders write the color primaries, transfer characteristics, matrix coefficients and range into the SPS VUI, and convert RGB input with that matrix (BT.601, BT.709 or BT.2020 non-constant luminance; other matrices are an invalid configuration). `Mp4Muxer` writes an `nclx` `colr` box for an HEVC track whose SPS signals a color description, and `Mp4Demuxer` reads `colr` boxes into the new `Track::color_description` and `Track::color_range` fields.

## 0.5.996 - 2026-12-19
- The pure-Rust AV1 decoder decodes High-profile (8- and 10-bit 4:4:4) and Professional-profile (8- and 10-bit 4:2:2, and 12-bit 4:2:0, 4:2:2, 4:4:4 and monochrome) streams, such as AV1 screen captures, frame for frame equal to libdav1d. High-bit-depth streams can be decoded to the new `Yuv422p10`, `Yuv444p10`, `Yuv420p12`, `Yuv422p12` and `Yuv444p12` pixel formats as well as `Rgba8` (issue #885).
- The pure-Rust H.264 decoder decodes High 10 and High 10 Intra streams (9- and 10-bit 4:2:0), reported as `CodecProfile::H264High10`. They decode to `Rgba8` from their full-precision samples, or, for 10-bit streams, to `Yuv420p10` with the samples unchanged; the hardware backends stay 8-bit, so High 10 always decodes in software (issue #899).
- The pure-Rust H.264 decoder no longer fails, or outputs pictures out of order, on streams whose decoded picture buffer is full of reference frames when a non-reference picture arrives, such as x264 streams with a single B-frame between P-frames.
- The pure-Rust H.264 decoder decodes High 4:2:2 and High 4:2:2 Intra streams (8- to 10-bit 4:2:2 camera footage such as XAVC and AVC-Intra), reported as `CodecProfile::H264High422`. They decode to `Rgba8`, or, for 10-bit streams, to the new `PixelFormat::Yuv422p10` with the samples unchanged; like High 10, they always decode in software (issue #900).
- H.264 High 10 and High 4:2:2 streams (8- and 10-bit 4:2:0 and 4:2:2) now decode in hardware where the platform supports them: on VideoToolbox where the Mac decodes the format in hardware (an Apple M1 does), on NVDEC where the GPU's decode caps report it, and in the browser through WebCodecs where `isConfigSupported` accepts the track's `avc1.6E…` or `avc1.7A…` codec string. Media Foundation, whose H.264 decoder is 8-bit 4:2:0 only, and every other unsupported combination fall back to the pure-Rust decoder, and a hardware-decoded frame is identical to the pure-Rust decoder's (issue #902).

## 0.5.995 - 2026-12-19
- E-AC-3 (Dolby Digital Plus) audio now decodes on Linux, other native targets, Windows editions without a Dolby decoder (Windows Server, N editions) and in browsers whose WebCodecs lacks `ec-3`, through a new pure-Rust decoder, `SoftwareEac3Decoder`, covering spectral extension, enhanced coupling, the adaptive hybrid transform and up to 7.1 from dependent substreams; it no longer reports `Unsupported` there (issue #883).

## 0.5.994 - 2026-12-19

## 0.5.993 - 2026-12-19
- The VP9 decoder now decodes profiles 1 and 3: 8-, 10- and 12-bit video with 4:2:2, 4:4:0 or 4:4:4 chroma, including RGB, such as screen recordings and graphics encoded with libvpx `--profile=1`. These always decode in software and match libvpx bit for bit (issue #884).
- The HEVC decoder now decodes the Range Extensions profiles in pure Rust: Main 4:2:2 10 and 12, Main 4:4:4 at 8, 10 and 12 bits, Main 12 and Monochrome, so 10-bit 4:2:2 camera recordings and 4:4:4 HEVC files open. These tracks report the new `CodecProfile::HevcRext` and always decode in software (issue #887).

## 0.5.992 - 2026-12-19
- G.711 A-law and μ-law audio now decodes, natively and in the browser build: QuickTime/MOV `alaw` and `ulaw` tracks and Matroska `A_MS/ACM` tracks open with their audio instead of without it (issue #888).

## 0.5.991 - 2026-12-19
- The pure-Rust H.264 decoder decodes monochrome (4:0:0) High-profile streams, such as `x264 --output-csp i400` output, as gray frames instead of refusing them (issue #901).

## 0.5.990 - 2026-12-18

## 0.5.989 - 2026-12-18

## 0.5.988 - 2026-12-17
- The browser package is published to npm as `zvidlib`, so `npm install zvidlib` installs it; each release publishes it with a provenance attestation (issue #875).

## 0.5.987 - 2026-12-17
- The zvid links on the zvidlib website and in the README now open the public app at https://zvid.app instead of zvid.lsegal.workers.dev (issue #874).

## 0.5.986 - 2026-12-17

## 0.5.985 - 2026-12-17

## 0.5.984 - 2026-12-17
- On Windows, the error for an AAC decoder that offers no float output matching the track no longer has a long run of spaces before its list of offered formats (issue #848).

## 0.5.983 - 2026-12-17

## 0.5.982 - 2026-12-17

## 0.5.981 - 2026-12-16

## 0.5.980 - 2026-12-16

## 0.5.979 - 2026-12-16

## 0.5.978 - 2026-12-16

## 0.5.977 - 2026-12-16

## 0.5.976 - 2026-12-16

## 0.5.975 - 2026-12-16

## 0.5.974 - 2026-12-16

## 0.5.973 - 2026-12-16

## 0.5.972 - 2026-12-14

## 0.5.971 - 2026-12-13

## 0.5.970 - 2026-12-12
- Apple Lossless (ALAC) audio now opens and decodes: MP4 and QuickTime `alac` sample entries and Matroska `A_ALAC` tracks read as the new `Codec::Alac`, and the new `NativeAlacDecoder` (the `alac-decoder` feature, part of `all`) decodes 16-, 20-, 24- and 32-bit streams of up to eight channels in pure Rust on every platform, bit-exactly against FFmpeg, through `AudioSampleReader` and on-demand playback. In the browser it decodes through WebCodecs where the browser supports ALAC and falls back to the pure-Rust decoder (issue #800).

## 0.5.969 - 2026-12-12
- Uncompressed PCM audio now opens, decodes and encodes as the new `Codec::Pcm`: MP4 `ipcm`/`fpcm` sample entries (with `pcmC`), the QuickTime `lpcm`, `sowt`, `twos`, `raw `, `in24`, `in32`, `fl32` and `fl64` sound descriptions, and Matroska `A_PCM/INT/LIT`, `A_PCM/INT/BIG` and `A_PCM/FLOAT/IEEE` tracks read into a `PcmConfig`, with QuickTime's one-sample-per-frame tables regrouped into packets of at most 4,096 frames. `NativePcmDecoder` decodes 8-, 16-, 24- and 32-bit integer and 32- and 64-bit float PCM of one to eight channels sample-exactly, natively and in the browser, and `native_pcm_audio_encoder_factory` encodes little-endian integer or float PCM that `Mp4Muxer` writes as `ipcm`/`fpcm` and `WebmMuxer` as Matroska `A_PCM/*`; the browser export takes `audioCodec = "pcm"` for MP4 outputs. They are behind the new `pcm-decoder` and `pcm-encoder` features (`pcm`, part of `all`) (issue #799).

## 0.5.968 - 2026-12-12

## 0.5.967 - 2026-12-12

- AC-3 (Dolby Digital) tracks now decode on every target, Linux and the browser included, with zvidlib's own pure-Rust A/52 decoder, `SoftwareAc3Decoder`: mono through 5.1 with or without LFE, coupling, rematrixing, dither and dynamic range, never downmixed, in WAVE channel order. `NativeAc3Decoder` uses it wherever AudioToolbox or Media Foundation is missing or refuses a stream (Windows Server and N editions among them), so `AudioSampleReader`, `OnDemandPlayer` and browser playback (when WebCodecs lacks AC-3) decode AC-3 everywhere. Its output matches FFmpeg's consistent-noise decode to within float rounding wherever a decode starts. E-AC-3 still decodes only through a platform decoder or WebCodecs (issue #809).

## 0.5.966 - 2026-12-12

## 0.5.965 - 2026-12-12

- AC-3 and E-AC-3 tracks decode on macOS through AudioToolbox with the new `ac3-decoder` feature (in `ac3` and the default `all`): `NativeAc3Decoder` decodes at the stream's own sample rate and channel count, up to 5.1 for AC-3 and 7.1 for E-AC-3, in WAVE channel order, sample-aligned with FFmpeg's decode, and `OnDemandPlayer` plays these tracks. Other targets still report `Unsupported` when decoding (issue #808).

## 0.5.964 - 2026-12-12

## 0.5.963 - 2026-12-12

## 0.5.962 - 2026-12-12

- Matroska `A_AAC` audio tracks, and the legacy `A_AAC/MPEG2/LC` and `A_AAC/MPEG4/LC` IDs with or without `/SBR`, are read as AAC-LC or HE-AAC instead of being skipped, natively, in on-demand playback and in the `web` build. Their `CodecDelay` and `DiscardPadding` trim them as an MP4 edit list does, and `Track::aac_frame_length` gives each block's decoded length (#797).
- In the `web` build with the `aac-decoder` feature, AAC-LC and HE-AAC v1 and v2 tracks from MP4 and Matroska decode through zvidlib's pure-Rust AAC decoder when the browser's WebCodecs `AudioDecoder` rejects them, in `AudioStream` reads and on-demand playback, instead of failing with `UNSUPPORTED`. The software decode presents the same samples as the native decoder (issue #820).
- AV1 now decodes in hardware: `native_av1_video_decoder_factory` selects NVDEC on 64-bit Windows and Linux (Ampere and later), Media Foundation on Windows adapters with the D3D11 AV1 decoder and the AV1 Video Extension, and VideoToolbox on Macs whose media engine decodes AV1 (M3 and later), for 8- and 10-bit 4:2:0 Main-profile tracks. Frames match the pure-Rust decoder's, `Yuv420p10` output included. `Prefer` falls back to the pure-Rust decoder on hosts without one, and `Require` now reports `HardwareUnavailable` only there; monochrome tracks stay in software (issue #798).

## 0.5.961 - 2026-12-12
- Browser builds decode AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus) audio through WebCodecs (`AudioDecoder` with `codec: "ac-3"` or `"ec-3"`) in `AudioStream` reads when the browser's WebCodecs supports them. Elsewhere the file still opens and lists the track, and reads report `UNSUPPORTED` (issue #810).
- `OnDemandPlayback` plays videos with AC-3 and E-AC-3 audio in browsers whose WebCodecs decodes them, reading only the first audio packet to index the track; elsewhere opening such a video still reports `UNSUPPORTED` (issue #818).

## 0.5.960 - 2026-12-12

- AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus) tracks now open instead of failing the whole file: MP4 `ac-3` and `ec-3` sample entries, `mp4a` entries whose `esds` names object type `0xA5` or `0xA6`, and Matroska `A_AC3` and `A_EAC3` tracks demux as the new `Codec::Ac3` and `Codec::Eac3`, listed with their channels (LFE and E-AC-3 dependent substreams included) and sample rate. `Track::ac3_config` and `Track::eac3_config` read the `dac3` and `dec3` configuration, which the demuxers read from the first sync frames when the container stores none. zvidlib has no AC-3 decoder yet, so decoding these tracks reports `Unsupported` (issue #806).
- AC-3 and E-AC-3 tracks now decode on Windows too, through Media Foundation's Dolby Digital decoder: `NativeAc3Decoder` and `OnDemandPlayer` decode them there at the stream's own sample rate and channel count, up to 5.1 for AC-3 and 7.1 for E-AC-3, in WAVE channel order. Windows editions without a decoding Dolby MFT (the N editions, and Windows Server, whose decoder only passes the stream through as S/PDIF) report `Unsupported` (issue #807).

## 0.5.959 - 2026-12-11

## 0.5.958 - 2026-12-11

## 0.5.957 - 2026-12-11

## 0.5.956 - 2026-12-11

## 0.5.955 - 2026-12-10

## 0.5.954 - 2026-12-10

## 0.5.953 - 2026-12-10

## 0.5.952 - 2026-12-10

## 0.5.951 - 2026-12-10

## 0.5.950 - 2026-12-10

## 0.5.949 - 2026-12-10

## 0.5.948 - 2026-12-09

## 0.5.947 - 2026-12-09

## 0.5.946 - 2026-12-09

## 0.5.945 - 2026-12-09

## 0.5.944 - 2026-12-09

## 0.5.943 - 2026-12-09

## 0.5.942 - 2026-12-09

## 0.5.941 - 2026-12-09

## 0.5.940 - 2026-12-09

## 0.5.939 - 2026-12-09

## 0.5.938 - 2026-12-09

## 0.5.937 - 2026-12-09

## 0.5.936 - 2026-12-09

## 0.5.935 - 2026-12-09

## 0.5.934 - 2026-12-09

## 0.5.933 - 2026-12-09

## 0.5.932 - 2026-12-09

## 0.5.931 - 2026-12-09

## 0.5.930 - 2026-12-09

## 0.5.929 - 2026-12-09

## 0.5.928 - 2026-12-09

## 0.5.927 - 2026-12-09

## 0.5.926 - 2026-12-09

## 0.5.925 - 2026-12-09

## 0.5.924 - 2026-12-09

## 0.5.923 - 2026-12-09

## 0.5.922 - 2026-12-09

## 0.5.921 - 2026-12-09

## 0.5.920 - 2026-12-09

## 0.5.919 - 2026-12-09

## 0.5.918 - 2026-12-09

## 0.5.917 - 2026-12-09

## 0.5.916 - 2026-12-09

## 0.5.915 - 2026-12-09

## 0.5.914 - 2026-12-09

## 0.5.913 - 2026-12-09

## 0.5.912 - 2026-12-09

## 0.5.911 - 2026-12-09

## 0.5.910 - 2026-12-09

## 0.5.909 - 2026-12-09

## 0.5.908 - 2026-12-09

## 0.5.907 - 2026-12-09

## 0.5.906 - 2026-12-09

## 0.5.905 - 2026-12-09

## 0.5.904 - 2026-12-08

## 0.5.903 - 2026-12-08

## 0.5.902 - 2026-12-08

## 0.5.901 - 2026-12-08

## 0.5.900 - 2026-12-08

## 0.5.899 - 2026-12-08

## 0.5.898 - 2026-12-08

## 0.5.897 - 2026-12-08

## 0.5.896 - 2026-12-08

## 0.5.895 - 2026-12-08

## 0.5.894 - 2026-12-08

## 0.5.893 - 2026-12-08

## 0.5.892 - 2026-12-08

## 0.5.891 - 2026-12-08

## 0.5.890 - 2026-12-08

## 0.5.889 - 2026-12-08

## 0.5.888 - 2026-12-08

## 0.5.887 - 2026-12-08

## 0.5.886 - 2026-12-08

## 0.5.885 - 2026-12-08

## 0.5.884 - 2026-12-08

## 0.5.883 - 2026-12-08

## 0.5.882 - 2026-12-08

## 0.5.881 - 2026-12-08

## 0.5.880 - 2026-12-08

## 0.5.879 - 2026-12-08

## 0.5.878 - 2026-12-08

## 0.5.877 - 2026-12-08

## 0.5.876 - 2026-12-08

## 0.5.875 - 2026-12-08

## 0.5.874 - 2026-12-08

## 0.5.873 - 2026-12-08

## 0.5.872 - 2026-12-08

## 0.5.871 - 2026-12-08

## 0.5.870 - 2026-12-08

## 0.5.869 - 2026-12-08

## 0.5.868 - 2026-12-08

## 0.5.867 - 2026-12-08

## 0.5.866 - 2026-12-08

## 0.5.865 - 2026-12-08

## 0.5.864 - 2026-12-08

## 0.5.863 - 2026-12-08

## 0.5.862 - 2026-12-08

## 0.5.861 - 2026-12-08

## 0.5.860 - 2026-12-08

## 0.5.859 - 2026-12-08

## 0.5.858 - 2026-12-08

## 0.5.857 - 2026-12-08

## 0.5.856 - 2026-12-08

## 0.5.855 - 2026-12-08

## 0.5.854 - 2026-12-08

## 0.5.853 - 2026-12-08

## 0.5.852 - 2026-12-08

## 0.5.851 - 2026-12-08

## 0.5.850 - 2026-12-08

## 0.5.849 - 2026-12-08

## 0.5.848 - 2026-12-08

## 0.5.847 - 2026-12-08

## 0.5.846 - 2026-12-08

## 0.5.845 - 2026-12-08

## 0.5.844 - 2026-12-08

## 0.5.843 - 2026-12-08

## 0.5.842 - 2026-12-08

## 0.5.841 - 2026-12-08

## 0.5.840 - 2026-12-08

## 0.5.839 - 2026-12-05
- `WebmCuedIndex`, the Cues-based WebM/Matroska index, now trims an MP3 track whose first block is the encoder's Xing/Info frame by its LAME tag, as `WebmDemuxer` does: `WebmCuedIndex::audio_timing` gives the same priming and padding, and each span's tracks carry `Track::mp3_info_frame`. Tracks that declare `CodecDelay` or `DiscardPadding` keep that timing (issue #792).

## 0.5.838 - 2026-12-05

## 0.5.837 - 2026-12-05

## 0.5.836 - 2026-12-05

## 0.5.835 - 2026-12-05

## 0.5.834 - 2026-12-05

## 0.5.833 - 2026-12-05

## 0.5.832 - 2026-12-05

## 0.5.831 - 2026-12-05

## 0.5.830 - 2026-12-05
- An MP3 track remuxed from an `.mp3` with the encoder's Xing/Info frame kept as its first packet, and no MP4 edit list or Matroska `CodecDelay`/`DiscardPadding`, now plays gaplessly: the frame's LAME tag gives the encoder delay and padding, so the track presents exactly the encoded audio, with no leading frame of silence and no trailing padding. Tracks whose container gives the timing keep it (issue #789).

## 0.5.829 - 2026-12-05

## 0.5.828 - 2026-12-05

## 0.5.827 - 2026-12-05

## 0.5.826 - 2026-12-05

## 0.5.825 - 2026-12-05

## 0.5.824 - 2026-12-05

## 0.5.823 - 2026-12-05

## 0.5.822 - 2026-12-05

## 0.5.821 - 2026-12-05

## 0.5.820 - 2026-12-05

## 0.5.819 - 2026-12-05

## 0.5.818 - 2026-12-05

## 0.5.817 - 2026-12-05
- MP3 audio now opens and decodes: MP4 `mp4a` tracks whose `esds` names MPEG-1 or MPEG-2 audio (object type `0x6B` or `0x69`), `.mp3` sample entries, and Matroska `A_MPEG/L3` tracks read as the new `Codec::Mp3`, and `NativeMp3Decoder` (the new `mp3-decoder` feature, part of `all`) decodes them sample-exactly through `AudioSampleReader` and on-demand playback, through WebCodecs in the browser where it can. An `mp4a` track with any other unknown object type now reports an unsupported codec naming the type instead of a malformed AAC configuration (issue #771).
- Matroska MPEG audio Layer II and Layer I tracks (`A_MPEG/L2`, `A_MPEG/L1`) also open as `Codec::Mp3` and decode through `NativeMp3Decoder`. The new `Track::mpeg_audio_layer` records a Matroska MPEG audio track's layer, so its packets get the right decoded lengths from the index: 1152 samples per Layer II frame at every sample rate, where a Layer III frame below 32 kHz is 576 (issue #788).

## 0.5.816 - 2026-12-05
- The pure-Rust HEVC encoder now codes B pictures in its lossy modes: two between consecutive anchor pictures, each predicted from the anchor before it, the anchor after it, or both averaged (list-0, list-1 and bi-predicted prediction units, with bi-predictive merge candidates). Samples come out in decoding order, with decode times counting samples from zero and presentation times the input frames' own, so `Mp4Muxer` writes a `ctts` box and the track still starts at time zero beside its audio. The encoder holds up to two frames until the anchor after them arrives, a keyframe starts, or `finish()`. At the same QP a moving test sequence codes 2 to 19% smaller than with P pictures only, for 0.5 to 0.75 dB more PSNR. Target-bitrate rate control gives B pictures their own share of each keyframe interval (issue #786).

## 0.5.815 - 2026-12-05
- zvidlib can now encode FLAC: `native_flac_audio_encoder_factory` is a pure-Rust lossless encoder (16- or 24-bit, up to eight channels) behind the new `flac-encoder` feature, `Mp4Muxer` writes FLAC tracks as `fLaC` sample entries with a `dfLa` box, and a browser `mp4` output takes `audioCodec: "flac"` (issue #776).

## 0.5.814 - 2026-12-05
- Browser builds decode FLAC audio through WebCodecs (`AudioDecoder` with `codec: "flac"`) when the browser supports it, falling back to the pure-Rust FLAC decoder otherwise, in `AudioStream` reads and on-demand playback (issue #777).

## 0.5.813 - 2026-12-05

## 0.5.812 - 2026-12-05

## 0.5.811 - 2026-12-05

## 0.5.810 - 2026-12-05

## 0.5.809 - 2026-12-05

## 0.5.808 - 2026-12-05

## 0.5.807 - 2026-12-05

## 0.5.806 - 2026-12-05

## 0.5.805 - 2026-12-05

## 0.5.804 - 2026-12-05
- FLAC audio decodes: MP4 `fLaC` tracks and Matroska and WebM `A_FLAC` tracks demux, decode sample for sample through `AudioSampleReader` with the pure-Rust `NativeFlacDecoder`, and play on demand. The decoder is built with the new `flac-decoder` feature, part of `all` (issue #775).
- The pure-Rust H.264 decoder now decodes interlaced streams, field pictures (PAFF) and MBAFF frames alike, so broadcast captures, AVCHD camcorder files and TV recordings play with `HardwarePreference::Avoid`, on Linux without NVDEC, and in the WebAssembly fallback; interlaced pictures come out as woven frames matching FFmpeg's and the hardware backends' (issue #774).

## 0.5.803 - 2026-12-05
- The pure-Rust HEVC encoder now codes P pictures with motion-compensated inter prediction (skip, merge and AMVP prediction units over 2Nx2N, 2NxN and Nx2N partitions, quarter-sample motion), with an IDR picture every keyframe interval: one second by default, or set with four big-endian bytes after the QP byte or the bitrate. At the same QP, moving content codes two and a half to five times smaller, and target-bitrate rate control splits each interval's budget between I and P pictures. An interval of one keeps the previous all-IDR output, and lossless PCM output is unchanged (issue #772).

## 0.5.802 - 2026-12-05

## 0.5.801 - 2026-12-05

## 0.5.800 - 2026-12-05

## 0.5.799 - 2026-12-05

## 0.5.798 - 2026-12-05

## 0.5.797 - 2026-12-05

- `WebmDemuxer` now reads HEVC (`V_MPEGH/ISO/HEVC`) video tracks from Matroska files instead of rejecting them as an unsupported codec (issue #773), so `.mkv` files from cameras, OBS and downloads open and decode like the same stream in MP4, B-frames included. The track's `CodecPrivate` becomes the `hvcC` box an MP4 HEVC track carries, a missing or malformed `HEVCDecoderConfigurationRecord` is rejected with an error naming what is wrong, and each frame's decode timestamp is rebuilt from the presentation timestamps Matroska stores.

## 0.5.796 - 2026-12-02
- The Vorbis decoder now rejects a floor 1 setup whose X list repeats the implicit 0 entry, which the Vorbis I specification makes undecodable (issue #768).

## 0.5.795 - 2026-12-02

## 0.5.794 - 2026-12-02

## 0.5.793 - 2026-12-02

## 0.5.792 - 2026-12-02

## 0.5.791 - 2026-12-02

## 0.5.790 - 2026-12-02

## 0.5.789 - 2026-12-02

## 0.5.788 - 2026-12-02

## 0.5.787 - 2026-12-02

## 0.5.786 - 2026-12-02

## 0.5.785 - 2026-12-02

## 0.5.784 - 2026-12-02

## 0.5.783 - 2026-12-02

## 0.5.782 - 2026-12-02

## 0.5.781 - 2026-12-02

## 0.5.780 - 2026-12-02

## 0.5.779 - 2026-12-02

## 0.5.778 - 2026-12-02

## 0.5.777 - 2026-12-02

## 0.5.776 - 2026-12-02

## 0.5.775 - 2026-12-02

## 0.5.774 - 2026-12-02

## 0.5.773 - 2026-12-02

## 0.5.772 - 2026-12-02

## 0.5.771 - 2026-12-02

## 0.5.770 - 2026-12-02

## 0.5.769 - 2026-12-02

## 0.5.768 - 2026-12-02

## 0.5.767 - 2026-12-02

## 0.5.766 - 2026-12-02

## 0.5.765 - 2026-12-02

## 0.5.764 - 2026-12-02

## 0.5.763 - 2026-12-02

## 0.5.762 - 2026-12-02

## 0.5.761 - 2026-12-02

## 0.5.760 - 2026-12-02

## 0.5.759 - 2026-12-02

## 0.5.758 - 2026-12-02

## 0.5.757 - 2026-12-02

## 0.5.756 - 2026-12-02

## 0.5.755 - 2026-12-02

## 0.5.754 - 2026-12-02

## 0.5.753 - 2026-12-02

## 0.5.752 - 2026-12-02

## 0.5.751 - 2026-12-02

## 0.5.750 - 2026-12-02

## 0.5.749 - 2026-12-02

## 0.5.748 - 2026-12-02

## 0.5.747 - 2026-12-02

## 0.5.746 - 2026-12-02

## 0.5.745 - 2026-12-02

## 0.5.744 - 2026-12-02

## 0.5.743 - 2026-12-02

## 0.5.742 - 2026-12-02

## 0.5.741 - 2026-12-02

## 0.5.740 - 2026-12-02

## 0.5.739 - 2026-12-02

## 0.5.738 - 2026-12-02

## 0.5.737 - 2026-12-02

## 0.5.736 - 2026-12-02

## 0.5.735 - 2026-12-02

## 0.5.734 - 2026-12-02

## 0.5.733 - 2026-12-01

## 0.5.732 - 2026-12-01

## 0.5.731 - 2026-12-01

## 0.5.730 - 2026-12-01

## 0.5.729 - 2026-12-01

## 0.5.728 - 2026-12-01

## 0.5.727 - 2026-12-01

## 0.5.726 - 2026-12-01

## 0.5.725 - 2026-12-01

## 0.5.724 - 2026-12-01

## 0.5.723 - 2026-12-01

## 0.5.722 - 2026-12-01

## 0.5.721 - 2026-12-01

## 0.5.720 - 2026-12-01

## 0.5.719 - 2026-12-01

## 0.5.718 - 2026-12-01

## 0.5.717 - 2026-12-01

## 0.5.716 - 2026-12-01

## 0.5.715 - 2026-12-01

## 0.5.714 - 2026-12-01

## 0.5.713 - 2026-12-01

## 0.5.712 - 2026-12-01

## 0.5.711 - 2026-12-01

## 0.5.710 - 2026-12-01

## 0.5.709 - 2026-12-01

## 0.5.708 - 2026-12-01

## 0.5.707 - 2026-12-01

## 0.5.706 - 2026-12-01

## 0.5.705 - 2026-12-01

## 0.5.704 - 2026-12-01

## 0.5.703 - 2026-12-01

## 0.5.702 - 2026-12-01

## 0.5.701 - 2026-12-01

## 0.5.700 - 2026-12-01

## 0.5.699 - 2026-12-01

## 0.5.698 - 2026-12-01

## 0.5.697 - 2026-12-01

## 0.5.696 - 2026-12-01

## 0.5.695 - 2026-12-01

## 0.5.694 - 2026-12-01

## 0.5.693 - 2026-12-01

## 0.5.692 - 2026-12-01

## 0.5.691 - 2026-12-01

## 0.5.690 - 2026-12-01

## 0.5.689 - 2026-12-01

## 0.5.688 - 2026-12-01

## 0.5.687 - 2026-12-01

## 0.5.686 - 2026-12-01

## 0.5.685 - 2026-12-01

## 0.5.684 - 2026-12-01

## 0.5.683 - 2026-12-01

## 0.5.682 - 2026-12-01

## 0.5.681 - 2026-12-01

## 0.5.680 - 2026-12-01

## 0.5.679 - 2026-12-01

## 0.5.678 - 2026-12-01

## 0.5.677 - 2026-12-01

## 0.5.676 - 2026-12-01

## 0.5.675 - 2026-12-01

## 0.5.674 - 2026-12-01

## 0.5.673 - 2026-12-01

## 0.5.672 - 2026-12-01

## 0.5.671 - 2026-12-01

## 0.5.670 - 2026-12-01

## 0.5.669 - 2026-12-01

## 0.5.668 - 2026-12-01

## 0.5.667 - 2026-12-01

## 0.5.666 - 2026-12-01

## 0.5.665 - 2026-12-01

## 0.5.664 - 2026-12-01

## 0.5.663 - 2026-12-01

## 0.5.662 - 2026-12-01

## 0.5.661 - 2026-12-01

## 0.5.660 - 2026-12-01

## 0.5.659 - 2026-12-01

## 0.5.658 - 2026-12-01

## 0.5.657 - 2026-12-01

## 0.5.656 - 2026-12-01

## 0.5.655 - 2026-12-01

## 0.5.654 - 2026-12-01

## 0.5.653 - 2026-12-01

## 0.5.652 - 2026-12-01

## 0.5.651 - 2026-12-01

## 0.5.650 - 2026-12-01

## 0.5.649 - 2026-12-01

## 0.5.648 - 2026-12-01

## 0.5.647 - 2026-12-01

## 0.5.646 - 2026-12-01

## 0.5.645 - 2026-12-01

## 0.5.644 - 2026-12-01

## 0.5.643 - 2026-12-01

## 0.5.642 - 2026-12-01

## 0.5.641 - 2026-12-01

## 0.5.640 - 2026-12-01

## 0.5.639 - 2026-12-01

## 0.5.638 - 2026-12-01

## 0.5.637 - 2026-12-01

## 0.5.636 - 2026-12-01

## 0.5.635 - 2026-12-01

## 0.5.634 - 2026-12-01

## 0.5.633 - 2026-12-01

## 0.5.632 - 2026-12-01

## 0.5.631 - 2026-12-01

## 0.5.630 - 2026-12-01

## 0.5.629 - 2026-12-01

## 0.5.628 - 2026-12-01

## 0.5.627 - 2026-12-01

## 0.5.626 - 2026-12-01

## 0.5.625 - 2026-12-01

## 0.5.624 - 2026-12-01

## 0.5.623 - 2026-12-01

## 0.5.622 - 2026-12-01

## 0.5.621 - 2026-12-01

## 0.5.620 - 2026-12-01

## 0.5.619 - 2026-12-01

## 0.5.618 - 2026-12-01

## 0.5.617 - 2026-12-01

## 0.5.616 - 2026-12-01

## 0.5.615 - 2026-12-01

## 0.5.614 - 2026-12-01

## 0.5.613 - 2026-12-01

## 0.5.612 - 2026-12-01

## 0.5.611 - 2026-12-01

## 0.5.610 - 2026-12-01

## 0.5.609 - 2026-12-01

## 0.5.608 - 2026-12-01

## 0.5.607 - 2026-12-01

## 0.5.606 - 2026-12-01

## 0.5.605 - 2026-12-01

## 0.5.604 - 2026-12-01

## 0.5.603 - 2026-12-01

## 0.5.602 - 2026-12-01

## 0.5.601 - 2026-12-01

## 0.5.600 - 2026-12-01

## 0.5.599 - 2026-12-01

## 0.5.598 - 2026-12-01

## 0.5.597 - 2026-12-01

## 0.5.596 - 2026-12-01

## 0.5.595 - 2026-12-01

## 0.5.594 - 2026-12-01

## 0.5.593 - 2026-12-01

## 0.5.592 - 2026-12-01

## 0.5.591 - 2026-12-01

## 0.5.590 - 2026-12-01

## 0.5.589 - 2026-12-01

## 0.5.588 - 2026-12-01

## 0.5.587 - 2026-12-01

## 0.5.586 - 2026-12-01

## 0.5.585 - 2026-12-01

## 0.5.584 - 2026-12-01

## 0.5.583 - 2026-12-01

## 0.5.582 - 2026-12-01

## 0.5.581 - 2026-12-01

## 0.5.580 - 2026-12-01

## 0.5.579 - 2026-12-01

## 0.5.578 - 2026-12-01

## 0.5.577 - 2026-12-01

## 0.5.576 - 2026-12-01

## 0.5.575 - 2026-12-01

## 0.5.574 - 2026-12-01

## 0.5.573 - 2026-12-01

## 0.5.572 - 2026-12-01

## 0.5.571 - 2026-12-01

## 0.5.570 - 2026-12-01

## 0.5.569 - 2026-12-01

## 0.5.568 - 2026-12-01

## 0.5.567 - 2026-12-01

## 0.5.566 - 2026-12-01

## 0.5.565 - 2026-12-01

## 0.5.564 - 2026-12-01

## 0.5.563 - 2026-12-01

## 0.5.562 - 2026-12-01

## 0.5.561 - 2026-12-01

## 0.5.560 - 2026-12-01

## 0.5.559 - 2026-12-01

## 0.5.558 - 2026-12-01

## 0.5.557 - 2026-12-01

## 0.5.556 - 2026-12-01

## 0.5.555 - 2026-12-01

## 0.5.554 - 2026-12-01

## 0.5.553 - 2026-12-01

## 0.5.552 - 2026-12-01

## 0.5.551 - 2026-12-01

## 0.5.550 - 2026-12-01

## 0.5.549 - 2026-12-01

## 0.5.548 - 2026-12-01

## 0.5.547 - 2026-12-01

## 0.5.546 - 2026-12-01

## 0.5.545 - 2026-12-01

## 0.5.544 - 2026-12-01

## 0.5.543 - 2026-12-01

## 0.5.542 - 2026-12-01

## 0.5.541 - 2026-12-01

## 0.5.540 - 2026-12-01

## 0.5.539 - 2026-12-01

## 0.5.538 - 2026-12-01

## 0.5.537 - 2026-12-01

## 0.5.536 - 2026-12-01

## 0.5.535 - 2026-12-01

## 0.5.534 - 2026-12-01

## 0.5.533 - 2026-12-01

## 0.5.532 - 2026-12-01

## 0.5.531 - 2026-12-01

## 0.5.530 - 2026-12-01

## 0.5.529 - 2026-12-01

## 0.5.528 - 2026-12-01

## 0.5.527 - 2026-12-01

## 0.5.526 - 2026-12-01

## 0.5.525 - 2026-12-01

## 0.5.524 - 2026-12-01

## 0.5.523 - 2026-12-01

## 0.5.522 - 2026-12-01

## 0.5.521 - 2026-12-01

## 0.5.520 - 2026-12-01

## 0.5.519 - 2026-12-01

## 0.5.518 - 2026-12-01

## 0.5.517 - 2026-12-01

## 0.5.516 - 2026-12-01

## 0.5.515 - 2026-12-01

## 0.5.514 - 2026-12-01

## 0.5.513 - 2026-12-01

## 0.5.512 - 2026-12-01

## 0.5.511 - 2026-12-01

## 0.5.510 - 2026-12-01

## 0.5.509 - 2026-12-01

## 0.5.508 - 2026-12-01

## 0.5.507 - 2026-12-01

## 0.5.506 - 2026-12-01

## 0.5.505 - 2026-12-01

## 0.5.504 - 2026-12-01

## 0.5.503 - 2026-12-01

## 0.5.502 - 2026-12-01

## 0.5.501 - 2026-12-01

## 0.5.500 - 2026-12-01

## 0.5.499 - 2026-12-01

## 0.5.498 - 2026-12-01

## 0.5.497 - 2026-12-01

## 0.5.496 - 2026-12-01

## 0.5.495 - 2026-12-01

## 0.5.494 - 2026-12-01

## 0.5.493 - 2026-12-01

## 0.5.492 - 2026-12-01

## 0.5.491 - 2026-12-01

## 0.5.490 - 2026-12-01

## 0.5.489 - 2026-12-01

## 0.5.488 - 2026-12-01

## 0.5.487 - 2026-12-01

## 0.5.486 - 2026-12-01

## 0.5.485 - 2026-12-01

## 0.5.484 - 2026-12-01

## 0.5.483 - 2026-12-01

## 0.5.482 - 2026-12-01

## 0.5.481 - 2026-12-01

## 0.5.480 - 2026-12-01

## 0.5.479 - 2026-12-01

## 0.5.478 - 2026-12-01

## 0.5.477 - 2026-12-01

## 0.5.476 - 2026-12-01

## 0.5.475 - 2026-12-01

## 0.5.474 - 2026-12-01

## 0.5.473 - 2026-12-01

## 0.5.472 - 2026-12-01

## 0.5.471 - 2026-12-01

## 0.5.470 - 2026-11-30

## 0.5.469 - 2026-11-30

## 0.5.468 - 2026-11-30

## 0.5.467 - 2026-11-30

## 0.5.466 - 2026-11-30

## 0.5.465 - 2026-11-30

## 0.5.464 - 2026-11-30

## 0.5.463 - 2026-11-30

## 0.5.462 - 2026-11-30

## 0.5.461 - 2026-11-30

## 0.5.460 - 2026-11-30

## 0.5.459 - 2026-11-30

## 0.5.458 - 2026-11-30

## 0.5.457 - 2026-11-30

## 0.5.456 - 2026-11-30

## 0.5.455 - 2026-11-30

## 0.5.454 - 2026-11-30

## 0.5.453 - 2026-11-30

## 0.5.452 - 2026-11-30

## 0.5.451 - 2026-11-30

## 0.5.450 - 2026-11-30

## 0.5.449 - 2026-11-30

## 0.5.448 - 2026-11-30

## 0.5.447 - 2026-11-30

## 0.5.446 - 2026-11-30

## 0.5.445 - 2026-11-30

## 0.5.444 - 2026-11-30

## 0.5.443 - 2026-11-30

## 0.5.442 - 2026-11-30

## 0.5.441 - 2026-11-30

## 0.5.440 - 2026-11-30

## 0.5.439 - 2026-11-30

## 0.5.438 - 2026-11-30

## 0.5.437 - 2026-11-30

## 0.5.436 - 2026-11-30

## 0.5.435 - 2026-11-30

## 0.5.434 - 2026-11-30

## 0.5.433 - 2026-11-30

## 0.5.432 - 2026-11-30

## 0.5.431 - 2026-11-30

## 0.5.430 - 2026-11-30

## 0.5.429 - 2026-11-30

## 0.5.428 - 2026-11-30

## 0.5.427 - 2026-11-30

## 0.5.426 - 2026-11-30

## 0.5.425 - 2026-11-30

## 0.5.424 - 2026-11-30

## 0.5.423 - 2026-11-30

## 0.5.422 - 2026-11-30

## 0.5.421 - 2026-11-30

## 0.5.420 - 2026-11-30

## 0.5.419 - 2026-11-30

## 0.5.418 - 2026-11-30

## 0.5.417 - 2026-11-30

## 0.5.416 - 2026-11-30

## 0.5.415 - 2026-11-30

## 0.5.414 - 2026-11-30

## 0.5.413 - 2026-11-30

## 0.5.412 - 2026-11-30

## 0.5.411 - 2026-11-30

## 0.5.410 - 2026-11-30

## 0.5.409 - 2026-11-30

## 0.5.408 - 2026-11-30

## 0.5.407 - 2026-11-30

## 0.5.406 - 2026-11-30

## 0.5.405 - 2026-11-30

## 0.5.404 - 2026-11-30

## 0.5.403 - 2026-11-30

## 0.5.402 - 2026-11-30

## 0.5.401 - 2026-11-30

## 0.5.400 - 2026-11-30

## 0.5.399 - 2026-11-30

## 0.5.398 - 2026-11-30

## 0.5.397 - 2026-11-30

## 0.5.396 - 2026-11-30

## 0.5.395 - 2026-11-30

## 0.5.394 - 2026-11-30

## 0.5.393 - 2026-11-30

## 0.5.392 - 2026-11-30

## 0.5.391 - 2026-11-30

## 0.5.390 - 2026-11-30

## 0.5.389 - 2026-11-30

## 0.5.388 - 2026-11-30

## 0.5.387 - 2026-11-30

## 0.5.386 - 2026-11-30

## 0.5.385 - 2026-11-30

## 0.5.384 - 2026-11-30

## 0.5.383 - 2026-11-30

## 0.5.382 - 2026-11-30

## 0.5.381 - 2026-11-30

## 0.5.380 - 2026-11-30

## 0.5.379 - 2026-11-30

## 0.5.378 - 2026-11-30

## 0.5.377 - 2026-11-30

## 0.5.376 - 2026-11-30

## 0.5.375 - 2026-11-30

## 0.5.374 - 2026-11-30

## 0.5.373 - 2026-11-30

## 0.5.372 - 2026-11-30

## 0.5.371 - 2026-11-30

## 0.5.370 - 2026-11-30

## 0.5.369 - 2026-11-30

## 0.5.368 - 2026-11-30

## 0.5.367 - 2026-11-30

## 0.5.366 - 2026-11-30

## 0.5.365 - 2026-11-30

## 0.5.364 - 2026-11-30

## 0.5.363 - 2026-11-30

## 0.5.362 - 2026-11-30

## 0.5.361 - 2026-11-30

## 0.5.360 - 2026-11-30

## 0.5.359 - 2026-11-30

## 0.5.358 - 2026-11-30

## 0.5.357 - 2026-11-30

## 0.5.356 - 2026-11-30

## 0.5.355 - 2026-11-30

## 0.5.354 - 2026-11-30

## 0.5.353 - 2026-11-30

## 0.5.352 - 2026-11-30

## 0.5.351 - 2026-11-30

## 0.5.350 - 2026-11-30

## 0.5.349 - 2026-11-30

## 0.5.348 - 2026-11-30

## 0.5.347 - 2026-11-30

## 0.5.346 - 2026-11-30

## 0.5.345 - 2026-11-30

## 0.5.344 - 2026-11-30

## 0.5.343 - 2026-11-30

## 0.5.342 - 2026-11-30

## 0.5.341 - 2026-11-30

## 0.5.340 - 2026-11-30

## 0.5.339 - 2026-11-30

## 0.5.338 - 2026-11-30

## 0.5.337 - 2026-11-30

## 0.5.336 - 2026-11-30

## 0.5.335 - 2026-11-30

## 0.5.334 - 2026-11-30

## 0.5.333 - 2026-11-30

## 0.5.332 - 2026-11-30

## 0.5.331 - 2026-11-30

## 0.5.330 - 2026-11-30

## 0.5.329 - 2026-11-30

## 0.5.328 - 2026-11-30

## 0.5.327 - 2026-11-30

## 0.5.326 - 2026-11-30

## 0.5.325 - 2026-11-30

## 0.5.324 - 2026-11-30

## 0.5.323 - 2026-11-30

## 0.5.322 - 2026-11-30

## 0.5.321 - 2026-11-30

## 0.5.320 - 2026-11-30

## 0.5.319 - 2026-11-30

## 0.5.318 - 2026-11-30

## 0.5.317 - 2026-11-30

## 0.5.316 - 2026-11-30

## 0.5.315 - 2026-11-30

## 0.5.314 - 2026-11-30

## 0.5.313 - 2026-11-30

## 0.5.312 - 2026-11-30

## 0.5.311 - 2026-11-30

## 0.5.310 - 2026-11-30

## 0.5.309 - 2026-11-30

## 0.5.308 - 2026-11-30

## 0.5.307 - 2026-11-30

## 0.5.306 - 2026-11-30

## 0.5.305 - 2026-11-30

## 0.5.304 - 2026-11-30

## 0.5.303 - 2026-11-30

## 0.5.302 - 2026-11-30

## 0.5.301 - 2026-11-30

## 0.5.300 - 2026-11-30

## 0.5.299 - 2026-11-30

## 0.5.298 - 2026-11-30

## 0.5.297 - 2026-11-30

## 0.5.296 - 2026-11-30

## 0.5.295 - 2026-11-30

## 0.5.294 - 2026-11-30

## 0.5.293 - 2026-11-30

## 0.5.292 - 2026-11-30

## 0.5.291 - 2026-11-30

## 0.5.290 - 2026-11-30

## 0.5.289 - 2026-11-30

## 0.5.288 - 2026-11-30

## 0.5.287 - 2026-11-30

## 0.5.286 - 2026-11-30

## 0.5.285 - 2026-11-30

## 0.5.284 - 2026-11-30

## 0.5.283 - 2026-11-30

## 0.5.282 - 2026-11-30

## 0.5.281 - 2026-11-30

## 0.5.280 - 2026-11-30

## 0.5.279 - 2026-11-30

## 0.5.278 - 2026-11-30

## 0.5.277 - 2026-11-30

## 0.5.276 - 2026-11-30

## 0.5.275 - 2026-11-30

## 0.5.274 - 2026-11-30

## 0.5.273 - 2026-11-30

## 0.5.272 - 2026-11-30

## 0.5.271 - 2026-11-30

## 0.5.270 - 2026-11-30

## 0.5.269 - 2026-11-30

## 0.5.268 - 2026-11-30

## 0.5.267 - 2026-11-30

## 0.5.266 - 2026-11-30

## 0.5.265 - 2026-11-30

## 0.5.264 - 2026-11-29

## 0.5.263 - 2026-11-29

## 0.5.262 - 2026-11-29

## 0.5.261 - 2026-11-29

## 0.5.260 - 2026-11-29

## 0.5.259 - 2026-11-29

## 0.5.258 - 2026-11-29

## 0.5.257 - 2026-11-29

## 0.5.256 - 2026-11-29

## 0.5.255 - 2026-11-29

## 0.5.254 - 2026-11-29

## 0.5.253 - 2026-11-29

## 0.5.252 - 2026-11-29

## 0.5.251 - 2026-11-29

## 0.5.250 - 2026-11-29

## 0.5.249 - 2026-11-29

## 0.5.248 - 2026-11-29

## 0.5.247 - 2026-11-29

## 0.5.246 - 2026-11-29

## 0.5.245 - 2026-11-29

## 0.5.244 - 2026-11-29

## 0.5.243 - 2026-11-29

## 0.5.242 - 2026-11-29

## 0.5.241 - 2026-11-29

## 0.5.240 - 2026-11-29

## 0.5.239 - 2026-11-29

## 0.5.238 - 2026-11-29

## 0.5.237 - 2026-11-29

## 0.5.236 - 2026-11-29

## 0.5.235 - 2026-11-29

## 0.5.234 - 2026-11-29

## 0.5.233 - 2026-11-29

## 0.5.232 - 2026-11-29

## 0.5.231 - 2026-11-29

## 0.5.230 - 2026-11-29

## 0.5.229 - 2026-11-29

## 0.5.228 - 2026-11-29

## 0.5.227 - 2026-11-29

## 0.5.226 - 2026-11-29

## 0.5.225 - 2026-11-29

## 0.5.224 - 2026-11-29

## 0.5.223 - 2026-11-29

## 0.5.222 - 2026-11-29

## 0.5.221 - 2026-11-29

## 0.5.220 - 2026-11-29

## 0.5.219 - 2026-11-29

## 0.5.218 - 2026-11-29

## 0.5.217 - 2026-11-29

## 0.5.216 - 2026-11-29

## 0.5.215 - 2026-11-29

## 0.5.214 - 2026-11-29

## 0.5.213 - 2026-11-29

## 0.5.212 - 2026-11-29

## 0.5.211 - 2026-11-29

## 0.5.210 - 2026-11-29

## 0.5.209 - 2026-11-29

## 0.5.208 - 2026-11-29

## 0.5.207 - 2026-11-29

## 0.5.206 - 2026-11-29

## 0.5.205 - 2026-11-29

## 0.5.204 - 2026-11-29

## 0.5.203 - 2026-11-29

## 0.5.202 - 2026-11-29

## 0.5.201 - 2026-11-29

## 0.5.200 - 2026-11-29

## 0.5.199 - 2026-11-29

## 0.5.198 - 2026-11-29

## 0.5.197 - 2026-11-29

## 0.5.196 - 2026-11-29

## 0.5.195 - 2026-11-29

## 0.5.194 - 2026-11-29

## 0.5.193 - 2026-11-29

## 0.5.192 - 2026-11-29

## 0.5.191 - 2026-11-29

## 0.5.190 - 2026-11-29

## 0.5.189 - 2026-11-29

## 0.5.188 - 2026-11-29

## 0.5.187 - 2026-11-29

## 0.5.186 - 2026-11-29

## 0.5.185 - 2026-11-29

## 0.5.184 - 2026-11-29

## 0.5.183 - 2026-11-29

## 0.5.182 - 2026-11-29

## 0.5.181 - 2026-11-29

## 0.5.180 - 2026-11-29

## 0.5.179 - 2026-11-29

## 0.5.178 - 2026-11-29

## 0.5.177 - 2026-11-29

## 0.5.176 - 2026-11-29

## 0.5.175 - 2026-11-29

## 0.5.174 - 2026-11-29

## 0.5.173 - 2026-11-29

## 0.5.172 - 2026-11-29

## 0.5.171 - 2026-11-29

## 0.5.170 - 2026-11-29

## 0.5.169 - 2026-11-29

## 0.5.168 - 2026-11-29

## 0.5.167 - 2026-11-29

## 0.5.166 - 2026-11-29

## 0.5.165 - 2026-11-29

## 0.5.164 - 2026-11-29

## 0.5.163 - 2026-11-29

## 0.5.162 - 2026-11-29

## 0.5.161 - 2026-11-29

## 0.5.160 - 2026-11-29

## 0.5.159 - 2026-11-29

## 0.5.158 - 2026-11-29

## 0.5.157 - 2026-11-29

## 0.5.156 - 2026-11-29

## 0.5.155 - 2026-11-29

## 0.5.154 - 2026-11-29

## 0.5.153 - 2026-11-29

## 0.5.152 - 2026-11-29

## 0.5.151 - 2026-11-29

## 0.5.150 - 2026-11-29

## 0.5.149 - 2026-11-29

## 0.5.148 - 2026-11-29

## 0.5.147 - 2026-11-29

## 0.5.146 - 2026-11-29

## 0.5.145 - 2026-11-29

## 0.5.144 - 2026-11-29

## 0.5.143 - 2026-11-29

## 0.5.142 - 2026-11-29

## 0.5.141 - 2026-11-29

## 0.5.140 - 2026-11-29

## 0.5.139 - 2026-11-29

## 0.5.138 - 2026-11-29

## 0.5.137 - 2026-11-29

## 0.5.136 - 2026-11-29

## 0.5.135 - 2026-11-29

## 0.5.134 - 2026-11-29

## 0.5.133 - 2026-11-29

## 0.5.132 - 2026-11-29

## 0.5.131 - 2026-11-29

## 0.5.130 - 2026-11-29

## 0.5.129 - 2026-11-29

## 0.5.128 - 2026-11-29

## 0.5.127 - 2026-11-29

## 0.5.126 - 2026-11-29

## 0.5.125 - 2026-11-29

## 0.5.124 - 2026-11-29

## 0.5.123 - 2026-11-29

## 0.5.122 - 2026-11-29

## 0.5.121 - 2026-11-29

## 0.5.120 - 2026-11-29

## 0.5.119 - 2026-11-29

## 0.5.118 - 2026-11-29

## 0.5.117 - 2026-11-29

## 0.5.116 - 2026-11-29

## 0.5.115 - 2026-11-29

## 0.5.114 - 2026-11-29

## 0.5.113 - 2026-11-29

## 0.5.112 - 2026-11-29

## 0.5.111 - 2026-11-29

## 0.5.110 - 2026-11-29

## 0.5.109 - 2026-11-29

## 0.5.108 - 2026-11-29

## 0.5.107 - 2026-11-29

## 0.5.106 - 2026-11-29

## 0.5.105 - 2026-11-29

## 0.5.104 - 2026-11-29

## 0.5.103 - 2026-11-29

## 0.5.102 - 2026-11-29

## 0.5.101 - 2026-11-29

## 0.5.100 - 2026-11-29

## 0.5.99 - 2026-11-29

## 0.5.98 - 2026-11-29

## 0.5.97 - 2026-11-29

## 0.5.96 - 2026-11-29

## 0.5.95 - 2026-11-29

## 0.5.94 - 2026-11-29

## 0.5.93 - 2026-11-29

## 0.5.92 - 2026-11-29

## 0.5.91 - 2026-11-29

## 0.5.90 - 2026-11-29

## 0.5.89 - 2026-11-29

## 0.5.88 - 2026-11-29

## 0.5.87 - 2026-11-29

## 0.5.86 - 2026-11-29

## 0.5.85 - 2026-11-29

## 0.5.84 - 2026-11-29

## 0.5.83 - 2026-11-29

## 0.5.82 - 2026-11-29

## 0.5.81 - 2026-11-29

## 0.5.80 - 2026-11-29

## 0.5.79 - 2026-11-29

## 0.5.78 - 2026-11-29

## 0.5.77 - 2026-11-29

## 0.5.76 - 2026-11-29

## 0.5.75 - 2026-11-29

## 0.5.74 - 2026-11-29

## 0.5.73 - 2026-11-29

## 0.5.72 - 2026-11-29

## 0.5.71 - 2026-11-29

## 0.5.70 - 2026-11-29

## 0.5.69 - 2026-11-29

## 0.5.68 - 2026-11-29

## 0.5.67 - 2026-11-29

## 0.5.66 - 2026-11-29

## 0.5.65 - 2026-11-29

## 0.5.64 - 2026-11-29

## 0.5.63 - 2026-11-29

## 0.5.62 - 2026-11-29

## 0.5.61 - 2026-11-29
- MP4 files with 88.2 or 96 kHz AAC audio now mux and demux (issue #760). `Mp4Muxer` used to wrap the audio sample entry's rate, which holds at most 65,535 Hz, so 96 kHz came out as 30,464 Hz and `Mp4Demuxer` rejected the file. Such rates are now written as 0, as FFmpeg does, and read back from the AAC configuration, so FFmpeg and other players decode the track at its real rate.

## 0.5.60 - 2026-11-29

## 0.5.59 - 2026-11-29

## 0.5.58 - 2026-11-29

- AAC audio can now be encoded on Linux and every other native target, not only on macOS and Windows (issue #704). `zvidlib-aac-encoder` has its own pure-Rust AAC-LC encoder, with no dependencies: a sine-window MDCT that switches to short windows on transients, a psychoacoustic model, per-band mid/side stereo, and a rate loop that holds the requested average bit rate with a bit reservoir. It encodes every MPEG-4 audio sampling rate and mono through 5.1, and reports its one-frame encoder delay and its end padding exactly, so gapless round trips come back sample for sample. `native_aac_audio_encoder_factory` still uses AudioToolbox on macOS and Media Foundation on Windows, and now falls back to the pure-Rust encoder where there is no platform encoder (it used to report `HardwareUnavailable`), for configurations the platform encoder rejects, and for three to six channels. The new `aac_audio_encoder_factory(HardwarePreference)` chooses explicitly: `Require` uses only the platform encoder, and `Avoid` always uses the pure-Rust one, so the output is the same on every target. Input with more than two channels is in WAVE order (front left, front right, center, LFE, back left, back right for 5.1). The pure-Rust encoder defaults to 64 kb/s per full-bandwidth channel, and its output decodes with FFmpeg, AudioToolbox and Media Foundation.
- An MP4 audio track's gapless trim no longer cuts up to a millisecond off its end (issue #704). `Mp4Muxer` wrote the edit list in a 1,000-tick movie timescale, so a track whose length was not a whole number of milliseconds presented fewer samples than were encoded; 96,333 samples at 48 kHz came back as 96,288. The movie timescale is now the sample rate of the first audio track with a gapless trim, unless a track's duration would not fit that clock's 32-bit fields.

## 0.5.57 - 2026-11-29

## 0.5.56 - 2026-11-29

## 0.5.55 - 2026-11-29

## 0.5.54 - 2026-11-29

## 0.5.53 - 2026-11-29

## 0.5.52 - 2026-11-29

## 0.5.51 - 2026-11-29

## 0.5.50 - 2026-11-29

## 0.5.49 - 2026-11-29

## 0.5.48 - 2026-11-29

## 0.5.47 - 2026-11-29

## 0.5.46 - 2026-11-29

## 0.5.45 - 2026-11-29

## 0.5.44 - 2026-11-29

## 0.5.43 - 2026-11-29

## 0.5.42 - 2026-11-29

## 0.5.41 - 2026-11-29

## 0.5.40 - 2026-11-29
- The pure-Rust H.264 encoder's B-frames now split macroblocks into 16x8, 8x16 and 8x8 partitions, each predicted from the frame before, the frame after, or both, and an 8x8 partition can also use direct prediction (issue #758). Where neighboring frames' macroblocks were split, B-frames can now skip or use direct prediction for those macroblocks too. Main profile streams with B-frames come out sharper at the same bit rate on scenes where parts of a macroblock move differently. B-frames take up to about twice as long to encode on such scenes.

## 0.5.39 - 2026-11-29

## 0.5.38 - 2026-11-29

## 0.5.37 - 2026-11-29

## 0.5.36 - 2026-11-29

## 0.5.35 - 2026-11-29

## 0.5.34 - 2026-11-29

## 0.5.33 - 2026-11-29

## 0.5.32 - 2026-11-29

## 0.5.31 - 2026-11-29

## 0.5.30 - 2026-11-29

- H.264 now decodes in pure Rust where no hardware decoder takes it (issue #708): on Linux and other hosts without a backend, with `HardwarePreference::Avoid`, in builds without the `hardware` feature, and in the browser when `WebCodecs` cannot decode the track. `native_h264_video_decoder_factory` falls back to the new software decoder, so `ExactFrameReader::get(n)` returns exactly frame `n` of an H.264 track on every target. It decodes frame-coded 8-bit 4:2:0 Constrained Baseline, Main and High streams - CAVLC and CABAC, B-frames, multiple and long-term references, direct and weighted prediction, the 8x8 transform and scaling matrices - and its pictures match FFmpeg's on every such stream of the ITU-T H.264.1 conformance suite. Interlaced streams, 4:2:2, 4:4:4 and high bit depth streams, slice groups and SP/SI slices are refused with `Unsupported` when the track opens. Its RGBA output uses the hardware backends' BT.601 conversion, so the pixels are the same whichever backend decodes.

## 0.5.29 - 2026-11-29

## 0.5.28 - 2026-11-29

## 0.5.27 - 2026-11-29

## 0.5.26 - 2026-11-29

## 0.5.25 - 2026-11-29
- The pure-Rust H.264 encoder now predicts intra macroblocks from sixteen 4x4 blocks in nine directions as well as from whole 16x16 blocks, choosing per macroblock by rate and distortion, in key frames and P frames alike (issue #744). Detailed content such as fine edges and textures comes out about 1 dB sharper at the same bit rate, in both Constrained Baseline and Main profile streams.
- The pure-Rust H.264 encoder now splits P-frame macroblocks into 16x8, 8x16 and 8x8 partitions, and each 8x8 further into 8x4, 4x8 or 4x4, each with its own motion vector (issue #745). Scenes where different parts of a macroblock move differently now look sharper at the same bit rate. Encoding is somewhat slower: little on uniform motion, up to about four times on scenes where every macroblock splits.

## 0.5.24 - 2026-11-29

## 0.5.23 - 2026-11-29

- Get 10-bit AV1 samples at full precision (issue #731). The new `PixelFormat::Yuv420p10` holds planar 4:2:0 Y, U and V with each 10-bit sample in a little-endian 16-bit word, FFmpeg's `yuv420p10le` layout, so each plane's row is two bytes per sample. `native_av1_video_decoder_factory()` accepts it as `output_format` for 10-bit (`high_bitdepth`) AV1 Main tracks and returns the decoder's samples unchanged, instead of rounding them to 8 bits for `Rgba8`; a monochrome track's chroma planes hold the neutral value 512. Its output matches libdav1d's `yuv420p10le` output frame for frame. 8-bit tracks still decode to `Rgba8` only, and `Rgba8` output is unchanged. `FrameDigest` fingerprints `Yuv420p10` frames with format tag 5. `PixelFormat` is non-exhaustive, so existing matches are unaffected.
- Get 10-bit HEVC Main 10 samples at full precision (issue #756). `native_hevc_video_decoder_factory()` now accepts `PixelFormat::Yuv420p10` as `output_format` for 10-bit Main 10 tracks and returns the decoder's samples unchanged, instead of rounding them to 8 bits for `Rgba8`; its output matches FFmpeg's `yuv420p10le` decode frame for frame. These tracks are decoded in software, as Main 10 already was. 8- and 9-bit tracks are refused that format when the decoder is checked or created, and `Rgba8` output is unchanged.

## 0.5.22 - 2026-11-29

## 0.5.21 - 2026-11-29

## 0.5.20 - 2026-11-29

## 0.5.19 - 2026-11-29

- The pure-Rust H.264 encoder's Main profile streams now have B-frames (issue #747). With `CodecProfile::H264Main`, `native_h264_video_encoder_factory`'s software encoder puts two B-frames between each pair of anchor frames. At the same bit rate they reach a higher quality than P frames alone, by about 0.6 to 1.2 dB PSNR on the tests' moving content. Samples come out in decoding order with each frame's own presentation time, so `put(n)` writes an MP4 track that records composition offsets and still starts at zero with the audio aligned; FFmpeg and QuickTime show the frames in order. The encoder holds up to two frames until the frame after them is encoded, so `encode` can return no samples or several, and `finish` returns any still held. Baseline streams are unchanged.

## 0.5.18 - 2026-11-29

## 0.5.17 - 2026-11-29

## 0.5.16 - 2026-11-29

## 0.5.15 - 2026-11-29

## 0.5.14 - 2026-11-29

## 0.5.13 - 2026-11-29

## 0.5.12 - 2026-11-28

## 0.5.11 - 2026-11-28

- The pure-Rust H.264 encoder now writes Main profile streams with CABAC entropy coding (issue #746). `native_h264_video_encoder_factory` takes `CodecProfile::H264Main` in its software fallback and, for it, codes the same pictures as for `H264Baseline` with CABAC instead of CAVLC, so the stream is 14 to 20% smaller at the same quality. `H264Baseline` still writes Constrained Baseline with CAVLC. Under `HardwarePreference::Avoid`, Windows now encodes Main with the pure-Rust encoder rather than Media Foundation's software encoder, which it still uses for High.
- The README shows Qlty's maintainability and code coverage badges under its title, each linking to the project's Qlty page (issue #753).

## 0.5.10 - 2026-11-28

## 0.5.9 - 2026-11-28

## 0.5.8 - 2026-11-28

## 0.5.7 - 2026-11-28

## 0.5.6 - 2026-11-28

## 0.5.5 - 2026-11-28

## 0.5.4 - 2026-11-28

- The pure-Rust H.264 encoder now runs the in-loop deblocking filter (issue #743). Its streams used to turn the filter off, so blocking showed at low bit rates; every slice now enables it, and the encoder filters its own reconstruction before predicting the next frame from it, exactly as decoders do, so FFmpeg's output still matches the encoder's sample for sample. At the same bit rate, quality is higher, by about 1 to 2 dB PSNR at low rates on the tests' moving content. Streams are no longer byte-identical to 0.5.3's.

## 0.5.3 - 2026-11-28

- zvidlib can now write H.264 video without a platform encoder (issue #718). `native_h264_video_encoder_factory` falls back to a new pure-Rust Constrained Baseline encoder (the `zvidlib-h264-encoder` crate, behind the `h264-encoder` feature) where no platform encoder takes a configuration, and uses it first under `HardwarePreference::Avoid`. It runs natively on every platform and is the whole factory in WebAssembly builds, so `put(n)` with `Codec::H264` and `HardwarePreference::Avoid` now writes an MP4 that browsers, QuickTime and FFmpeg play, with the audio aligned to it. It takes `CodecProfile::H264Baseline` with limited-range `Rgba8` or `Bgra8` frames of even dimensions, codes IDR key frames and P frames with quarter-sample motion compensation and CAVLC, and puts its parameter sets in an `avcC` box for the MP4 muxer's `avc1` track. Its configuration takes the same forms as the VP8 encoder's: empty for the default quality, one byte for a fixed QP from 0 to 51, or a target bit rate optionally followed by a keyframe interval. Unlike the platform encoders it also takes a fixed QP, but only the Baseline profile; Windows still falls back to Media Foundation's software encoder under `Avoid` for Main and High.

## 0.5.2 - 2026-11-28

- The non-lossless AV1 inverse transform in `zvidlib-av1` has SSE4.1, AVX2 and NEON paths again (issue #740). 0.5.1 made it bit-exact to the AV1 specification and dropped the old vector kernels, so the native encoder's mode search and the bounded decoders ran it as scalar code. The new kernels use the specification's own arithmetic and produce exactly the same output, so streams are unchanged, but the inverse transform is about 1.5 to 5.7 times faster than the scalar path, depending on block size, on Apple Silicon NEON.
- Native code on macOS and Windows can now encode H.264/AVC (issue #716). The new `native_h264_video_encoder_factory`, behind the `h264-encoder` feature, which the `h264` shorthand and `all` now include, encodes `Codec::H264` in the new `CodecProfile::H264Baseline`, `H264Main` or `H264High` profile at a target bitrate and keyframe interval, configured the way the HEVC hardware encoders are. On macOS it uses VideoToolbox's hardware encoder; on Windows the GPU's hardware Media Foundation encoder (NVENC, Quick Sync or AMF), falling back under `HardwarePreference::Prefer` to the software H.264 encoder Windows ships, which `Avoid` selects directly. Its samples and `avcC` mux as an `avc1` MP4 track that browsers, QuickTime and FFmpeg play. Linux has no H.264 encoder yet: the factory reports `UnsupportedCodec` there, or `HardwareUnavailable` under `Require`.
- H.264/AVC video now decodes through the platform hardware decoders and the browser's WebCodecs, so `ExactFrameReader::get(n)` returns exactly frame `n` of an MP4's H.264 track, B-frames and long groups of pictures included (issue #709). The new `native_h264_video_decoder_factory` (Cargo feature `h264-decoder`, part of `all`, or the `h264` shorthand) decodes 8-bit 4:2:0 Baseline, Main and High streams on NVIDIA NVDEC on 64-bit Windows and Linux, then Media Foundation on Windows, then VideoToolbox on macOS, each configured from the track's `avcC` record, and its pictures match FFmpeg's. There is no pure-Rust H.264 decoder yet, so with no backend available, with `HardwarePreference::Avoid`, or without the `hardware` feature, it reports `HardwareUnavailable`. `derive_codec_string` now returns the `avc1.PPCCLL` codec string and an H.264 `CodecProfile` for an `avcC` record, and refuses High 10, 4:2:2 and 4:4:4 tracks with `Unsupported`; in the browser, `WebVideoDecodeSession` and on-demand playback decode H.264 through `WebCodecs` when the browser supports the track. The new `AvcConfigurationRecord` parses an `avcC` record, and `CodecProfile` gains `H264Baseline`, `H264Main` and `H264High`.

## 0.5.1 - 2026-11-28

- Quantized AV1 from the native encoder no longer drifts when it is decoded (issue #738). The encoder predicts every block from its own reconstruction, but its inverse transform only approximated the one the AV1 specification defines, so in busy, high-energy blocks its reconstruction differed by a few levels from what dav1d and zvidlib's own decoder rebuild from the same stream, luma and chroma alike. Every later block was predicted from samples the decoder did not have, so the error spread across the frame. The encoder now reconstructs with the specification's inverse transform, and its reconstruction matches dav1d's output sample for sample. Lossless streams were not affected. Streams encoded at a nonzero `base_q_idx` are not byte-identical to earlier releases, and the non-lossless inverse transform in `zvidlib-av1` no longer has a SIMD path, since it has to be bit-exact.
- VP9 profile 2 now decodes in hardware where the host has a backend for its bit depth (issue #727): NVDEC decodes 10- and 12-bit streams, and Media Foundation and VideoToolbox 10-bit ones, each matching the pure-Rust decoder's frames. `HardwarePreference::Prefer` and `Require` select hardware for a `CodecProfile::Vp9Profile2` track whose `vpcC` box or WebM `CodecPrivate` names its bit depth. A profile 2 track without one, or whose bit depth no backend on the host decodes, still decodes in pure Rust under `Prefer`, and `Require` reports `HardwareUnavailable`. `FrameShape` (`zvidlib-vp9-syntax`) has a new `bit_depth` field, so code that builds one with a struct literal has to set it.
- `WebmDemuxer` now reads H.264 (`V_MPEG4/ISO/AVC`) video tracks from Matroska and WebM files instead of rejecting them as an unsupported codec (issue #710). The track's `CodecPrivate` becomes the `avcC` box an MP4 H.264 track carries, its blocks are the same length-prefixed NAL units an MP4 sample holds, and because Matroska stores B-frames in decode order with presentation timestamps, each frame's decode timestamp is rebuilt from them, so a Matroska H.264 file indexes with the same decoder configuration, timestamps, durations and presentation order as the same stream remuxed to MP4. Decoding H.264 is tracked separately.
- The native AV1 encoder now encodes color (issue #703). `native_av1_video_encoder_factory()` accepts `Yuv420p8`, `Rgba8` and `Bgra8` input as well as `Gray8`, and codes it as AV1 Main 8-bit 4:2:0 key frames, lossless or quantized, with a matching `av1C` and sequence header; RGB input is converted with the BT.601 matrix in the configured range, which the stream signals. Quantized color frames predict chroma from luma (CfL) where it pays off and weigh chroma's quality and size in their block-size and transform-size choices (issue #735), which at the same quantizer makes colorful frames up to about 15% smaller with sharper color, or spends a little more where the old coding all but dropped the color. Native apps, and `HardwarePreference::Avoid`, can now write color AV1 MP4 and WebM files without WebCodecs. `Gray8` input still produces a monochrome stream, unchanged.
- The pure-Rust VP9 decoder now decodes VP9 profile 2, the 10- and 12-bit 4:2:0 streams YouTube serves for HDR and many screen recorders write, natively and in WebAssembly (issue #706). `native_vp9_video_decoder_factory` accepts `CodecProfile::Vp9Profile2` and a `vpcC` or WebM `CodecPrivate` declaring 10- or 12-bit 4:2:0. It decodes every coding tool profile 0 has at the higher bit depth, bit for bit as libvpx does on libvpx's profile 2 test vectors, and rounds each picture to 8 bits before the usual `Rgba8` conversion. In the browser, a profile 2 track goes to `WebCodecs` with its `vp09.02.*` codec string, and falls back to this decoder where `WebCodecs` cannot decode it. A WebM track without `CodecPrivate` opens as profile 2 when its first frame is one. `DecodedPicture` (`zvidlib-vp9-syntax`) has a new `bit_depth` field, and above 8 bits each plane holds two little-endian bytes per sample, so code that builds one with a struct literal has to set it. Profiles 1 and 3 (4:2:2, 4:4:0 and 4:4:4) are still refused.
- The native AV1 encoder now codes inter frames (issue #734). Until now every sample was an independent key frame. A three-byte `VideoEncoderConfig::configuration`, `base_q_idx` (0 for lossless) followed by a big-endian `u16` key frame interval as the native VP9 encoder takes it, makes `native_av1_video_encoder_factory()` code a key frame every that many frames and, between them, inter frames that predict each block from the previous frame with a quarter-sample motion search, for color and monochrome input. On moving content the stream is much smaller at the same quantizer: a third to a half smaller on the tests' panning texture with about the same quality. Key frames are sync samples and inter frames are marked dependent, so `ExactFrameReader` seeks restart at the nearest key frame, and the streams decode through dav1d and the native decoder in MP4 and WebM. An empty or one-byte configuration still codes every frame as a key frame, as before.
- HE-AAC v1 (SBR) and HE-AAC v2 (parametric stereo) audio in MP4 now decodes instead of being rejected as "AAC audio object type 5 is unsupported; AAC-LC is required" (issue #702). Broadcast captures, streaming downloads and low-bitrate recordings commonly carry it, and such files lost their audio entirely. `Track::aac_config` accepts all three ways HE-AAC is signaled: an `AudioSpecificConfig` naming object type 5 or 29 first, an AAC-LC one with the backward-compatible SBR and PS extension (as AudioToolbox and FFmpeg write it), and implicit signaling, a plain AAC-LC configuration whose `mp4a` sample entry gives twice its sample rate, and two channels over a mono core for PS (as FFmpeg writes it when it remuxes ADTS). An implicitly signaled stream's `audio_specific_config` is made explicit, so every decoder knows the output format before the first access unit. `AacTrackConfig::sample_rate` and `channels` are now the decoded output's: SBR doubles the core's sample rate and parametric stereo decodes its mono core to stereo, and every access unit decodes to 2048 frames, so `AudioSampleReader` ranges, priming and edit lists stay sample-exact at the output rate. `audio_object_type` is 5 or 29 for HE-AAC, as in its `mp4a.40.5` and `mp4a.40.29` codec strings, which is what the browser decodes through WebCodecs. The new `AacTrackConfig::has_sbr`, `has_ps`, `frame_length`, `core_sample_rate` and `core_channels` describe the stream. `NativeAacDecoder` decodes HE-AAC through AudioToolbox on macOS and through the pure-Rust `rusty_aac` crate everywhere else, while AAC-LC still decodes through Media Foundation on Windows and Symphonia on Linux. Media Foundation's decoder emits each access unit only once the next one arrives, and restarting it for every unit, which AAC-LC tolerates, leaves SBR's high band unlike an in-order decode (and HE-AAC v2 silent), so Windows does not use it for HE-AAC. Both backends keep the SBR filter banks' delay, as FFmpeg's decoder does, so their output lines up with FFmpeg's, and an in-order read matches FFmpeg's decode to a signal-to-noise ratio above 100 dB for HE-AAC v1 and 60 dB for HE-AAC v2 once its parametric stereo settles. After a seek, SBR's noise and sinusoid generators and an encoder's time-differential envelopes and stereo parameters cannot be rebuilt by any decoder, FFmpeg's included, so the high band has the right energy but not the same waveform, and HE-AAC v2's stereo balance may be a decibel or two off until the stream resynchronizes.
- The native AV1 encoder now encodes color (issue #703). `native_av1_video_encoder_factory()` accepts `Yuv420p8`, `Rgba8` and `Bgra8` input as well as `Gray8`, and codes it as AV1 Main 8-bit 4:2:0 key frames, lossless or quantized, with a matching `av1C` and sequence header; RGB input is converted with the BT.601 matrix in the configured range, which the stream signals. Native apps, and `HardwarePreference::Avoid`, can now write color AV1 MP4 and WebM files without WebCodecs. `Gray8` input still produces a monochrome stream, unchanged.
- Decode 10-bit AV1 in the software decoder (issue #705). `native_av1_video_decoder_factory()` now accepts AV1 Main tracks whose `av1C` and sequence header carry 10-bit (`high_bitdepth`) 4:2:0 or monochrome samples, as HDR video, many YouTube and anime encodes and camera and screen-recorder output do, and decodes them to `Rgba8` with every 10-bit sample rounded to the nearest 8-bit value before the same color conversion 8-bit streams take. Its 10-bit decode matches libdav1d's sample for sample. In the browser build, the software fallback now decodes these tracks too, so `VideoStream.get()` and `VideoStream.previews()` return frames for 10-bit AV1 recordings in browsers whose WebCodecs cannot decode them. 12-bit and 4:4:4 streams are still refused.
- `examples/web_canvas` now builds with Vite 8 instead of Vite 5, which pulled in versions of Vite, esbuild and source-map-js with known vulnerabilities (issue #699). Running the example with `pnpm dev` now needs Node.js 20.19 or 22.12 and later.
- Opening a WebM with `Cues` for on-demand playback no longer reads every block header in the file (issue #692). `OnDemandPlayer` and the browser's `OnDemandPlayback` read its header elements, its `Cues` and the block headers of its first cue span - a handful of requests however long the file is - and index each later span, from one cued key frame to the next, when playback or a seek first reaches it. Every span starts on a key frame and decodes on its own, while the audio decodes straight across span boundaries, so the frames and audio are exactly the ones indexing the whole file gives. A WebM without `Cues`, or with a Vorbis audio track, is still indexed whole when it opens. How many frames a cued WebM has is not known until all of it is indexed, so on-demand playback is now addressed by time, which breaks code that addressed it by frame: `OnDemandPlayer::seek` takes a `Duration` and the browser's `seek` a number of seconds; `OnDemandPlayer::present` returns an `OnDemandPresentation` with the frame's start `time`, and the browser's `present()` returns `{ time, finished, picture }` without `requestedFrame` and `frame`; `OnDemandPlayer::current_time` and the browser's `currentTime()` replace `current_frame_index` and `currentFrameIndex()`; `OnDemandPlayer::frame_count` returns an `Option`, and `frameCount` is `null` for a cued WebM; and `OnDemandPlayer::duration` and the browser's `duration()` give how long the presentation plays, estimated for a cued WebM from its declared `Duration` until playback reaches its last span. For Rust code building on the same pieces: `WebmCuedIndex` opens a cued WebM and indexes one span at a time with `index_span`; `TrackSampleLoader::with_cache` and `SampleCache` let loaders over different parts of a track share one budget, and `TrackSampleLoader::append` grows a loader's track; `AudioSampleReader` reads a window of a track's packets that need not start at zero, and `AudioSampleReader::replace_packets` grows it without resetting the decoder; `PlaybackController::seek_to_sample` seeks by time, and `PlaybackController::new_with_timeline` runs a controller on any `PresentationTimeline`, including a `LazyPresentationTimeline` indexed as playback reaches it; and `CachingByteSource` fetches each run of neighboring pages it does not hold with one read of its source.
- On-demand audio playback no longer prefetches forever when its audio budget cannot hold a packet together with the packets decoded ahead of it (issue #694). A read that seeks decodes a few preroll packets before the first one it needs - two for AAC, one for Vorbis, enough to cover 320 ms for Opus - and keeps none of them, so with a budget that held only part of that run, every prefetch loaded the same first packets and the read reported `WouldBlock` again, indefinitely; a Vorbis track did this whenever the budget held only its largest packet. `OnDemandPlayer` and the browser's `OnDemandPlayback` now refuse such an audio budget when they open, with `ResourceLimit`, and at any budget they accept every read completes. Rust code that builds an `OnDemandAudioSource` itself can do the same check with the new `TrackSampleLoader::check_audio_budget`, and `TrackSampleLoader::audio_budget_floor` gives the smallest budget that passes it.
- A `play` that reports `WouldBlock` no longer drops the audio from where playback starts (issue #695). `PlaybackController::play` started the output and marked itself playing before reading the first audio, so when that read reported `WouldBlock`, as on-demand playback does until the audio is loaded, the retry after a prefetch returned at once and the audio was scheduled from wherever the clock had run to by the first `present` or `pump_audio`. A `play` that reports `WouldBlock` now leaves the controller paused where it was, so the retry starts the audio from the play position. This affects the browser's `OnDemandPlayback.play()`, which throws `WOULD_BLOCK` until its audio is loaded, and the native `OnDemandPlayer::play`.
- A WebM's Vorbis audio track can now play on demand, within a bounded memory budget, instead of having every packet read up front (issue #686). A Vorbis packet's decoded length depends on its own block size and the previous packet's, and the mode number that picks each block size is in the packet's first byte. `WebmDemuxer` already reads that byte while it scans each block's header, and now records it as the new `Track::vorbis_packet_heads`, so a Vorbis track's packet intervals come from its index, exactly as `to_encoded_audio_samples` gives them, without reading any packet. The new `TrackSampleLoader::vorbis_packet_provider` builds the non-blocking provider that on-demand `PlaybackController` playback uses, `TrackAudioPacketProvider` now accepts Vorbis tracks as well as AAC ones, and the track's `CodecDelay` and `DiscardPadding` trimming applies as before. So a WebM with Vorbis audio now plays in the browser's `OnDemandPlayback`, which decodes Vorbis through `WebCodecs` where the browser supports it and the software Vorbis decoder otherwise, and in the native `OnDemandPlayer`, through the software Vorbis decoder. `Track` has a new public field, so code that builds one with a struct literal has to set `vorbis_packet_heads`, which is empty for any track but a WebM Vorbis one.
- Native Rust code can now play a large MP4 or WebM on demand in one call (issues #689 and #685). `OnDemandPlayer::open(path, OnDemandOptions { video_budget_bytes, audio_budget_bytes, audio_track, max_cached_frames })` reads only the container's header and index, chooses the video decoder and the AAC or Opus audio decoder from the tracks as the browser's `OnDemandPlayback` does, and plays on the default audio device; `OnDemandPlayer::from_source` takes any `ByteSource`, and `OnDemandPlayer::with_output` any audio output. `play`, `pause`, `seek`, `present` and `current_frame` load what they need themselves, so the caller never handles `WouldBlock` or calls `prefetch`; an async caller whose source suspends can still `prefetch` ahead. `select_audio_track` and `select_audio_language` switch audio tracks mid-playback at the same frame and play state, releasing the old track's loaded packets, so only the selected track counts against the audio budget. The budgets cover compressed data only: decoded pictures are held apart, up to `max_cached_frames`. `Track` gains a `language` field with the track's ISO 639-2 code from its `mdhd` box (`None` for WebM tracks), so code that builds a `Track` literal must now set it. `zvidlib::io::FileSource` reads a local file in place, and `PlaybackController::replace_audio` swaps a controller's audio source and output while keeping its position. A new `on_demand_player` example plays the bundled AV1 sample this way.
- `OnDemandPlayback` now plays MP4s whose audio is Opus, and MP4s with no audio track (issue #681). An Opus track opens without reading its packets: each packet's interval comes from the sample table and the last packet's from its own first bytes, and each packet is checked against its interval as playback reaches it, so a file whose table disagrees is refused with `MALFORMED_MEDIA` rather than played out of sync. Opus decodes through WebCodecs where the browser supports it and zvidlib's software Opus decoder otherwise. A video-only MP4 plays on the `AudioContext`'s clock when `audioContext` is given, with nothing scheduled on it, and on `performance.now()` otherwise, so `audioContext` is now only required for an input with audio; `play`, `pause`, `seek` and `present` behave as they do with audio. The new `hasAudio` getter says whether the input has an audio track, and `sampleRate` is `0` when it does not. `Mp4SampleLoader::opus_packet_provider` builds the Opus provider for Rust callers.
- **Breaking:** the track index every demuxer produces is no longer named after MP4 (issue #684). `WebmDemuxer` builds the same index `Mp4Demuxer` does, so the types that hold it and the on-demand readers built on it now have container-neutral names and live in the new `zvidlib-container::track` module (re-exported as `zvidlib::track`), which both demuxers depend on: `Mp4Track` is now `Track`, `Mp4Sample` is now `TrackSample`, `Mp4SampleProvider` is now `TrackSampleProvider`, `Mp4AudioPacketProvider` is now `TrackAudioPacketProvider`, `Mp4SampleLoader` is now `TrackSampleLoader`, and `IndexedPresentationTimeline::from_mp4_track` is now `from_track`. `Track`, `TrackSample` and `EditMapping` are no longer reachable through `mp4_demux`; the crate-root re-exports are unchanged apart from the new names. There are no deprecated aliases for the old names, and behavior is unchanged. `Mp4Demuxer`, `Mp4DemuxerOptions`, `Mp4Muxer`, `Mp4TrackConfig` and `Mp4TrackFormat`, which really are MP4-specific, keep their names.
- `OnDemandPlayback` now plays MP4s whose audio is Opus, and MP4s with no audio track (issue #681). An Opus track opens without reading its packets: each packet's interval comes from the sample table and the last packet's from its own first bytes, and each packet is checked against its interval as playback reaches it, so a file whose table disagrees is refused with `MALFORMED_MEDIA` rather than played out of sync. Opus decodes through WebCodecs where the browser supports it and zvidlib's software Opus decoder otherwise. A video-only MP4 plays on the `AudioContext`'s clock when `audioContext` is given, with nothing scheduled on it, and on `performance.now()` otherwise, so `audioContext` is now only required for an input with audio; `play`, `pause`, `seek` and `present` behave as they do with audio. The new `hasAudio` getter says whether the input has an audio track, and `sampleRate` is `0` when it does not. `TrackSampleLoader::opus_packet_provider` builds the Opus provider for Rust callers.
- A web page can now play and seek a remote MP4 or WebM without downloading it (issues #677 and #685). The new JavaScript `OnDemandPlayback` class opens a URL, which it reads with HTTP range requests, a `Blob` or `File`, or any object with a `size` and an async `read(offset, length)`, and detects the container from its leading bytes. It reads only the container's header and index up front, a WebM's block headers coalesced into a few page-sized requests, then only the compressed samples playback reaches, into caches bounded by `videoBudgetBytes` and `audioBudgetBytes`. It plays through a Web Audio `AudioContext`, whose clock times it, and exposes `play`, `pause`, `seek`, `present`, `currentFrame` and an async `prefetch`. None of these waits on the network: a call that needs a sample not loaded yet throws an error with the code `WOULD_BLOCK`, and `prefetch()` loads it. Video decodes through WebCodecs when the browser supports the track, which is usually in hardware, so ordinary content such as 1080p HEVC plays in real time, and on zvidlib's software decoders otherwise; the `videoDecoder` getter reports `"webcodecs"` or `"software"` (issue #680). Decoding never holds a call up either: a frame not decoded yet throws `WOULD_BLOCK`, and `prefetch()` decodes it along with the eight frames after it, held as RGBA copies so they keep none of the decoder's output buffers open. AAC audio decodes through WebCodecs; other audio codecs are not supported yet.
- `TrackSampleLoader::aac_packet_provider` builds an AAC track's `PrefetchedAudioPacketProvider` from the track's index alone, so non-blocking AAC playback no longer needs the caller to work out each packet's decoded interval, or to read every packet with `Track::to_encoded_audio_samples` just to get them (issue #676). Its intervals are the ones `TrackAudioPacketProvider` and `to_encoded_audio_samples` give the same track. It rejects Opus and Vorbis tracks, which keep using `TrackSampleLoader::audio_packet_provider` with intervals the caller supplies.
- On-demand playback no longer needs a byte source that answers immediately, so it can stream from one that waits on the network, such as a browser `fetch` or HTTP range requests, without blocking the browser's main thread (issue #672). A new `TrackSampleLoader` loads a track's compressed samples asynchronously into a cache with a fixed byte budget, and hands out a `PrefetchedSampleProvider` and `PrefetchedAudioPacketProvider` that answer `ExactFrameReader` and `AudioSampleReader` from that cache alone. A sample that is not loaded yet is reported as `ErrorKind::WouldBlock` instead of blocking, and asking again once it is loaded carries on from that sample instead of decoding again from the random-access point. `ExactFrameReader::decode_positions_for` and `AudioSampleReader::packets_for_range` name the samples a request will read, so they can be loaded in one batch before it is made, and adjacent samples, or samples separated only by a few kilobytes such as a WebM's block headers, are fetched with a single read. `PlaybackController` plays and seeks through the new `OnDemandVideoSource` and `OnDemandAudioSource`: `present`, `play` and `current_frame` report `WouldBlock` without losing their place, `seek` never does, and the new `PlaybackController::prefetch` loads what the current frame and audio window need, plus a readahead. A walk through a group of pictures longer than the budget is loaded in budget-sized pieces as the decode reaches them.
- `zvidlib-container` adds `TrackAudioPacketProvider`, an on-demand `AudioPacketProvider` for AAC tracks: built from a `Track` and any `ByteSource`, it builds its packet index from the track's sample table without reading any packet, and reads each packet's bytes only when `AudioSampleReader::from_provider` decodes it, so an AAC track can play within a bounded memory budget like a video track can through `TrackSampleProvider` (issue #671). Opus and Vorbis tracks are not supported by it, since a packet's decoded length in either codec depends on packet bytes rather than the track index, and keep using `Track::to_encoded_audio_samples`.
- `ExactFrameReader` and `AudioSampleReader` can now decode from a `SampleProvider` or `AudioPacketProvider` that fetches compressed bytes on demand, instead of owning every sample of a track up front (issue #669). Both readers' existing `Vec`-based constructors are unchanged and behave exactly as before; a new `from_provider` constructor on each accepts the trait instead. `zvidlib-container` adds `TrackSampleProvider`, which reads an MP4 or WebM video track's samples through its `Track` index and any `ByteSource`, holding only the index at construction, and `zvidlib-core::io` adds `CachingByteSource`, a bounded LRU byte cache for wrapping a plain source such as a file. Together they let a long or high-bitrate track open and play within a fixed memory budget instead of needing `Limits::max_allocation_bytes` to cover the whole track. `TrackSampleProvider` currently covers video only: an on-demand audio packet provider is tracked by a follow-up issue, since an Opus or Vorbis packet's decoded range depends on its own compressed bytes rather than the track's index alone, and a non-blocking (browser) path for either provider is tracked by another.
- Links to the project website now show a rich preview image when shared on social sites, chat apps and link unfurlers (issue #665). `site/index.html` had only `og:title` and `og:description`; it now carries the full set of Open Graph and Twitter `summary_large_image` card tags, with absolute URLs, pointing at a new 1200x630 preview image that recreates the hero's headline, gradient, `scrub.js` code window and branding. `site/assets/generate_og_image.py` renders that PNG from the hero's own colors and copy, so it can be regenerated when the hero changes.
- The project website's scrub demo Play/Pause button no longer changes width when its label switches, so the other controls in the row (the next-frame button, the timeline slider, and so on) no longer shift every time playback starts or stops (issue #666).
- The browser `MediaOutput` can now write H.264 video into MP4 (issue #717). Set `CreateOptions.videoCodec = "h264"`, and check `videoEncodeSupport(hardware, "h264")` first. Frames encode through the browser's `WebCodecs` `VideoEncoder` at the highest profile it offers (High, Main or Constrained Baseline) and at a level picked from the output size and frame rate. The track is written as `avc1` with the encoder's `avcC`, so the file plays in browsers, QuickTime and FFmpeg. A browser that cannot encode H.264 rejects the first `put` with `UNSUPPORTED`, and a WebM output refuses `"h264"`, because WebM cannot carry H.264. `CodecProfile` gains `H264Baseline`, `H264Main` and `H264High`.

## 0.5.0 - 2026-10-08

- **Breaking:** spell everything in American English, including public names (issue #657). The repository mixed British and American spellings; it now uses American spellings throughout, and `AGENTS.md` gives the rule. This renames these public items, with no deprecated aliases for the old names:
  - `zvidlib-core`: `ErrorKind::Cancelled` is now `ErrorKind::Canceled`, `CancellationToken::is_cancelled` is now `is_canceled`, and `Vp9CodecConfig::colour_primaries` is now `color_primaries`. In JavaScript, the error code for a canceled operation is now `"CANCELED"` instead of `"CANCELLED"`.
  - `zvidlib-hevc-syntax`: `vui::ColourDescription` is now `ColorDescription` (its `colour_primaries` field is now `color_primaries`), `VideoSignalType::colour_description` is now `color_description`, `sei::MasteringDisplayColourVolume` (the struct and the `SeiPayload` variant) is now `MasteringDisplayColorVolume`, `SeqParameterSet::separate_colour_plane_flag` is now `separate_color_plane_flag`, `PpsSccExtension::residual_adaptive_colour_transform_enabled_flag` is now `residual_adaptive_color_transform_enabled_flag`, and `SliceSegmentHeader::colour_plane_id` is now `color_plane_id`. These HEVC syntax elements keep their specification meaning; only the spelling changed.
  - `zvidlib-hevc`: `engine::Neighbour` is now `Neighbor`, `engine::motion::NeighbourPu` and `SpatialMergeNeighbours` are now `NeighborPu` and `SpatialMergeNeighbors`, `SaoBoundaries::ctb_neighbourhood_unconstrained` is now `ctb_neighborhood_unconstrained`, and the `residual_adaptive_colour_transform_enabled_flag` fields of `SliceDataParams` and `TransformUnitParams` are now `residual_adaptive_color_transform_enabled_flag`.
  Error and log messages change spelling too (for example, `codec operation canceled`), and the wording of earlier entries in this changelog was updated to match.
- Fix VP9 WebM files that zvidlib writes failing to play in Chrome when the stream is full range, as the browser's `WebCodecs` encoder produces from canvas frames (issue #655). `WebmMuxer` wrote no `Color` element, and Chrome takes a WebM VP9 track's color space from it rather than from the bitstream, so a `<video>` showed the first frame and then stopped with a decode error. A VP9 track now carries the range, primaries, transfer characteristics and matrix coefficients its `vpcC` declares, and `WebmDemuxer` reads them back into the track's `vpcC`. The project website's "Record a canvas" demo now plays its VP9 WebM recordings.
- The website's scrub demo resumes playback and synchronized audio from the selected frame after a timeline drag when it was already playing (issue #661). Paused scrubs stay paused, keyboard seeks continue playback immediately, and the mute setting is preserved.
- The project website's frame-exact scrubbing demo has a mute button that turns the clip's soundtrack down and back up without stopping or restarting playback (issue #659). When a clip has no audio track, or the browser has no Web Audio or cannot decode the track, the video still plays and the button is disabled with the reason. The README and the website now name audio alongside video in their headlines: decoding, encoding and muxing AAC, Opus and Vorbis, and exact sample-range reads.
- Fix browser HEVC output failing with `INTERNAL: browser video track produced no decoder configuration` in browsers that can encode HEVC, such as Chrome on Windows (issue #653). The `WebCodecs` encoder bridge looked for the `hvcC` description in each chunk's `EncodedVideoChunkMetadata` with a checked cast, and a WebIDL dictionary has no constructor to check against, so the cast always failed and the description Chrome supplied was never read. A `MediaOutput` with `videoCodec = "hevc"` now finishes with that `hvcC` and reads back frame-exactly, and the project website's "Record a canvas" demo records HEVC to MP4.
- Fix browser video reads stalling a dozen frames into a track when they decode through `WebCodecs` (issue #651). The browser decoder kept up to `Limits::max_cached_frames` (32) decoded `VideoFrame`s open, and Chrome's `VideoDecoder` stops emitting frames once about ten to fourteen of its output buffers are held, so `video.get(n)` never resolved past frame 10 of an HEVC track or frame 14 of an AV1 one, whether read sequentially or by seeking. It now keeps at most four decoded frames open at or before the one asked for, never evicts the frame a `get()` is waiting for, and keeps the frames the decoder has already run ahead to (up to `Limits::max_cached_frames`) for the reads that follow, so sequential reads and seeks run through a whole track, and reads paced like playback continue one decode session instead of re-decoding from the key frame every other frame (issue #655).
- A new project website at [lsegal.github.io/zvidlib](https://lsegal.github.io/zvidlib/), with a live in-browser demo built on the WebAssembly package: frame-exact scrubbing of a sample clip with seek previews, and recording an animated canvas to MP4 or WebM and reading a frame back from the file (issue #651). The API documentation stays at `/zvidlib/`, and `/api/` now leads there too. The README now opens with what zvidlib does, codec, container and platform support tables, Rust and JavaScript quick starts, and zvid as an application built on it; the per-backend detail it carried moved to an appendix of `ARCHITECTURE.md`.
- A release no longer waits for its crates to reach crates.io before its GitHub release is created (issue #649). **Finalize release** uploaded the crates itself, before creating the GitHub release, so once crates.io's burst of five new crates was spent it waited ten minutes per new crate, and the release, its notes and its `.crate` and `zvidlib-web-vX.Y.Z.tgz` assets did not appear for hours. Crates are now published by a new **Publish crates** workflow, which Finalize release starts on the tag once `cargo package` has verified the crates and the GitHub release is created, and does not wait for. Dispatch Publish crates by hand with a `vX.Y.Z` tag to finish a publish that failed or timed out: it skips crates already on crates.io at that version, a second dispatch for the same tag waits for the first to finish rather than uploading alongside it, and without a `CARGO_REGISTRY_TOKEN` it logs that nothing was published and succeeds.

## 0.4.1 - 2026-10-07

- Make each native codec and direction a Cargo feature, so an application builds only the codecs it uses (issue #635). The `zvidlib` crate depended on every codec crate unconditionally, so a consumer that needed VP9 decoding alone still compiled and linked every encoder and decoder. `av1-decoder`, `av1-encoder`, `vp8-decoder`, `vp8-encoder`, `vp9-decoder`, `vp9-encoder`, `hevc-decoder`, `hevc-encoder`, `opus-decoder`, `opus-encoder`, `vorbis-decoder`, `vorbis-encoder`, `aac-decoder` and `aac-encoder` each build one direction of one codec; `av1`, `vp8`, `vp9`, `hevc`, `opus`, `vorbis` and `aac` build both directions of a codec, and `all` builds every one. A new `hardware` feature builds the NVDEC, Media Foundation and VideoToolbox backends of whichever enabled codecs have one; without it `HardwarePreference::Require` reports `HardwareUnavailable`. The default features are `all` and `hardware`, so a plain `zvidlib` dependency builds exactly what it did and its public API is unchanged; `default-features = false` with, for example, `features = ["vp9-decoder"]` builds the VP9 decoder and nothing else. Three internal crates make that possible: `zvidlib-opus-syntax` and `zvidlib-vorbis-syntax` hold the Opus and Vorbis configuration records the containers read and write, which lived in the codec crates, and `zvidlib-hevc` holds the HEVC engine the encoder shares with the decoder, so the HEVC encoder no longer builds the decoder crate. The `--no-default-features --features web` the browser build documented now turns every codec off; build with `--features web` instead, as the README, the examples and the release workflow now do.
- The README's "Using a release" section no longer names a specific version, so it can no longer fall behind a release (issue #641). Its crates.io dependency takes the latest version from crates.io, the Git-tag dependency and `.crate` archive use an `X.Y.Z` placeholder, and the browser package points to the latest GitHub release's `zvidlib-web-vX.Y.Z.tgz` asset. The release version is written only in `Cargo.toml`, `Cargo.lock` and `CHANGELOG.md`, and `tests/ci_version_lives_in_cargo_toml.rs` fails, naming each file and line, if it appears anywhere else.
- Release from the Actions tab instead of by hand (issue #643). The new **Release** workflow takes a `major`, `minor` or `patch` level, or an explicit `X.Y.Z` version, sets the workspace version and every `=X.Y.Z` pin in `Cargo.toml`, promotes `## Unreleased` in `CHANGELOG.md` to `## X.Y.Z - <date>` under a new empty `## Unreleased`, pushes that commit and the `vX.Y.Z` tag to `main`, and starts **Finalize release** on the tag. Finalize release, which also runs when a `v*` tag is pushed by hand or when it is dispatched with a tag, does what the tag-triggered release workflow did: it checks every package is at the tag's version, packages the crates and the browser package, and publishes the crates to crates.io. The GitHub release now takes its notes from the tag's changelog section rather than generated notes, and a re-run on a release that already exists uploads its assets again instead of failing. Re-running Release for a version already prepared and tagged only starts Finalize release again.
- Publish the crates to crates.io one at a time, paced to crates.io's rate limits, so a release of many new crates no longer fails with `429 Too Many Requests` (issue #637). The release workflow uploaded every crate in one `cargo publish --workspace` call, and crates.io allows an account only five new crates at once and then one every ten minutes, so the `v0.4.0` release failed partway through on every attempt and never created its GitHub release. `.github/scripts/publish_crates.py` now publishes each crate with `cargo publish --package` in dependency order, waits before an upload that crates.io's limits would refuse, and answers a 429 by waiting until the time crates.io names and retrying the same crate. New versions of crates already on crates.io are allowed thirty at once, so a release of the existing crates is not slowed down. Every upload, skipped crate and wait is logged, a wait with the crate it is for and when it ends, and the step may run for up to four hours. A crate already on crates.io at the tag's version is still skipped, so a re-run resumes where the last one stopped.
- CI no longer hangs for hours when an apt mirror stalls (issue #647). Every workflow step that installs Ubuntu packages, such as the `Rust tests (<package>)` jobs' libasound2 and ffmpeg install, now runs `.github/scripts/apt_install.py`, which has apt retry failed downloads and drop silent connections, kills an `apt-get update` or `apt-get install` that runs for more than four minutes, and retries the whole install up to three times, finishing any install it interrupted first and fetching from the runner's next mirror instead of its first. Packages are installed without their recommendations, and the `Rust tests (<package>)` jobs install ffmpeg only for the nine packages whose tests run ffmpeg or ffprobe, rather than downloading its hundred packages for every package. Each of those steps also stops after 15 minutes, so an install that never succeeds fails its job instead of holding the run until the 6-hour job limit.

## 0.4.0 - 2026-10-07

zvidlib is now a Cargo workspace: the root `zvidlib` crate, whose public API is unchanged, re-exports codec, container and shared-core crates that are versioned with it, and every one of them is published to crates.io. It also encodes VP9 natively in software and in hardware, encodes VP8, decodes VP8 and VP9 in software and hardware, adds the Opus and Vorbis audio codecs, reads and writes WebM, and runs SIMD kernels for the VP8, VP9 and Vorbis codecs and for YUV-to-RGBA conversion. Use `zvidlib = "0.4.0"` from crates.io or the `v0.4.0` Git tag for Cargo, and `zvidlib-web-v0.4.0.tgz` for the browser package.

- Shrink the native VP9 encoder's key frames and error-resilient frames by fitting their coefficient probabilities to their own tokens (issue #622). Those frames start from VP9's default coefficient probabilities, and the encoder signaled no updates to them, so on textured content at coarse quantizers a key frame that keeps its detail cost more than twice what its tokens needed. Such a frame now updates in its compressed header every coefficient probability whose update saves more bits than it costs, as libvpx does, and its rate-distortion search runs again with the updated probabilities. A 192x128 key frame of moving textured content that keeps its detail shrinks from 640 to 259 bytes at `base_q_idx` 240 and from 710 to 327 bytes at 230, at the same quality; one that does not shrinks by 3 to 20%. A 48-frame error-resilient pan, as the encoder's lookahead codes it, comes out 2 to 19% smaller at `base_q_idx` 230 to 240 at about the same quality. Key frames and error-resilient frames take about twice as long to encode; other inter frames code with probabilities adapted from the frames before them and are unchanged. The output still decodes exactly through libvpx and FFmpeg's VP9 decoder.
- CI tests each workspace crate on its own instead of sharding one test archive (issue #612). The `Rust tests (N/3)` shards and the Windows and macOS ones are gone: on Linux every package a pull request can affect - the crates it changes and every crate that depends on them, directly or transitively - runs its tests in a `Rust tests (<package>)` job of its own with `cargo nextest run -p <package>`, and the Windows and macOS jobs run the same selection unsplit. The codec- and container-specific integration tests the root package still held moved into their crates, so a change to one codec no longer runs another's: `codec_conformance` is now `hevc_conformance`, `av1_conformance` and `vp9_conformance` in the three decoder crates, `vp8_conformance` is `zvidlib-vp8`'s, and `mp4_cover_art`'s mux and demux checks are `zvidlib-container`'s, with their fixtures. What stays in the root package covers the root package or the repository: the CI guards, `MediaOutput`, `PreviewIndex` and the native AAC decoder. `main` pushes and `workflow_dispatch` still test everything, and `tests/ci_path_filters_are_conservative.rs` fails if a workspace crate is left out of the per-crate matrix. No test asserts anything different, and no crate code changes.
- CI runs every test target of each package it selects instead of a hand-kept list of integration tests (issue #616). Both test archives named each `tests/*.rs` file with its own `--test` argument, and `tests/ci_guard_tests_are_run.rs` failed unless every file was named, so each new test needed an edit to `ci.yml`. The archives now take `--lib --tests --examples` for every selected package and the shards run all of it, so a new test file runs on every host its `#[cfg]` builds it for without a workflow change; the reason each test exists moved from the workflow into the test's own doc comment. The guard now checks that no archive names individual targets and no shard filters what it runs.
- Keep the native VP9 encoder's inter frames from coding several times larger than the key frame at very coarse quantizers (issue #597). Weighed as a single frame, a key frame at `base_q_idx` above about 230 dropped nearly all of its detail, and an inter frame later in the group bought it back at up to three times the key frame's size, so per-frame sizes and the loop filter's measured benefit swung by up to 31% between neighboring quantizers. Key frames, which every later frame predicts from, now trade rate for distortion at a lower lambda than inter frames, much as libvpx codes key frames at a finer quantizer: by a factor that grows steeply with `base_q_idx`, from about 1.1 at 160 to 2 at 230 and 3 at 255. Keeping that detail only pays while the content persists: over a 48-frame pan, which replaces the picture, the sharper key frame left the stream up to 44% larger at equal quality (issue #618). So the encoder now buffers the start of each group, up to 60 frames or the whole group if shorter, and codes it with the key frame weighted and unweighted. It keeps whichever costs less in rate and distortion over those frames, and the weighted key frame only when it costs at least 1% less: with coefficient probabilities fitted to each key frame, a near tie otherwise kept a weighted key frame that left a 48-frame pan 5% larger at equal quality (issue #626). `encode` therefore returns no samples while a group starts, then all the buffered ones together, and `finish` returns any still buffered. On a host with more than one core the two codings run on two threads, so a group's start takes about as long as coding it once (issue #628). Below `base_q_idx` 160, where the weight changes the key frame's lambda by a few percent at most, the group's start is coded unweighted only, which halves the encoder's CPU time at the default quantizer and leaves streams below 160 at most 0.1% larger at equal quality (issue #630). Short groups keep the sharper key frame, with inter frames below half its size, while long pans at `base_q_idx` 235 and 240 code exactly as they did unweighted. Output at `base_q_idx` 100 and below is all but unchanged.
- Publish `zvidlib` and its crates to crates.io on release (issue #610). The release workflow attached every `.crate` to the GitHub release but never uploaded any of them. A `v*` tag now runs `cargo publish --workspace` after the packages are verified, uploading `zvidlib` and every `zvidlib-*` crate except the development-only `zvidlib-bench-support` in dependency order, at the tag's version. Publishing needs a `CARGO_REGISTRY_TOKEN` repository secret: without one the step logs that it skipped publishing and the GitHub release is still created. A crate already on crates.io at that version is left out of the upload, so re-running a release that failed partway resumes where it stopped. crates.io refuses a crate without a license, so the step fails before uploading anything while any published manifest declares neither `license` nor `license-file`, naming those crates.
- Split zvidlib into a Cargo workspace of codec, container and shared-core crates (issue #604). The library was one compilation unit, so a change to any codec rebuilt and retested all of it. It is now `zvidlib` plus twenty published crates under `crates/`, and a development-only benchmark helper: `zvidlib-core` (errors, timeline, media values, I/O, the codec traits and the SIMD override), `zvidlib-color`, `zvidlib-container`, one crate per audio codec and direction (`zvidlib-opus`, `zvidlib-vorbis-decoder`, `zvidlib-vorbis-encoder`, `zvidlib-aac-encoder`), the AV1 crates (`zvidlib-av1-syntax`, `zvidlib-av1`, `zvidlib-av1-decoder`, `zvidlib-av1-encoder`), `zvidlib-vp8`, the VP9 crates (`zvidlib-vp9-syntax`, `zvidlib-vp9-decoder`, `zvidlib-vp9-encoder`), the HEVC crates (`zvidlib-hevc-syntax`, `zvidlib-hevc-decoder`, `zvidlib-hevc-encoder`), the platform hardware backends (`zvidlib-hardware`) and a build-script helper (`zvidlib-build`). `zvidlib` is still the only crate to depend on: its public API is unchanged, every item at the path it had, and the subcrates are published alongside it at the same version. Tests, fixtures and benchmarks moved into the crate they exercise, and CI now builds, tests and compiles the benchmarks of only the packages a pull request can affect - the changed crates and every crate that depends on them - so a change to the VP8 crate no longer builds or runs the HEVC, AV1 or audio codecs' tests. Run one crate's tests or benchmarks with `cargo test -p <crate>` or `cargo bench -p <crate> --bench <target>`, and every package's with `--workspace`; a plain `cargo test` or `cargo bench` at the repository root now covers the root package only.
- CI skips the jobs a pull request's changes cannot affect (issue #600). Neither cargo nor nextest can cache a test result, so every pull request paid for every job. A new `Changed paths` job matches the changed files with `dorny/paths-filter` against what each of `Rust checks`, `WebAssembly checks`, `Rust tests (build)` and its shards, `Native tests (build, ...)` and its shards, and `macOS Swift runtime rpath` reads, and the jobs with nothing to check are skipped rather than failed: a change to native backends alone, such as `src/hevc/nvdec.rs`, no longer runs the WebAssembly checks, and one to the browser modules alone no longer runs the native test matrix. `main` pushes and `workflow_dispatch` still run everything, so the benchmark baseline chain stays complete, and a change to `Cargo.toml`, `Cargo.lock`, `build.rs`, `rust-toolchain.toml`, `.cargo/`, `.config/` or `ci.yml` runs everything too. `tests/ci_path_filters_are_conservative.rs` holds each filter to the files its job reads, including everything a source pulls in through `include_str!`, and each exclusion to the `cfg` that keeps its module out of that job's target. No crate code changes.
- Decode VP8 faster in software: vectorize the subblock intra predictors and the DC-only inverse DCT, and measure the decoder (issue #568). The VP8 reconstruction kernels the encoder shares with the decoder (#584) already covered the inverse transforms, six-tap and bilinear inter prediction, `TM_PRED` and both loop filters; the ten 4x4 subblock intra predictors, which every `B_PRED` macroblock runs sixteen times, still ran scalar. They now run on SSE4.1, AVX2 or NEON, a whole subblock's sixteen bytes at a time, and the decoder adds a row of DC-only blocks, the common case at low rates, in one vector step rather than block by block. Both are bit-exact with the scalar code, which stays the fallback everywhere else, `wasm32` included, and the libvpx test vectors decode to the same MD5s under every instruction set. They form a new `vp8_decode` dispatch site, which `simd::set_override` pins and `simd::active_by_site` reports. `cargo bench --bench vp8_decode` times whole-frame decoding and the stages only the decoder runs, scalar against every available instruction set: a 1280x720 stream decoded 1.65x faster with SSE4.1 and 1.83x faster with AVX2 than with every VP8 kernel pinned to scalar on the machine measured.
- Vectorize the native Vorbis encoder on x86_64 and aarch64 (issue #573). The native Vorbis encoder now runs its forward MDCT, real FFT, noise-mask fits, floor fitting and log spectra on SSE4.1, AVX2 or NEON when the CPU has them, which makes an encode about 1.2-1.3x faster on an x86_64 desktop; tone masking, coupling and residue coding are serial and stay scalar. Packets are byte-identical with SIMD on and off, and still match libvorbis bit for bit. `zvidlib::simd::set_override` reaches the new kernels, `zvidlib::simd::active_by_site` reports them as the `vorbis_encode` site, and `cargo bench --bench vorbis_encode` times whole encodes per instruction set. Other targets, `wasm32` included, run the unchanged scalar code.
- Vectorize the native VP8 encoder and the reconstruction it shares with the VP8 decoder (issue #569). Motion search and mode decision's SAD and SATD, the residual and forward DCT, the forward Walsh-Hadamard transform, quantization, the inverse transforms, six-tap and bilinear inter prediction, `TM_PRED` and the loop filter now run on SSE4.1 or AVX2 on x86_64 and NEON on aarch64, chosen at run time, with the scalar code kept for every other target, `wasm32` included. Output does not change: every instruction set writes byte-identical VP8 bitstreams and decodes byte-identical pictures, which the libvpx test vectors still confirm. On one x86_64 desktop, encoding is 1.5 to 1.7 times as fast. `simd::active_by_site()` reports the two new dispatch sites as `vp8_encode` and `vp8_recon`, `simd::set_override` reaches them like every other site, and `cargo bench --bench vp8_encode` times whole frames and each kernel, scalar against every instruction set the host has.
- Decode VP9 with SSE4.1, AVX2 or NEON kernels (issue #570). The pure-Rust VP9 decoder behind `native_vp9_video_decoder_factory()` now runs its inverse transforms, sub-pixel inter prediction (every interpolation filter, compound averaging, and the vertical pass of scaled references), intra prediction and loop filter through SSE4.1, AVX2 or NEON kernels chosen at run time, and keeps the scalar code on every other target, `wasm32` included. Decoded pictures are unchanged bit for bit: every kernel is held to the scalar code it replaces by tests on every instruction set, and every libvpx VP9 test vector still matches libvpx under SSE4.1 and AVX2. The kernels report as the new `vp9_decode` site of `zvidlib::simd::active_by_site()` and follow `zvidlib::simd::set_override`, and the new `cargo bench --bench vp9_decode` times each stage and the whole decode scalar against SIMD; on an x86_64 host with AVX2 the stages ran 1.1 to 4.5 times as fast as scalar and a whole decode, to YUV, 1.48 times.
- Speed up the native VP9 encoder with SIMD (issue #571). Its forward transforms and quantization, the SAD and squared-error metrics behind motion search and mode decisions, TM intra prediction, 8-tap motion compensation, and `Rgba8`/`Bgra8` to 4:2:0 input conversion now run SSE4.1 or AVX2 kernels on x86_64 and NEON on aarch64, chosen at run time, with the scalar code kept as the fallback everywhere else, including `wasm32`. The kernels are bit-exact with the scalar code, so the encoded bitstream is byte-for-byte unchanged on every host. `zvidlib::simd::set_override` reaches them, and `simd::active_by_site` reports them as the new `vp9_encode` site. A new `cargo bench --bench vp9_encode` target times whole-frame encodes and each kernel, scalar versus SIMD.
- Convert AV1, VP8 and VP9 software-decoded pictures to RGBA with SSE4.1, AVX2 or NEON (issue #574). The shared `convert_to_rgba8` step every one of those pictures passes through computed each pixel in scalar `f64`; it now evaluates the color matrix in fixed point, four or eight pixels at a time on hosts that support it, and recomputes in `f64` only the few pixels that land next to a rounding boundary, so the output is byte-for-byte unchanged for every color range and matrix it supports. `simd::active_by_site` reports the new `yuv_to_rgba` site, and `simd::set_override` pins it like every other.
- Encode VP9 profile 0 (8-bit 4:2:0) and write it to MP4 and WebM (issue #528). The new `native_vp9_video_encoder_factory()` is a dependency-free, pure-Rust encoder for `Codec::Vp9` with `CodecProfile::Vp9Profile0`. It takes `Yuv420p8`, `Rgba8`, `Bgra8` or `Gray8` frames up to 4096 pixels wide and emits key frames and inter frames whose motion vectors are refined to quarter samples, or to eighth samples below quantizer index 200, and predicted through VP9's regular 8-tap filters (issue #554), deblocked by the VP9 loop filter at a level chosen for each frame (issue #553). It splits each 64x64 superblock into blocks down to 8x8 and codes each with a transform from 4x4 up to 32x32, both chosen by rate and distortion, so flat and smooth regions cost few bits (issue #552). Its output decodes pixel for pixel the same through libvpx and FFmpeg's VP9 decoder, and plays in browsers through WebCodecs. Frames adapt their entropy coding probabilities from frame to frame, as the decoder does, so the output follows the content (issue #555). `VideoEncoderConfig::configuration` is empty (quantizer index 80, a key frame every 60 frames), a nonzero `base_q_idx` byte, that byte followed by a big-endian `u16` key frame interval, or those followed by a flags byte whose bit 0 codes every frame error resilient, with VP9's default probabilities, for streams whose frames must decode from their reference picture alone. `Mp4Muxer` writes a `Codec::Vp9` track as a `vp09` sample entry with its `vpcC` box, and `Mp4Demuxer` reads one back. `WebmMuxer` writes it as a `V_VP9` track whose `CodecPrivate` carries the profile, level, bit depth and chroma subsampling, and `WebmDemuxer` reads one back with an equivalent `vpcC`. In the browser, `CreateOptions.videoCodec = "vp9"` encodes through the WebCodecs `VideoEncoder` into an MP4 or WebM output, and `videoEncodeSupport(hardware, "vp9")` reports whether the browser can. The output also decodes frame-accurately through `native_vp9_video_decoder_factory()`.
- Encode VP9 in hardware, with the pure-Rust encoder as the fallback (issue #550). `native_vp9_video_encoder_factory()` previously encoded in software only, and reported `HardwareUnavailable` for `HardwarePreference::Require`. `Prefer` and `Require` now select a hardware Media Foundation VP9 encoder on Windows adapters that have one, such as Intel Quick Sync, and VideoToolbox on Macs that expose a hardware VP9 encoder, for limited-range input at even dimensions (`Rgba8`, `Bgra8` or `Yuv420p8` on Windows, `Rgba8` or `Bgra8` on macOS). The hardware encoder takes the same `configuration` as the software one, rate controlled by quality from `base_q_idx`, except that a configuration with the error-resilient flag always encodes in software. `capability()` reports `Supported { implementation: Hardware }` only when one is usable, `Prefer` falls back to software otherwise, `Require` reports `HardwareUnavailable`, and `Avoid` always encodes in software. The hardware output is muxed as `vp09`/`vpcC` in MP4 and `V_VP9` in WebM exactly like the software output, with a `vpcC` built from its first key frame's color fields, and decodes through `native_vp9_video_decoder_factory()`.
- Decode AAC through the operating system on macOS and Windows instead of Symphonia, and no longer build `symphonia-codec-aac` there (issue #561). `NativeAacDecoder` now runs AudioToolbox's `AudioConverter` on macOS and Media Foundation's AAC decoder MFT on Windows, so on those platforms zvidlib carries no AAC bitstream implementation of its own in either direction. It still takes mono and stereo AAC-LC and returns the same packet-aligned `f32` intervals, so `AacSampleReader`'s priming, padding, edit-list and preroll handling is unchanged; decoded PCM differs from Symphonia's only in decoder rounding. Linux and the other native targets have no platform AAC decoder and keep decoding through Symphonia, unchanged.
- Encode VP8 video into WebM (issue #530). The new `native_vp8_video_encoder_factory()` is a dependency-free, pure-Rust VP8 encoder: it takes limited-range `Rgba8` or `Bgra8` frames of any size up to 16383 pixels a side, top-down or bottom-up, and codes key frames and inter frames predicted from the previous frame, with whole-macroblock and subblock intra prediction, quarter-sample motion search, per-frame token probabilities and the loop filter. It reconstructs with the decoder's own code, so `native_vp8_video_decoder_factory()` and libvpx decode exactly the pictures it predicts from. `VideoEncoderConfig::configuration` is empty for a fixed default quantizer, one byte for a quantizer index from 0 to 127, or four big-endian bytes of target bits a second optionally followed by four of keyframe interval in frames; without an interval a key frame starts every second. There is no hardware VP8 encoder, so `HardwarePreference::Require` reports `HardwareUnavailable`. Encoding runs on the calling thread at about 400 ms a 1080p frame on one desktop core. `WebmMuxer` now writes `Codec::Vp8` tracks as `V_VP8`, with one cue per key frame, so the file seeks in Chrome and ffmpeg; `Mp4Muxer` still refuses VP8. In the browser, `CreateOptions.videoCodec` accepts `"vp8"` on a `"webm"` output and encodes through `WebCodecs` `VideoEncoder`, `videoEncodeSupport(hardware, "vp8")` reports whether the browser can, and an `"mp4"` output rejects `"vp8"` with `UNSUPPORTED`.
- Decode VP9 in hardware, with the pure-Rust decoder as the fallback (issue #545). `native_vp9_video_decoder_factory()` previously decoded VP9 profile 0 in software only, and reported `HardwareUnavailable` for `HardwarePreference::Require`. `Prefer` and `Require` now select NVIDIA NVDEC on 64-bit Windows and Linux, then Media Foundation on Windows adapters that expose the D3D11 VP9 profile 0 decoder with a D3D11-aware VP9 decoder transform installed, such as the one in Microsoft's VP9 Video Extensions, then VideoToolbox on Macs whose media engine decodes VP9. `capability()` reports `Supported { implementation: Hardware }` only when one of them can decode the configured size, `Prefer` falls back to software otherwise, `Require` reports `HardwareUnavailable`, and `Avoid` always decodes in software. Each sample still returns exactly the one frame it shows, through superframes with hidden frames and `show_existing_frame`, and the hardware frames are cropped and converted to RGBA by the software decoder's own code, with the BT.709 or BT.2020 matrix the stream's color space names and BT.601 otherwise, so on NVDEC and Media Foundation they match the software decoder's pixels exactly, and `ExactFrameReader` seeks are exact. The hardware backends decode a stream at its configured size only.
- Add the Opus and Vorbis audio codecs, decode and encode (issue #524). `Codec::Opus`, `Codec::Vorbis`, `CodecProfile::Opus` and `CodecProfile::Vorbis` are new; both enums are `#[non_exhaustive]`, so the variants are not a breaking change.
  - **Opus in MP4:** `Mp4Demuxer` reads `Opus` sample entries, `Mp4Track::opus_config` parses their `dOps` box into an `OpusHead`, and `Mp4Muxer` writes them, with the encoder's pre-skip and end padding in the edit list. `to_encoded_audio_samples` and `audio_timing` now take Opus tracks as well as AAC: packet lengths come from each packet's own table of contents, because FFmpeg and other muxers shorten the last sample's duration to trim the end, so FFmpeg's Opus MP4s read back with exactly the encoded length. `OpusHead` also reads and writes the RFC 7845 `OpusHead` header that Matroska and WebM `CodecPrivate` carry.
  - **Opus decode and encode:** `NativeOpusDecoder` and `native_opus_audio_encoder_factory()` run `opus-pure`, a pure-Rust port of libopus, on every target including `wasm32`. The decoder passes all twelve RFC 8251 conformance vectors under `opus_compare` in stereo and in mono, and decodes libopus-encoded CELT, hybrid and SILK fixtures to within two 16-bit steps of libopus's own output. The encoder takes 48 kHz mono or stereo, the rate Opus decodes at, with an optional target bit rate. Its delay becomes the pre-skip and the drained priming, so an impulse decodes at the sample it was encoded at and a track reads back with exactly the input's length.
  - **Vorbis:** `VorbisConfig` parses and writes the three Xiph-laced header packets Matroska and WebM carry as `CodecPrivate`, and reads each packet's decoded length from the setup header's modes. `NativeVorbisDecoder` decodes streams of one to eight channels to within one 16-bit step of libvorbis, short blocks included, with the channels in the Vorbis order (issue #547). It runs Symphonia's Vorbis decoder, vendored with three fixes for surround streams that 0.5.5 decoded wrongly: coupling steps undone in reverse order, residue partition classes kept to their own channel, and format 2 residues deinterleaved into the right channels. Its inverse MDCT, overlap-add, inverse coupling and floor product run on SSE4.1 or AVX2 on x86_64 and NEON on aarch64, bit-identical to the scalar code every other target runs, which makes a whole decode about 1.2x faster with AVX2 (issue #572); `zvidlib::simd::set_override` reaches them, and `zvidlib::simd::active_by_site` reports them as `vorbis_decode`. `native_vorbis_audio_encoder_factory()` runs zvidlib's own port of the libvorbis 1.3.7 encoder, whose packets are bit-identical to libvorbis's. Vorbis has no widely supported MP4 mapping, so `Mp4Muxer` refuses it; WebM carries it.
  - **Opus and Vorbis in WebM:** `WebmDemuxer` now indexes `A_OPUS` and `A_VORBIS` tracks instead of skipping them, and `WebmDemuxer::audio_timing` reads their `CodecDelay` and last `DiscardPadding` as priming and padding, so libopus's WebM reads back with exactly its encoded length. `WebmMuxer` writes Opus and Vorbis tracks with `CodecDelay`, an 80 ms Opus `SeekPreRoll`, and the padding `WebmMuxer::set_audio_gapless` declares as the last block's `DiscardPadding`. FFmpeg decodes zvidlib's Opus WebM to exactly the encoded length. **Behavior change:** a WebM file's Opus and Vorbis tracks now appear in `WebmDemuxer::tracks` rather than `skipped_tracks`, and `WebmDemuxer` gained the `audio_trims` field.
  - **Sample-accurate reads:** `AacDecoder` and `AacSampleReader` are now `AudioDecoder` and `AudioSampleReader`; the old names remain as aliases. The reader accepts a Vorbis stream's first packet, which decodes no samples. It no longer keeps a seek's preroll output for later requests, which a decoder with no earlier state decodes inexactly; a request that reads a range used as preroll now decodes that range again behind its own preroll. Opus reads decode 320 ms ahead of a seek, by when the output matches a continuous decode's to within `f32` rounding for CELT and a few 16-bit steps for SILK. Vorbis reads decode one packet ahead and are bit-identical. Reader errors now say "audio" rather than "AAC".
  - **Browser:** input `AudioStream.getRange(start, end)` resolves to exactly that range of an AAC or Opus track's presentation samples, through `WebCodecs` `AudioDecoder` where the browser supports the track and, for Opus, through zvidlib's own decoder otherwise or when the browser's output does not line up with the track. `sampleCount()` gives the range's end, and `decoderConfig()` gives the track's `WebCodecs` `AudioDecoderConfig`. `CreateOptions.audioCodec` selects AAC-LC (the MP4 default), Opus (the WebM default) or Vorbis (WebM only); an output reads back with exactly the samples that were put. AAC and Opus encode through `WebCodecs`, Opus falls back to zvidlib's own encoder where the browser has no `AudioEncoder`, and Vorbis always uses zvidlib's own encoder. A WebM output now carries an audio track instead of rejecting `audio()`. `audioEncodeSupport(hardware, codec)` takes the codec as an optional second argument. Chrome decodes zvidlib's Opus MP4s with its own media stack. The `native_gl` and web canvas examples play Opus tracks as well as AAC.
  - **Dependencies:** `opus-pure` is new, and `symphonia-core` is now used in browser builds too. The libvorbis port is BSD-3-Clause and the vendored Symphonia Vorbis decoder MPL-2.0, both noted in `THIRD_PARTY_NOTICES.md`.
- Decode VP8 in hardware through Media Foundation on Windows adapters without NVDEC (issue #541). On Windows hosts with no NVIDIA adapter, such as Intel and AMD machines, `native_vp8_video_decoder_factory()` decoded VP8 in software and reported `HardwareUnavailable` for `HardwarePreference::Require`. It now falls back from NVDEC to Media Foundation when the adapter exposes the D3D11 VP8 decoder profile (`D3D11_DECODER_PROFILE_VP8_VLD`) and a D3D11-aware VP8 decoder transform is installed, such as the one in Microsoft's VP9 Video Extensions. `Prefer` and `Require` select it, and `Require` reports `Supported { implementation: Hardware }` only when the transform can actually be created. As with NVDEC, its frames are cropped and converted to RGBA by the software decoder's own code, so the pixels match, hidden frames return no picture, and `ExactFrameReader` seeks are exact. NVIDIA drivers do not expose the VP8 profile, so NVIDIA hosts still use NVDEC, and hosts with neither still decode VP8 in software.
- Decode VP9 profile 0 (8-bit 4:2:0) video, including VP9 in MP4 and WebM (issue #527). `Mp4Demuxer::open` previously rejected `vp09` sample entries with `unsupported MP4 sample entry`; it now reports them as the new `Codec::Vp9`, whose `decoder_config` is the complete `vpcC` box, and `Mp4Muxer` writes a `Codec::Vp9` track with a `vpcC` box as a `vp09` sample entry. `WebmDemuxer::open` now indexes `V_VP9` tracks too, normalizing their optional `CodecPrivate` into the same `vpcC` box, and honors a block's Matroska invisible flag for VP9. The new `native_vp9_video_decoder_factory()` decodes `CodecProfile::Vp9Profile0` to `Rgba8` with a dependency-free implementation of the VP9 decoding process that matches libvpx bit for bit on every profile 0 test vector of libvpx's own test suite, including hidden frames in superframes, `show_existing_frame`, intra-only frames, reference frames of another size, tiles, segmentation and lossless coding. Pictures are converted with the matrix the stream's color space names (BT.709 or BT.2020 when signaled, BT.601 otherwise). `Vp9CodecConfig` reads a `vpcC` box or a WebM `CodecPrivate`, and `derive_codec_string` now returns `vp09.PP.LL.DD` strings with the new `CodecProfile::Vp9Profile0` to `Vp9Profile3` profiles. In the browser build, `VideoStream.get()` and `VideoStream.previews()` decode VP9 tracks through `WebCodecs` where the browser can, and with the software decoder otherwise. Like the other software decoders it decodes on the calling thread and suits thumbnails, previews and seeks rather than real-time playback of large frames. `Codec` and `CodecProfile` are `#[non_exhaustive]`, so the new variants are not a breaking change for code that matches on them.
- Read and write WebM (issue #526). `WebmDemuxer::open` indexes the AV1 video tracks of a WebM or Matroska file into the same `Mp4Track` sample table `Mp4Demuxer` produces, so `ExactFrameReader` returns any frame of an AV1-in-WebM file exactly. It reads unknown-size Segments and Clusters as browser `MediaRecorder` captures write them, SimpleBlocks and BlockGroups, Xiph, EBML and fixed-size lacing, and any `TimestampScale`, and `seek_point` seeks through the file's `Cues` when it has them and its scanned keyframes when it does not. Opus and Vorbis tracks are skipped, and VP8 and VP9 tracks report `Unsupported`. `WebmMuxer` takes the same `Mp4TrackConfig` declarations as `Mp4Muxer` and writes a seekable WebM with a `SeekHead`, `Duration` and one cue per keyframe, which Chrome and Firefox can seek. WebM output is AV1 or VP9 video only, and an AAC or HEVC track is refused with `Unsupported`. `probe_container` detects either container from its leading bytes, `container_capabilities` lists both, and `Container::WebM` is the new variant. In the browser, `MediaInput.open` detects WebM by its EBML signature whatever the file is called and reports it as `input.container`, `new CreateOptions("webm")` makes `MediaOutput.finish()` return a `video/webm` Blob, `supportedContainers()` lists both containers, and a WebM output rejects `audio()`, `setCoverArt()` and `videoCodec = "hevc"` with `UNSUPPORTED`. `Container` is `#[non_exhaustive]`, so the new variant is not a breaking change for code that matches on it.
- Decode VP8 in hardware with NVIDIA NVDEC (issue #538). `native_vp8_video_decoder_factory()` previously reported `HardwareUnavailable` for `HardwarePreference::Require`. It now selects NVDEC on 64-bit Windows and Linux hosts with an NVIDIA adapter that decodes VP8, under both `Prefer` and `Require`, and reports `Supported { implementation: Hardware }` only when NVDEC can actually decode the configured size. `Prefer` falls back to the pure-Rust decoder where NVDEC is unavailable, `Require` still reports `HardwareUnavailable` there, and `Avoid` always decodes in software. NVDEC's frames are cropped and converted to RGBA by the same code as the software decoder's, so both return the same pixels for every frame of libvpx's `vp80-00-comprehensive` vectors, including odd frame sizes. Hidden frames, including hidden alternate references, still return no picture, and `ExactFrameReader` seeks are exact with either backend. VideoToolbox has no VP8 decoder, so macOS decodes VP8 in software.
- Decode VP8 video (issue #529). `native_vp8_video_decoder_factory()` is a dependency-free, pure-Rust implementation of the RFC 6386 decoding process for every VP8 bitstream version, including segmentation, both loop filters, split motion vectors, golden and alternate reference frames, and hidden frames, and outputs `Rgba8`. Every shown frame of libvpx's `vp80-00-comprehensive` test vectors matches libvpx's own decode, and `ExactFrameReader` returns any frame exactly however it is reached, including after a hidden key or alternate-reference frame. Each sample holds one VP8 frame, and a hidden frame's sample returns no picture. The new `Codec::Vp8` and `CodecProfile::Vp8` variants identify the codec, and `derive_codec_string` returns `vp8` for the browser's WebCodecs decoder, which the browser build falls back from to this decoder. `WebmDemuxer` indexes `V_VP8` tracks, so a WebM file's VP8 video opens natively and in the browser. A hidden frame stored as a WebM block of its own, as libvpx stores an alternate reference, or a block with the Matroska invisible flag is a decode-only sample: it is decoded on the way to the frames after it but is not a presentation frame, so frame counts and presentation indices match what a player shows (issue #537). `Mp4Track::presentation_order` does not list such a sample, and `to_encoded_video_samples` gives it an identity past the last presentation frame. `PreviewIndex::with_frame_count` builds a preview index over such a track's presentation frames only (issue #543), while `PreviewIndex::new` still counts every sample as a frame. `Codec` and `CodecProfile` are `#[non_exhaustive]`, so the new variants are not breaking changes.
- Pass H.264 (AVC) video through MP4 files (issue #521). `Mp4Demuxer::open` previously rejected any file whose video sample entry was `avc1` or `avc3` with `unsupported MP4 sample entry`, and `Mp4Muxer` had no way to write one, so an H.264 MP4 from a browser encoder could not be remuxed through zvidlib. The new `Codec::H264` variant is reported for `avc1` and `avc3` tracks, whose `decoder_config` is the complete `avcC` box, and `Mp4Muxer` writes a `Codec::H264` video track with an `avcC` `decoder_config` as an `avc1` sample entry. This is passthrough only: no encoder or decoder factory accepts H.264, and they report `UnsupportedCodec` for it, while `derive_codec_string` and the browser decoder return an `Unsupported` error. `Codec` is `#[non_exhaustive]`, so the new variant is not a breaking change for code that matches on it.

## 0.3.0 - 2026-09-28

zvidlib now writes cover art into MP4 files, so Windows Explorer, Finder and most players show a thumbnail for an HEVC or AV1 recording without a decoder for it. It also decodes HEVC Main 10 in software, natively and in the browser's software fallback, and the browser build falls back to software decoding when WebCodecs cannot decode a track. Use the `v0.3.0` Git tag for Cargo and `zvidlib-web-v0.3.0.tgz` for the browser package.

- **Cover art API:** `Mp4Muxer::set_cover_art` and `MediaOutput::set_cover_art` write a caller-encoded JPEG or PNG `CoverArt` as `moov/udta/meta/ilst/covr`, and `Mp4Demuxer::cover_art` reads it back. In the browser, `MediaOutput.setCoverArt(bytes, mimeType)` does the same.
- **Behavior change:** `MediaOutput` now generates a cover by default from video frame 4, shrunk to at most 512 pixels on its longest edge and stored as a PNG. Choose another frame with `OutputOptions::cover_source = CoverSource::Frame(n)` (`CreateOptions.coverFrame` in the browser), or turn generation off with `CoverSource::None` (`coverFrame: null`). A cover passed to `set_cover_art` always takes precedence.
- **Output bytes change:** `MediaOutput` files written with default options now contain a `covr` box, so they differ from the bytes 0.2.0 wrote for the same input. With `CoverSource::None` and no explicit cover, `MediaOutput` output is unchanged from 0.2.0, and `Mp4Muxer` output without cover art is unchanged in every case.
- **API change:** `OutputOptions` gained the `cover_source` field, so code that builds it with a struct literal must add `..OutputOptions::default()` or set the field.

- **Behavior change:** `MediaOutput` now gives every MP4 a cover-art thumbnail by default, generated from video frame 4 (issue #510). Frame 0 is often black or mid fade-in, so the default skips a few frames. The frame is shrunk to at most 512 pixels on its longest edge as it is written and stored as a PNG in `covr` at `finish`, so Windows Explorer, Finder and most players show a thumbnail without an HEVC or AV1 decoder, and the caller no longer needs its own frame capture or image encoder. `OutputOptions::cover_source` selects another frame with `CoverSource::Frame(n)` or turns the cover off with `CoverSource::None`. A stream shorter than the chosen frame uses its last frame, and a stream with no CPU video frames gets no cover. A cover set with `set_cover_art` still takes precedence. `CoverArt::from_video_frame` makes the same thumbnail from any frame. In the browser, `MediaOutput.finish()` does the same unless `setCoverArt()` was called, and `CreateOptions.coverFrame` takes an index or `null`. `Mp4Muxer` output is unchanged. `OutputOptions` gained a field, so code that builds it without `..OutputOptions::default()` must set `cover_source`.
- Decode color AV1 in the native software decoder (issue #509). `native_av1_video_decoder_factory()` previously accepted only 8-bit monochrome Main-profile `av1C` configurations and rejected ordinary color AV1, including the bundled `examples/media/BigBuckBunny.av1.mp4`, with `native AV1 decoder requires an 8-bit monochrome Main-profile av1C configuration`, so the browser build's software fallback could not show color AV1 where WebCodecs has no AV1 decoder. It now decodes 8-bit 4:2:0 and monochrome AV1 Main streams to `Rgba8` with a complete, dependency-free implementation of the AV1 decoding process: every intra and inter prediction tool (including palette, intra block copy, chroma-from-luma, OBMC, warped motion, wedge, difference-weighted and inter-intra compound prediction), CDF adaptation, tiles, segmentation, quantizer matrices, and the deblocking, CDEF, super-resolution, loop restoration and film grain stages. Every frame of the bundled sample matches an independent FFmpeg/libdav1d decode exactly. Color frames are converted with the matrix the sequence header signals, falling back to BT.601. 10- and 12-bit streams and non-Main profiles are still refused with `UNSUPPORTED`. Like the HEVC fallback, decoding runs on the calling thread and suits thumbnails, previews and seeks rather than real-time playback.
- Decode HEVC Main 10 in the software decoder (issue #508). `native_hevc_video_decoder_factory()` now accepts `CodecProfile::HevcMain10` configurations whose `hvcC` and SPS carry 8- to 10-bit 4:2:0 samples, and decodes them in software to `Rgba8`. The 10-bit samples are kept through the RGBA conversion rather than rounded to 8 bits first. The accelerated backends remain 8-bit Main only, so a Main 10 track decodes in software under `HardwarePreference::Prefer` and reports `HardwareUnavailable` under `Require`. In the browser build, the software fallback now opens a track with the profile its `hvcC` names, so `VideoStream.get()` and `VideoStream.previews()` return frames for HEVC Main 10 recordings in browsers whose WebCodecs cannot decode HEVC. A `CodecProfile::HevcMain` configuration still refuses a 10-bit track.
- Add cover art to MP4 output (issue #502). `Mp4Muxer::set_cover_art` and `MediaOutput::set_cover_art` take a caller-encoded JPEG or PNG `CoverArt` and write it as iTunes-style `moov/udta/meta/ilst/covr` metadata, which Windows Explorer, Finder and most players show as the file's thumbnail without an HEVC or AV1 decoder. The cover can be set any time before `finish`, so a recorder can pick a frame after capture. In the browser, `MediaOutput.setCoverArt(bytes, mimeType)` does the same for `image/jpeg` and `image/png`. `Mp4Demuxer::cover_art` reads the picture back. Output without cover art is byte-identical to earlier releases.
- Fix software HEVC decoding of open-GOP streams failing with `inter prediction is not reconstructed by the intra path` when a frame was requested past a CRA key frame (issue #506). x265 and most encoders code a CRA's leading pictures after it in decode order while presenting them before it, and they reference the group of pictures before the CRA. `ExactFrameReader` started a decode at the CRA for those leading pictures, and a decode started at a CRA tried to reconstruct them, so every frame from the second group of pictures on failed from a fresh reader or after a backward seek. The reader now starts a leading picture's decode from the key frame before, and the decoder discards a CRA's leading pictures when decoding starts at that CRA, as the HEVC specification requires. The browser build's software fallback and its WebCodecs path pick key frames the same way.
- Fall back to zvidlib's software decoder in the browser build when WebCodecs cannot decode a video track (issue #504). `VideoStream.get()` and `VideoStream.previews()` previously rejected with `UNSUPPORTED` whenever `VideoDecoder.isConfigSupported()` said no, which is the common case for HEVC in Chrome, Edge and WebView2, so those browsers could not show a single frame of an HEVC recording. They now decode HEVC Main tracks, and the lossless monochrome AV1 Main tracks the native AV1 decoder covers, with the same pure-Rust decoders native builds use, and the pixels match a native software decode exactly. WebCodecs is still used whenever the browser supports the track. The fallback decodes on the calling thread and is sized for thumbnails, previews and single-frame seeks rather than real-time playback. A track neither can decode, such as color AV1, still rejects with `UNSUPPORTED`, and the message now says why the software decoder refused it.
- Fix `ExactFrameReader::get()` failing with `decoder did not produce the requested presentation frame` when asked for a frame before the random-access point its open decode session started from (issue #504). On a track with several random-access points, requesting a later frame and then an earlier one walked onwards from the later one instead of restarting the decode, so a thumbnail or scrub that moved backwards across a key frame could fail. It now resets the decoder and decodes from the earlier random-access point.
- Fix `VideoStream.get()` failing with `decoder did not output the requested frame` in browsers that decode the track through WebCodecs when asked for a frame before the random-access point its open decode session started from (issue #507). Requesting a frame after a later key frame and then an earlier frame, as a timeline scrub that moves backwards across a key frame does, walked onwards from the later frame instead of restarting the decode. It now resets the WebCodecs decoder and decodes from the earlier random-access point, as `ExactFrameReader` already does.

## 0.2.0 - 2026-09-25

zvidlib now encodes HEVC Main in hardware on macOS and Windows and AAC-LC on Windows as well as macOS, so a native application can record 1080p30 HEVC with AAC audio in real time through zvidlib alone. Use the `v0.2.0` Git tag for Cargo and `zvidlib-web-v0.2.0.tgz` for the browser package.

- **Behavior change:** `native_hevc_video_encoder_factory()` now honors `HardwarePreference` for target-bitrate configurations. `Prefer` selects the platform's hardware HEVC encoder where one exists and falls back to software otherwise. `Require` selects hardware or reports `HardwareUnavailable`. `Avoid`, lossless and fixed-QP requests stay on the pure-Rust encoder. In 0.1.1, `Prefer` always meant the pure-Rust encoder, at seconds per 1080p frame. The README lists every native encoder by operating system and whether it is hardware, a platform codec, or software.
- **Platform capability change:** `native_aac_audio_encoder_factory()` now reports `Supported` on Windows as well as macOS.

- Add hardware HEVC Main encoding on macOS through VideoToolbox (issue #486). `native_hevc_video_encoder_factory()` now routes `HardwarePreference::Prefer` and `Require` target-bitrate configurations on macOS to a `VTCompressionSession` created with hardware required. `Prefer` falls back to the native encoder where the host has no hardware encoder, and `Require` reports `HardwareUnavailable`; `capability()` and `VideoEncoder::implementation()` report `CodecImplementation::Hardware`, and `backend_name()` reports `VideoToolbox HEVC`. The encoder runs HEVC Main in real-time mode at a constant frame rate with the requested bitrate and keyframe interval and no B-frames. It takes limited-range `Rgba8` or `Bgra8` frames at even dimensions, top-down or bottom-up, and VideoToolbox converts them to YCbCr on the media engine, so no CPU color conversion runs. It emits length-prefixed samples with the encoder's sync flags and an `hvcC` built from the parameter sets VideoToolbox chose, which `Mp4Muxer` and zvidlib's decoder read. `finish()` drains the encoder, and dropping it unfinished cancels. A frame VideoToolbox drops to keep up is covered by lengthening the sample before it, so decode timestamps stay contiguous. VideoToolbox converts with the BT.601 matrix zvidlib's decoders convert back with. On a `macos-latest` runner, 1080p encodes at about 170 fps, over five times real time.
- Add a Windows Media Foundation backend for AAC-LC to `native_aac_audio_encoder_factory()` (issue #488). On Windows the factory now reports `Supported` instead of `HardwareUnavailable` and encodes 44.1 or 48 kHz mono or stereo audio through Microsoft's AAC encoder MFT, emitting raw AAC access units and a matching `esds`/`AudioSpecificConfig` for `Mp4Muxer`. Both backends now accept a target bit rate as four big-endian bytes of bits a second in `AudioEncoderConfig::configuration`, rounded to the nearest rate the platform encoder offers.
- Fix the macOS AudioToolbox AAC encoder's gapless metadata (issue #488). `finish()` padded the input with silence instead of ending the stream, so the padding it reported did not match the packets it emitted and muxed tracks were trimmed at the wrong place. It now signals end of stream and measures padding from the emitted packets, so an impulse at one second decodes within 16 samples of where it was encoded after an MP4 round trip on both macOS and Windows, and callers never compute padding themselves.
- Add hardware HEVC Main encoding on Windows through Media Foundation (issue #487). `native_hevc_video_encoder_factory()` now routes `HardwarePreference::Prefer` and `Require` target-bitrate configurations to the GPU vendor's hardware encoder (NVENC, Quick Sync, or AMF). `Prefer` falls back to Microsoft's software HEVC encoder and then to the native one, while `Require` reports `HardwareUnavailable`; `Avoid` is unchanged. The encoder runs at a constant frame rate with the requested bitrate and keyframe interval, no B-frames and low latency, takes limited-range `Rgba8`, `Bgra8` or `Yuv420p8` frames (RGB is converted on the GPU where the encoder accepts it), and emits length-prefixed samples with an `hvcC` that `Mp4Muxer`, zvidlib's decoder and ffmpeg all read. A target-bitrate configuration may now append four big-endian bytes giving the keyframe interval in frames. `finish()` drains the encoder, dropping a pending `encode()` or `finish()` cancels the stream, and a lost GPU device is reported as `ErrorKind::Graphics`. The new `VideoEncoder::implementation()` and `VideoEncoder::backend_name()` report which encoder was created. On an RTX 4080, 1080p RGBA encodes at about 140 fps, 4.7x real time.

## 0.1.1 - 2026-09-22

- Use 0.1.1 for the first published release. The earlier 0.1.0 tag did not produce a GitHub
  Release because registry publication checks failed.
- Prepare the first consumable zvidlib release, versioned as 0.1.1 (issue #483). Native Cargo
  consumers can use the `v0.1.1` Git tag and browser consumers can install the paired
  `zvidlib-web-v0.1.1.tgz` GitHub Release asset; the README documents both coordinates and
  the pre-1.0 compatibility policy.

- Add runnable native and browser MP4 encoding examples (issue #467). `cargo run --example
  native_encode --features native -- output.mp4` produces a one-second AV1 MP4 without an external
  encoder; `examples/web_encode/` builds a WebCodecs page that encodes the same length animated
  video and includes synchronized AAC-LC audio whenever the browser supplies that encoder.

- Accept `Bgra8` and `Yuv420p8` input frames in the browser `WebCodecs` export bridge, in addition to `Rgba8` (issue #476, a sub-issue of #473). `WasmVideoStream.put()` previously copied out only the input `VideoFrame`'s first plane and always encoded it as RGBA, so a caller with BGRA or planar YUV source data had to convert it to RGBA itself before every `put()` call. `WebVideoEncodeSession::encode` now takes the whole `VideoFrame` and maps its pixel format to the matching `WebCodecs` `VideoPixelFormat`; a `Yuv420p8` frame's three planes are packed into one buffer with an explicit `PlaneLayout` describing each plane's offset and stride, since `VideoFrameBufferInit` otherwise assumes a single tightly-packed plane. `VideoFrame.bgra8()` and `VideoFrame.yuv420p8()` join `VideoFrame.rgba()` as browser-facing constructors. `Rgb8` and `Gray8` remain unsupported by this bridge, since `WebCodecs` has no matching pixel format for them.

  `wasm-pack test --headless --chrome` gained `put_encodes_yuv420p8_through_webcodecs_into_a_playable_mp4`, following `put_encodes_through_webcodecs_into_a_playable_mp4`'s pattern of encoding a few frames and parsing the result back with `Mp4Demuxer`.

- Add a browser `WebCodecs` `AudioEncoder` bridge, so `WasmAudioStream.put()` on an output track produces real encoded AAC-LC audio instead of unconditionally returning `Unsupported` (issue #474, split out of #473). `WasmMediaOutput` can now mux a synchronized audio+video MP4 entirely from browser input, with no other muxer involved.

  **This follows the same deferred-decoder-config approach `WebVideoEncodeSession` established for video, but for a different reason.** AV1's decoder configuration only becomes knowable once the encoder emits its first chunk; AAC's `esds`/`AudioSpecificConfig` is genuinely out-of-band, but `WebCodecs` still only reports it in the metadata attached to the encoder's first emitted chunk rather than up front. `WebAudioEncodeSession` (`src/web_encoder.rs`) therefore does not implement the portable `AudioEncoder` trait either; `WasmMediaOutput` buffers samples from both the video and audio bridges and defers building the `Mp4Muxer` until `finish()`, now writing up to two tracks (video then audio) into one file.

  **`encode()` does not wait for an output chunk the way the video bridge's does.** `WebVideoEncodeSession::encode()` blocks for exactly one chunk per frame submitted, which works because `WebCodecs` never buffers video input across calls. An `AudioEncoder` is not this simple: it carries encoder look-ahead/priming across several input buffers before its first fixed-size AAC frame comes out (the same priming the native AudioToolbox AAC-LC backend tracked by #469 has to unwind explicitly via `kAudioConverterPropertyPrimeInfo`), so waiting inside `encode()` for a chunk only a *later* call would elicit would deadlock the session against itself. `WebAudioEncodeSession::encode()` instead submits input and returns whatever chunks are already ready (often none); `finish()` awaits `flush()`, which the spec guarantees does not resolve until every submitted buffer's output has been delivered, and only then drains the rest.

  Scope is deliberately narrow, matching the video bridge: AAC-LC output only, interleaved `f32` PCM input only (matching `WasmAudioBuffer`), and a single audio track (track 0 of a `MediaOutput`). Browser callers can check `audioEncodeSupport()` before attempting to encode. Broader codec/pixel-format coverage and additional tracks remain open, tracked by the rest of #473.

  `wasm-pack test --headless --chrome` gained `put_encodes_audio_and_video_through_webcodecs_into_a_synchronized_mp4`, which mirrors `put_encodes_through_webcodecs_into_a_playable_mp4` but encodes both tracks and demuxes the result to confirm a genuine two-track, playable MP4 rather than only a byte count. Because `put()` never yields long enough for `AudioEncoder`'s asynchronous error callback to fire, a browser with no platform AAC encoder behind `WebCodecs` (CI's Linux runner has none, unlike macOS/Windows) only reports that at `finish()`; the test tolerates that specific, checked failure and treats anything else as a real bug.

- Support encoding more than one video track through `WasmMediaOutput`'s browser `WebCodecs` bridge (issue #477, split out of #473). Previously only track 0 was wired in `src/wasm_api.rs`; `put()` on any other track index reported `Unsupported`. `WasmMediaOutput.video(index)` now lazily opens a `WebCodecs` encode session for whichever track index is requested, and `finish()` muxes every track that actually encoded a frame into a single MP4. `wasm-pack test --headless --chrome` gained `put_encodes_multiple_video_tracks_into_a_playable_mp4`, which encodes two video tracks and parses the resulting MP4 back with `Mp4Demuxer` to confirm both tracks are present and playable.
- Add a native macOS `AudioEncoder` backed by AudioToolbox's AAC-LC encoder, the first implementation of the trait this crate ships (issue #469). `native_aac_audio_encoder_factory()` follows the `VideoEncoderFactory`/`VideoEncoder` factory pattern `NativeAv1EncoderFactory` and `HevcEncoderFactory` already use, adapted for audio behind a new `AudioEncoderFactory`/`AudioEncoderConfig` pair; capability discovery reports supported sample rates and mono/stereo channel counts through the existing `CodecSupport` model. Every other target still reports `CodecSupport::HardwareUnavailable`, consistent with the crate carrying no software AAC encoder. `tests/native_aac_encoder.rs` mints a synchronized audio+video MP4 through `MediaOutput` and hands it to an independent ffmpeg/ffprobe to decode.
- Add a browser `WebCodecs` video encoder bridge, so `WasmVideoStream.put()` on an output track produces real encoded AV1 Main video instead of unconditionally returning `Unsupported` (issue #468, one of two sub-issues #466 split into). `WasmMediaOutput.writeEncodedChunk()` previously only appended whatever bytes a caller handed it into a growing blob with no track structure; `put()` on the video stream it returned always failed with "no browser video encoder backend is registered", so `zvidlib` had no way to actually produce an MP4 from a browser tab without an external muxer.

  **The MP4 sample entry is built after encoding starts, not before, because `WebCodecs` does not know its own output shape up front.** The portable `VideoEncoder` trait's `config()` must return a complete `av1C` decoder configuration before `MediaOutput` writes the first byte, which every native encoder can do because it fully controls its own bitstream. A `WebCodecs` `VideoEncoder`, by contrast, only reveals its real `av1C` description in the metadata attached to its first emitted chunk, so `WebVideoEncodeSession` (`src/web_encoder.rs`) does not implement that trait at all. `WasmMediaOutput` instead buffers each track's `EncodedSample`s as `put()` calls arrive and defers building the `Mp4Muxer` until `finish()`, once the real decoder configuration and every sample are in hand.

  Scope for this first bridge is deliberately narrow, matching how the native AV1 and HEVC backends each started: AV1 Main profile output, RGBA8 tightly-packed input, and a single video track (track 0 of a `MediaOutput`). Browser callers can check `videoEncodeSupport()` before attempting to encode. Native platform audio adapters and broader browser codec/pixel-format coverage remain open, tracked by #469 and a new follow-up filed alongside this change.

- Add HEVC Main profile coverage to the browser `WebCodecs` video encoder bridge alongside its existing AV1 Main support (issue #475, split out of #473). `CreateOptions.videoCodec` now selects `"av1"` (the default) or `"hevc"` for the video track a `WasmMediaOutput` encodes through `WasmVideoStream.put()`, and `videoEncodeSupport()` takes a matching optional codec argument to check either before attempting to encode.

  Unlike AV1, whose sequence header travels in-band in the encoded bitstream, `WebCodecs` hands HEVC's parameter sets back out-of-band on the first chunk's `EncodedVideoChunkMetadata.decoderConfig.description`, which `WebVideoEncodeSession` now reads to build the real `hvcC` box, the same payload shape `codec_config::derive_codec_string` already parses for decode.

  `wasm-pack test --headless --chrome` gained `put_encodes_through_webcodecs_into_a_playable_mp4`, which encodes a few frames through the real bridge and parses the resulting bytes back with `Mp4Demuxer` to confirm they are a playable MP4 rather than only a byte count.

- Run the two workflow-hygiene tests that no CI job executed, and make the omission that hid them fail loudly (issue #464). `tests/ci_concurrency_spares_main.rs` (#451) and `tests/ci_staleness_report_sees_markdown_changes.rs` (#449) were compiled by `cargo check --all-targets` and run by nothing: the `Rust checks` job names its integration tests one `cargo test --test <name>` step at a time, there is no blanket `cargo test --tests`, and neither test was given a step - `grep -rn` for their names in `.github/workflows/` found only prose in comments. Both guard arrangements whose failure mode is silent - a canceled `main` push leaving a hole in the benchmark baseline chain, and a staleness report skipped by exactly the change it exists to check - so neither would have failed CI today if the arrangement it pins were undone. Each now has its own step with a comment saying what it guards, and each was verified against the undoing it exists to catch: making `cancel-in-progress` an expression again fails two of the concurrency tests, and renaming `benches/README.md` out of the `pull_request` trigger's `paths:` fails the staleness test.

  **The per-test steps are kept rather than collapsed into one `cargo test --test 'ci_*'`, and a third test closes the gap instead.** A glob step cannot skip a guard, but each of these steps is where the reason its guard exists is written, and a single step would leave that list of names with nothing saying what any of them protects. What actually made the omission possible was that nothing compared the two lists, so `tests/ci_guard_tests_are_run.rs` compares them: every `tests/ci_*.rs` file must be named by a `cargo test --test` argument somewhere in `.github/workflows/`, and every `--test` name a workflow gives cargo must exist under `tests/`. Deleting a guard's step fails it; so does adding a guard without one. No source, workflow trigger, job or measured number changes.

- Fan the timed benchmark run out over its `[[bench]]` targets, and stop a restored build cache from making criterion log an error per benchmark (issue #459). The `Benchmarks` job ran all nine targets on one runner, so its wall clock was their sum: on `main` push `33834381334` the timed step spanned 03:48:55Z to 04:26Z — **about 37 minutes** — and `hevc_encode` (11m24s) plus `av1_encode` (10m29s) were more than half of it with the other seven queued behind them. There is nothing to share at measurement time; the targets are nine separate programs built from one crate. So the timed run is now one `Benchmarks (<target>)` job per target and the wall clock is the slowest single target rather than the sum. The **compile** check is deliberately not fanned out, for the mirror-image reason: its cost is almost entirely the shared crate build, and nine copies would pay that nine times for one answer, so a pull request still runs exactly one `cargo bench --benches --no-run`.

  **The 268 `No such file or directory` errors in that run's log were the build cache, not a missing fixture.** `Swatinem/rust-cache` recurses into any directory under `target/` that is not a profile directory and deletes the *files* it finds, leaving the directory skeleton — so a restored cache handed criterion an empty `target/criterion/<id>/base/`. Criterion's `base_dir_exists` checks only that the directory is there, `compare::common` then loads `<id>/base/sample.json` out of it, and the load fails once per benchmark: **267 errors for 267 benchmarks**, plus one unrelated `libcuda.so.1` line from the hardware-HEVC group skipping itself. Nothing failed, which is why it survived. Reproduced by running a target, deleting every file under `target/criterion` while keeping its directories, and running it again. The timed step now opens with `rm -rf target/criterion`, which makes every measurement a first one — what it always was, since the cached tree never carried a usable sample.

  **The stored baseline keeps its shape; what it loses is single-host attribution.** A new `Benchmark report` job reassembles one `target/criterion/` tree and one `bench.log` from the nine per-target artifacts and runs the same `criterion_baseline.py collect`, `compare` and upload steps as before, so `criterion-baseline-main` is still one JSON per run and the delta chain is unbroken; `needs: benchmarks` is strict, because a baseline assembled from whichever targets happened to succeed would read as benchmarks that vanished. Its `host` field is now every distinct CPU model observed, joined, and the job summary carries a target-to-model table — `compare` already diffed point estimates across two machines from a shared pool, and per benchmark the run-to-run spread is unchanged, but two benchmarks in one baseline are no longer guaranteed to have been measured on one machine. `benches/README.md` says so where it documents the job.

  `tests/ci_benchmarks_run_every_target.rs` asserts the matrix's target list is exactly the `[[bench]]` targets `Cargo.toml` declares — a target added to the manifest and not the matrix still compiles on every PR and is simply never measured again — and that the timed step still clears `target/criterion` before running. Both fail against the previous workflow. No benchmark, kernel or measured number changes.
- Remove `native_gl`'s drag preview cadence, which since issue #458 published pictures the window converted and then dropped (issue #462). The frame worker could walk to a scrub target in two modes: an exact request that decodes everything before its target for reference only and publishes the target alone, and a preview walk that also published the pictures it passed every `PREVIEW_INTERVAL` (#363, retuned by #379 and #402). #458 made the window ask for the exact mode, because a drag draws no picture that is not at the playhead, so the only caller left asking for the preview walk was the `examples/scrub_preview_profile.rs` that existed to measure it — a cadence measuring a path no user-facing code ran.

  **It is removed rather than retained, and the figure that decides it is already in `benches/README.md`.** The case for keeping it was a track with several random-access points, where the frames a walk passes *are* near the pointer and #458's tolerance would accept them. But a cadence is only worth publishing on a walk long enough to fire it, and on such a track issue #395's `exact_seek` table times the *cold* exact seek at **18.77 ms** through the hardware decoder and **31.17 ms** through the software one — over before any cadence a drag would want could publish anything. The walk is long only on a track coding its frames as one group of pictures, which is exactly the track whose passed frames are of the start of the movie while the pointer is at the far end. So the cadence was worth its cost only where its output is undrawable. `PREVIEW_INTERVAL`, `stride_frames`, `MAXIMUM_STRIDE`, `walk_step`, `KeyframeIndex` (whose only remaining caller was `walk_step`'s restart arm — `ExactFrameReader::get` reaches a target behind the reader by itself), `FrameService::with_preview_interval`, `FrameService::published` and the `preview` flag on `FrameService::request` are gone with the profile example and its `[[example]]` entry, and `decode_frames` is one mode: point the reader at the target, publish that frame, park.

  **No decoded picture and no window behavior moves.** The drag already asked for the exact walk, so what is deleted is the branch it did not take; #458's guarantee still holds and `a_drag_asks_for_the_frame_under_the_pointer_and_publishes_nothing_it_passed` still asserts it, alongside `an_exact_request_draws_its_own_frame_and_nothing_it_passed` for playback's path and `only_a_picture_at_the_playhead_is_drawn` for the tolerance. `a_preview_keeps_drawing_on_the_way_to_a_far_target_without_drawing_every_frame`, `a_stride_is_what_fits_in_one_publishing_interval`, `a_walk_continues_forwards_and_restarts_backwards` and the two `KeyframeIndex` tests go with the code they pinned. `scrub.rs`'s module documentation records the decision and the measurement behind it, `benches/README.md` keeps both sweeps as the record of what the cadence cost rather than as instructions for a harness that no longer exists, and `examples/README.md` no longer tells the reader a drag publishes a picture every 150 ms. `ExactFrameReader::get_step` is a library API and is untouched.

- Scrubbing the `native_gl` example's timeline now takes the audio with the playhead and draws nothing that is not at it (issue #458). A drag left the audio clock wherever the press found it, so the sound played straight on while the picture scrubbed; it now seeks to the frame under the pointer about ten times a second, which is often enough to track the pointer and rarely enough that each grain is heard before the next seek discards the PCM queued behind it. The picture no longer flashes the frames a decode passes on the way to the pointer: on a track coded as one group of pictures those are frames of the *start* of the movie - frame 0, then 15, then 30 - while the pointer is at the far end, so a drag now shows the preview index's shrunk picture of where the pointer actually is until the full-resolution frame at the playhead arrives, and asks the worker for that frame alone rather than paying to convert the ones it passes.

- Explain the vertical-only 16x16 dip `benches/README.md` recorded as unexplained, by decomposing the cell it is in (issue #455). `measure_narrow_vs_wide_block`'s `neon` row is not monotonic in block width on the vertical-only phase — 16x16 sits at 1.01-1.04x below both the 8x8 and 32x32 cells around it, reproducibly on an **Apple M1 (Firestorm, MacBookAir10,1, Darwin 25.5.0)** across three consecutive invocations. **It is the source gather, not the kernel.** `interp_block_with_width`'s vertical-only arm is an output allocation plus one `RefPlane::gather` of `w x ( h + 7 )` plus `h` `filter_taps` calls, and the new `measure_narrow_gather_vs_kernel` times those two halves separately at the same `calls` count, three invocations agreeing to ±0.3% on every cell. The **kernel** half is monotonic and a win at every width — 1.13x, 1.26x, 1.39-1.40x, 1.51x, which is `simd::measure_narrow_filter_taps`'s `neon` row-length curve diluted by the allocation both arms share — and has no dip in it. The **source** half carries all of it and inverts: the narrow gather is faster at 8x8 (1.24x / 1.46x), 32x32 (1.24x / 1.26x) and 64x64 (1.60x / 1.51x), and *slower* at 16x16 (**0.84x / 0.89x**). Composed back together the halves reproduce the sweep including the dip.

  **Sixteen is the width because the gather's per-row cost is not proportional to the bytes it copies.** `measure_narrow_gather_by_row_bytes` sweeps the width at a fixed row count and reports nanoseconds per row: on both arms the cost climbs across 16, 24, 32, 40 and 48 destination bytes per row, steps down sharply at **64**, then climbs with the byte count. The wide arm reaches 64 destination bytes per row at `w = 16` and the narrow arm only at `w = 32`, so a block width of 16 is the single width where the wide arm sits on the step down (3.75-4.04 ns/row) and the narrow arm on the peak just below it (5.56-6.17 ns/row). Whether the step is the platform `memcpy` changing strategy or a 64-byte destination stride no longer sharing a cache line between rows is not separated here and does not need to be: either way the dip is the gather's row geometry rather than the `neon` kernel or a wrong column.

  **`narrows` is untouched and the reason is now measured rather than inherited.** The composed cell is 1.01-1.07x, a wash and never a loss; 16 is admitted for that phase by `NARROW_MIN_WIDTH` = 8 either way; and a width bound gates the *kernel* choice, whose half of this cell is a 1.26x win — what costs the narrow arm its margin is the gather it does first, which a minimum width neither describes nor fixes. The `#452` section of `benches/README.md` no longer calls the dip unexplained, and its claim that no x86_64 table shows it is corrected: the **Intel Core i7-8700B (Coffee Lake)** sweep already in that file dips at 16x16 in all four of its vertical-only rows, and across every host in the file the dip appears exactly where the 8x8 cell is inflated. Both new measurements are `#[ignore]`d timing tests next to the sweep they decompose; `every_backend_matches_scalar_filter_taps_narrow`, `every_backend_matches_scalar_luma_block` and `the_eight_bit_block_path_matches_the_per_sample_equations` are unchanged and passing.

- Give `inter_pred::narrows`'s width bound a measurement for every *phase* it gates, and make it phase-dependent where the readings say so (issue #452). #440 settled `w >= 8` on four hosts, but it settled it from one phase's cell: the vertical-only case, the only one a production plane routes down the narrow path. Since #427 `narrows` also admits the horizontal-only and two-dimensional phases whenever `plane.borrows_narrow()`, and the same sweeps had measured those too, in exactly that mirrored arrangement — nothing had read their 8x8 cell as evidence for the bound gating them.

  **Read, it is the opposite shape to #440's, which is what decides it.** #440 found the vertical-only 8x8 cell spanning 0.95x to 1.67x on one backend across four hosts — a host disagreement no threshold in widths and instruction sets can encode, so the single bound stood. For the two mirrored-only phases the same four hosts and three backends agree: **twelve readings between 0.88x and 1.04x, not one a win** (0.88x / 0.92x on the i9-10850K, 1.04x / 0.99x `sse4.1` and 0.95x / 0.95x `avx2` on the Xeon 6973P-C, 0.95-0.96x / 0.97-0.98x and 0.89-0.91x / 0.91-0.92x on the i7-8700B, and **0.97-1.01x / 0.91-0.97x on an Apple M1**, the `neon` row this sweep had never had — every earlier mirrored reading was x86_64, and #440's own finding is that eight is the width hosts disagree at most). At 16x16 the readings straddle parity and the split is by *backend* (`avx2` 0.91x-1.01x, `neon` and `sse4.1` 1.03x-1.14x), which is the per-backend threshold #440 refused on stronger evidence; at 32x32 every cell is a win, **1.06x-1.34x**. So the bound becomes phase-dependent: `NARROW_MIN_WIDTH` = 8 for the vertical-only phase on #440's reading, `NARROW_MIN_WIDTH_MIRRORED` = 32 for the two that need a plane borrowing narrow, each arm standing on a measurement of the phase it gates.

  **No decoded sample and no production routing moves, because this path is latent.** `RefPlane::with_narrow` is test-only apparatus and `borrows_narrow()` is false for every plane the decoder builds — #427 priced the mirror's write at more than it buys — so the arms this re-bounds are unreachable in a shipped decode; what changes is that whatever next proposes building a mirror starts from a number measured for the phases it would turn on rather than one inherited from a phase that reads nothing like them. `benches/README.md` carries the two collected cells with each host named by CPU model and the full aarch64 sweep behind the new `neon` rows, including the vertical-only 16x16 dip to 1.01-1.05x that reproduces across all three invocations and is recorded rather than tidied away. `the_width_threshold_is_one_number_on_every_backend` is renamed `..._per_phase_on_every_backend` and asserts both numbers — that the test had to change is the point, since it pinned a shape one phase's readings had been generalized into — and `the_narrow_path_follows_the_plane_representation` now checks that a borrowed narrow window is not enough on its own below 32. `every_backend_matches_scalar_filter_taps_narrow`, `every_backend_matches_scalar_luma_block` and `the_eight_bit_block_path_matches_the_per_sample_equations` are untouched and passing.

- Stop `ci.yml`'s concurrency block from canceling the runs its own comment documents as never canceled (issue #451). The block read `cancel-in-progress: ${{ github.event_name == 'pull_request' }}` next to a comment stating that "`main` pushes and `workflow_dispatch` runs are never canceled - the benchmark job's stored baseline is a chain, and a canceled link is a missing comparison for the run after it." **It did the opposite.** Actions substitutes an expression before reading the key and reads the result as a string, and every non-empty string is truthy, so on a `push` the flag rendered the string `false` and canceled anyway. The run history is the mechanism plainly: `33818180386` (`5c9cf02`, `push`) was created at 23:34:26Z, the next `main` push created its run at 23:34:50Z, and `33818180386` was canceled at 23:34:51Z having started **zero jobs** - no job means no user cancel and no failure, only the group. Four more `main` pushes and the `workflow_dispatch` run `33814315542` (`95ed5fa`) canceled the same way, each within minutes of the next push to the same `refs/heads/main` group; the runs with no close neighbor all succeeded, which is why a flag that never worked survived this long.

  **The exemption now lives in the group key, where it is structural rather than conditional.** The group is `ci-${{ github.workflow }}-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}` with a literal `cancel-in-progress: true`. A pull request keys on `github.ref`, which is `refs/pull/N/merge` and unique per PR, so its own superseded runs are still canceled and no other PR's are - that behavior is deliberate, since the scarce resource is the runner pool. Every other event keys on `github.run_id` and is therefore alone in its group, where cancellation has nothing to act on: no push can cancel another, and no push can cancel a dispatch. The condition is evaluated in a string context either way, which is exactly where a group key is safe and `cancel-in-progress` is not. `baseline-staleness.yml` carried the identical two lines and is fixed the same way, because a canceled report there is a silent one - the failure mode #449 split that workflow out of `ci.yml` to close.

  `tests/ci_concurrency_spares_main.rs` asserts the arrangement and the rule under it: `cancel-in-progress` is a literal in every workflow in the repository and never an expression, both exempting workflows distinguish a pull request in the group key with the pull-request arm on `github.ref` and every other arm on `github.run_id`, and cancellation stays on so a superseded pull-request run is still superseded. All three fail against the previous block. No job, step, trigger or path filter changes.

- Settle `inter_pred::narrows`'s `w >= 8` width condition on measurements from four hosts rather than one NEON reading, and leave it as it stands (issue #440). #435 measured the 16-bit interpolation path on x86_64 and left this one condition open: at a block width of exactly eight the vertical-only phase read 1.37x on an Apple M1 but 1.00-1.02x (`sse4.1`) and **0.95-0.97x (`avx2`)** on an Intel Core i9-10850K, reproducibly to ±0.02x — which read as a case for making the threshold instruction-set-dependent, a minimum width of 8 for `Neon` and 16 for `Avx2`. Eight-wide luma prediction units are common, so the width is not a rare one.

  **The AVX2 loss does not reproduce on any further host, and the disagreement is between hosts rather than between instruction sets.** `measure_narrow_vs_wide_block` was re-run on three more x86_64 microarchitectures through the CI runner pool, three consecutive invocations each. On the same `avx2` backend, at the same width, in the same phase, the cell reads 0.95-0.97x on the i9-10850K, **1.01x on an AMD EPYC 7763 (Zen 3)**, **0.99-1.00x on an Intel Xeon 6973P-C (Granite Rapids)** and **1.61-1.67x on an Intel Core i7-8700B (Coffee Lake)** — the last being the largest reading in any of these tables, above NEON's 1.37x; `sse4.1` spans the same width the same way, 1.00-1.02x, 1.06x, 1.06-1.07x and 1.68-1.75x. The extremes are the same instruction set on two Intel parts seven years apart, and the widest reading of the four is an AVX2 one. A per-backend minimum of 16 for `Avx2` would have been drawn from the one host of four where AVX2 is weakest at that width and would have cost the others what they read there, so **`narrows` keeps `bit_depth == 8 && w >= 8`** and `benches/README.md` carries the new hosts' tables next to the first.

  **What the 8x8 row is sensitive to is per-call cost, which is a host property.** Every cell of the sweep does the same total sample work, so 8x8 makes 64 times as many `interp_block` calls as 64x64 and the per-call `RefPlane::gather` plus its allocation dominate there; what the narrow arm changes is that the gathered buffer is half the bytes, which is worth what the host's allocator and store bandwidth make it worth rather than what its vector width does. The 16x16-and-up cells, where the kernel dominates, are the ones that agree across hosts, and the vertical-only phase is above parity there on every backend on every host measured. Nothing routes differently and no decoded sample moves: `every_backend_matches_scalar_filter_taps_narrow`, `every_backend_matches_scalar_luma_block` and `the_eight_bit_block_path_matches_the_per_sample_equations` are untouched and passing.
- Give `examples/web_canvas` a sample a stock browser can decode, so the seek preview tier is reachable where the example is actually opened (issue #441). #433 gave the browser build a `SeekPreviewSource` and rewrote the page to draw the nearest preview on every pointer sample, but nothing could show it working: the only bundled clip carries an HEVC track, a stock Chrome has no HEVC decoder, and `video.get(0n)` rejected with `UNSUPPORTED`. The page then fell through to a synthetic gradient — and took the preview tier down with it, because a preview is a decoded picture like any other. What was demonstrable was the number, `web_previews::tests::a_browser_preview_answers_any_position_inside_the_seek_budget` bounding the lookup under 0.04 ms; what was not was that a drag paints a picture.

  **The same clip is bundled a second time with an AV1 track, and the page asks before it fetches.** `examples/media/BigBuckBunny.av1.mp4` is 540p AV1 Main with the original AAC audio, and it is coded the way the HEVC copy is — 768 frames, exactly one sync sample — so the choice of sample does not quietly change what the example demonstrates: the far end of the bar is still 767 reference decodes from the only place a decode can start, which is the condition the preview tier exists for. `samples.js` declares each sample's WebCodecs codec string and coded size and keeps the choice pure, `probeSupport` puts those declarations to `VideoDecoder.isConfigSupported()` before anything is downloaded, and the first candidate that also decodes frame zero is opened. HEVC stays first in preference order, so a browser that could always decode the original still gets it at full 1080p with nothing about that path changed; the synthetic gradient is now what a browser with *neither* decoder falls back to, rather than what everything but Safari saw.

  **A declaration in JavaScript is not evidence about a file, so it is checked against one.** `isConfigSupported` is asked with a codec string the page writes down rather than one read out of the track, which is what lets the probe run before the fetch — and also what would let a re-encoded sample drift from what the page claims about it without any test noticing. `tests/web_canvas_samples_match_their_files.rs` demuxes each declared sample and asserts the declaration against the string `codec_config::derive_codec_string` derives from the track's own configuration box. `samples.test.js` covers the choice itself. Both run in CI, the second through a glob rather than a named file so a third test file beside them cannot go unrun.
- Run the committed-baseline staleness report on the Markdown-only changes it exists to check (issue #449). `ci.yml` filters both its `push` and `pull_request` triggers with `paths-ignore: '**/*.md'`, and the **Report stale committed baseline tables** step lived in its `Rust checks` job — so the one check whose entire input is `benches/README.md` was skipped by exactly the changes that edit it. A committed-baseline draw *is* a change to that file and nothing else: #445 (PR #447) and #423 (PR #444) each triggered no `CI` run at all, on the branch or on the merge commit, and their "`staleness` still reports both tables clean" criterion had to be checked by dispatching `ci.yml` by hand afterwards. The failure mode this left open is the one the report exists to catch, arriving through the door it could not see — a draw that edits a table's rows but leaves its stamp, which is sound only while the kernels under that stamp are unchanged.

  **The report is now `.github/workflows/baseline-staleness.yml`, with a `paths:` filter naming its real inputs** — `benches/README.md`, `src/simd.rs`, the script, and the workflow — rather than a step behind a filter that excluded its subject. A dispatch site landing in `src/simd.rs` is what turns a clean table stale, so that file is in the filter too; without it the report would run only on the half of its input that cannot change the answer on its own. Actions resolves no YAML alias, so the `push` and `pull_request` lists are written out twice and pinned equal by test, because a report that runs on a pull request and not on the merge is the same gap through the other door. `ci.yml` keeps its `paths-ignore` and the script's unit tests: a prose change still does not pay for the `Rust checks` matrix, the benchmark suite or the delta report, and now pays a checkout and a standard-library Python script instead. The report keeps `continue-on-error` and reports rather than gates — a stale row is a table to redraw, not a broken build. `tests/ci_staleness_report_sees_markdown_changes.rs` asserts the whole arrangement: the report is somewhere no `paths-ignore` covers, both of its triggers name `benches/README.md` and `src/simd.rs`, the two lists agree, the step still cannot fail the build, and `ci.yml` still ignores Markdown. No benchmark, kernel or committed table changes.

- Stop refusing ordinary AV1 files as malformed because their `chroma_sample_position` is nonzero (issue #446). `Av1CodecConfigurationRecord::parse` validated `av1C` byte 2's low two bits as reserved, but per the AV1 Codec ISO Media File Format Binding those bits are `chroma_sample_position` and only `p[3]`'s top three bits are reserved. The function already contradicted itself about this: a few lines later it cross-checks that field against the sequence header OBU, stores it, and `codec_config::derive_codec_string` publishes it as the last digit of the `av01.` string — so the field was read, checked and reported, but any value other than `CSP_UNKNOWN` was rejected before reaching any of that. `CSP_VERTICAL` is what a stock 4:2:0 encode carries, so an `ffmpeg -c:v libsvtav1 -pix_fmt yuv420p` output (`av1C` payload `81 08 0D 00`) could not be opened at all. The reserved-bit check now covers only `p[3] & 0b1110_0000`; the sequence-header agreement check and the `p[3]` check are otherwise unchanged, so a record whose position contradicts its own sequence header is still malformed.

- Measure `av1_deblock_luma` on x86_64 and give the AMD EPYC 7763 committed baseline table in `benches/README.md` the row it has never had (issue #445). `benches/codec.rs` and `benches/av1_decode.rs` both registered a criterion group called `av1_deblock` until #417; criterion keys a group by its name alone, both targets write the same `target/criterion/av1_deblock/<isa>` directory, and the one that runs second is the only one a collected baseline can see. The #393 draw followed the documented recipe, which names `codec` first, so it collected `av1_decode.rs`'s side and `codec.rs`'s group was overwritten in every round. #417 renamed that group so the row became nameable, and #423 measured it on the Apple M1; it had still never been measured on a host that can produce `sse4.1` and `avx2` columns. It reads **21.492 ms `scalar` / 3.964 ms `sse4.1` (5.42x) / 3.428 ms `avx2` (6.27x)** — the luma half of the pair whose chroma half the table already carries at 2.63x — drawn at `358259443817` from `benches/codec.rs` alone and into a `CRITERION_HOME` of its own, so nothing could overwrite it. Six rounds were dispatched under the round selection this table's own draw used; three landed on the AMD EPYC 7763 and are the row, as the elementwise minimum of the nine rounds they carry between them, agreeing to 0.30% on `scalar` and 0.82% on either vector arm, while the two that landed on an AMD EPYC 9V74 80-Core and the one on an Intel Xeon Platinum 8573C were measured and discarded. The table's `d39c8df519d5` stamp does not move, because only this one row was drawn rather than the whole table, and `src/av1_simd/filters.rs` and `src/av1_filters.rs` are unchanged between the two commits: for this group the rename is the only difference, so the row measures the same kernels as the rows around it. `criterion_baseline.py staleness` still reports both tables clean.

  **Unlike the aarch64 row this one needs no allowance for a quieter host, because its control lands on the committed table.** The same session re-measured `benches/av1_decode.rs`'s `av1_deblock` into a second `CRITERION_HOME` and read 26.975 ms / 3.927 ms (6.87x) / 3.381 ms (7.98x) against the 26.956 ms / 3.934 ms (6.85x) / 3.392 ms (7.95x) the committed row carries — every arm within **0.32%** — so the new row is directly comparable to its neighbors as drawn. It also reproduces to within **0.25%** on every arm the figure the superseded `b284c38a6391` table carried under the name `av1_deblock` (21.506 ms / 3.974 ms / 3.424 ms), which was `codec.rs`'s side before #417 renamed it, so the paired bisect's "nothing between the stamps moves the arm" arrives a second way. The control is also what puts the two sides of the collision next to each other on `sse4.1` and `avx2`, as #423's does on `neon`: measured side by side the two groups' vector arms agree to **0.9%** (`sse4.1`) and **1.4%** (`avx2`) while their `scalar` arms are **25.5%** apart, because the vector kernels do fixed masked work per lane while the scalar reference branches per position on the §7.14.6.1 filter mask and is the only arm the two targets' different content reaches — the same shape as the M1 control's 1.6% and 21% on `neon`. The prose under the x86_64 table that described the missing row, and the collision section's claim that only the aarch64 table has a row for both groups, are updated to what the file now says rather than left describing a gap that is filled. No kernel, dispatch decision or benchmark harness code changes.

- Measure `av1_deblock_luma` on the Apple M1 and give the aarch64 committed baseline table in `benches/README.md` the row it has never had (issue #423). `benches/codec.rs` and `benches/av1_decode.rs` both registered a criterion group called `av1_deblock` until #417; criterion keys a group by its name alone, both targets write the same `target/criterion/av1_deblock/<isa>` directory, and the one that runs second is the only one a collected baseline can see. #390 drew the aarch64 table in the recipe's target order, so it collected `av1_decode.rs`'s side and `codec.rs`'s group was overwritten in every one of its six rounds. #417 renamed that group so the row became nameable; it was never measured on the host that can produce a `neon` column. It reads **16.769 ms `scalar` / 2.799 ms `neon`, 5.99x** — the luma half of the pair whose chroma half the table already carries at 2.29x — drawn at `6dfd4b53479f` from `benches/codec.rs` alone, as the elementwise minimum of six rounds under the documented recipe. The table's `f3e7674fc5be` stamp does not move, because only this one row was drawn rather than the whole table, and `src/av1_simd/filters.rs` and `src/av1_filters.rs` are unchanged between the two commits: for this group the rename is the only difference, so the row measures the same kernels as the rows around it. `criterion_baseline.py staleness` still reports both tables clean.

  **The row is reported with a control, because the host was quieter for it than for the six rounds around it.** `benches/av1_decode.rs`'s `av1_deblock` was re-measured in the same session under the same recipe and read 20.288 ms / 2.845 ms (7.13x) against the 23.124 ms / 3.364 ms (6.87x) the committed row carries — both arms 12-15% faster, the ratio within 4% — so the new row's absolute times are a slightly quieter host's and its ratio is comparable to its neighbors. That control also checks on aarch64 what [One group name, two targets](https://github.com/lsegal/zvidlib/blob/main/benches/README.md) had only from x86_64 rounds: measured side by side the two groups' `neon` arms agree to **1.6%** while their `scalar` arms are **21%** apart, because the vector kernels do fixed masked work per lane while the scalar reference branches per position on the §7.14.6.1 filter mask and is the only arm the two targets' different content reaches. The prose under the aarch64 table that described the missing row, and the collision section's claim that neither committed table has a row for both groups, are updated to what the file now says rather than left describing a gap that is filled. No kernel, dispatch decision or benchmark harness code changes.

- Make the round count part of the noise floor `hevc_decode_profile --pair` reports, and refuse a floor too few rounds can support (issue #438). The floor is the widest the null control misses 1.0000x anywhere in its interquartile band, which is the right definition and was reported with nothing to say how many rounds underwrote it. That matters because the number moves in the flattering direction exactly where it is least trustworthy: on one i9-10850K, 5 rounds read **3.36%**, 21 rounds read 4.43% and 51 rounds read 6.37%. The 5-round draw had not found a quieter host — an interquartile band over five readings is three of them — but 3.36% is the figure a reader would take for the tightest of the three, and tightening a bound with an artifact is the class of error this instrument was built (in #431) to prevent.

  **Every ratio and every floor now names the rounds behind it**, and below `hevc_decode_profile::paired::MIN_FLOOR_ROUNDS` no floor is printed at all, the way the arms already refuse a ratio with no control behind it. The minimum is the fewest rounds at which two readings fall beyond *each* end of the band — 8, derived rather than chosen. Below it the band's end is the run's own second-most-extreme reading, so the band is the whole range with one reading shaved off each side and its width is set by where a single round landed; a run there now reports the effect as *unbounded* rather than as small, since an unmeasured floor bounds nothing.

  **Nothing about the statistic above the minimum changed.** The floor is still the widest miss of 1.0000x anywhere in the control's band, the cross-arm digest assertion is untouched, the default `--rounds 12` clears the minimum, and every draw recorded in `benches/README.md` stands as taken. What moved is where the rule lives: the band and the floor are now `hevc::engine::profile::paired` with unit tests that derive the minimum, pin the unchanged band and floor definitions, and pin the refusal, instead of a private helper in the example that only ran when someone ran the profile. `benches/README.md`'s `#434` section, which documented this trap in prose, now points at what the instrument does about it.

- Answer the plane-representation half of #378 that #404 left open, and close it on a measured null result (issue #427). #404 landed `simd::filter_taps_narrow` at 1.89x against `filter_taps` and found only one of the four §8.5.3.3.3 phase cases keeping that advantage through `interp_block`. The kernel was the same in all of them; the caller was not. The vertical-only phase reaches its taps through `RefPlane::gather`, which materializes a buffer either way, so writing it as `i16` is free; the horizontal-only and two-dimensional phases reach theirs through `RefPlane::row_window`, which **borrows the plane outright with no copy** when the window lies inside it, so narrowing there had to add a materializing pass that cost about what the wider lanes saved. The fix #378 named first was upstream of the kernel: if an eight-bit plane carried its samples as `i16`, `row_window` would borrow narrow and the pass would not exist.

  **The premise holds and the arithmetic does not.** `RefPlane` now takes an optional `i16` mirror of the plane it wraps and `row_window_narrow` borrows out of it exactly as `row_window` borrows out of the `i32` samples, so `measure_narrow_vs_wide_block` can time both representations against the same `i32` baseline in one interleaved process, all three arms asserted equal sample-for-sample first. On an Intel Core i9-10850K with AVX2 the horizontal-only phase moves from **0.90x and 0.93x to 1.18x and 1.27x** at 32x32 and 64x64 — the two sizes carrying 93% of a decode's interpolated luma samples — with no kernel touched, and the two-dimensional phase from 0.93x/0.96x to 1.09x/1.12x, less because only its horizontal pass can narrow at all. But the mirror has to be *written*, once per picture, and every decoded picture is stored as a short-term reference, so the accounting is one write against one frame of interpolation. The new `measure_narrow_mirror_amortization` takes both halves over a 1080p luma plane at the measured `INTER_PU_MIX` size mix across all sixteen Table 8-8 phase combinations: read as a best-of-many it flipped sign between invocations (0.95x, then 1.04x), which is #426's finding about this host arriving again, so the instrument is #426's — five arms paired within each round, rotating which runs first, median of the per-round ratios with an interquartile band, and a null control whose true answer is exactly 1.0000x. Over four invocations of thirty paired rounds the control reads **1.0000x to 1.0599x**, the arm that writes the mirror into a buffer that already exists reads **0.91x to 0.95x** and the one that allocates it fresh **0.79x to 0.87x** — both below the control in every invocation — while the arm that is handed a mirror nobody paid for reads only **1.04x to 1.11x**. That last row is the ceiling the other two are buying and cannot reach: even free, the mirror is worth 4% to 11% of a frame's interpolation, and writing it costs more than that. That is before the chroma planes, which add half a luma plane's worth of writing for a 4-tap filter on quarter-sized blocks, and before the 50% the second representation adds to every eight-bit picture in the decoded-picture buffer. The low ceiling is what the per-phase table predicts rather than a contradiction of it: uniformly over Table 8-8 only three of sixteen phase combinations are horizontal-only, three are vertical-only and already narrowed, nine are two-dimensional and gain about a tenth, and one does not filter, which weights out to under a tenth of the stage.

  **So the decoder keeps its `i32` planes and `narrows` keeps #404's routing.** `RefPlane::with_narrow` is `#[cfg(test)]` apparatus — the arrangement `measure_2d_ring_vs_flat` already uses for the ring #309 proposed and #420 uses for its five rect kernels — so the table stays reproducible after the decision it justifies, and `narrows` now names the condition that separates the phases (whether the window arrives narrow without a pass) rather than naming the phases, so what was measured is what the code says. `benches/README.md` records both tables, the amortization, and the one remaining way to get the borrow: making `i16` the plane's *sole* representation for eight-bit content, which removes the pass and the memory together but requires `Picture` to become an enum over sample width that every §8 consumer of `Picture::plane()` resolves — the thing #427 asked to do without. No decoded sample moves on any backend or at any bit depth, and no dispatch site changes. `the_eight_bit_block_path_matches_the_per_sample_equations` now runs **both** plane representations against the normative per-sample §8.5.3.3.3.2 / §8.5.3.3.3.3 equations, which is the guard that matters because at eight bits `every_backend_matches_scalar_luma_block` would have the narrow formulation on both of its sides, and `a_mirrored_reference_plane_decodes_the_same_samples` holds the mirrored arm against the wide one over every block shape, origin, phase and backend the host offers.
- Measure §8.5.3.3's 16-bit interpolation path on x86_64, so `inter_pred::narrows` stops routing `Avx2` and `Sse41` down it on NEON-only evidence (issue #435). One of the four conditions that decision turns on is "a vector backend", spelled `isa != Isa::Scalar`, and every measurement behind it in `benches/README.md` was taken on an Apple M1 — while `filter_taps_narrow_avx2` and `filter_taps_narrow_sse41` are real kernels that the routing has been sending work to. The gap mattered because the argument has two halves that do not transfer equally: the *who pays to narrow the source* half is about `RefPlane::gather` versus `RefPlane::row_window` and is instruction-set-independent, but the *lane-count* half is not, since AVX2's `i32` kernel already issues eight lanes per multiply where NEON's issues four. #431 could not settle it from the whole-decode side, which bounded the effect at ±4% and indistinguishable from zero.

  **Both isolated measurements now run on every vector backend the host offers, and both tables carry x86_64 columns.** `measure_narrow_vs_wide_block` swept only `detected_isa()`, so on an x86 host it could only ever produce the AVX2 column; it now walks each available backend, interleaving the backends with each other as well as the two arms. On an **Intel Core i9-10850K** the kernel sweep reaches about **2.1x** on both `sse4.1` and `avx2` at a long row, above NEON's 1.89x, and the block sweep reads the vertical-only phase — the one the routing selects — at **1.12-1.31x (`sse4.1`)** and **1.05-1.12x (`avx2`)** from 16x16 to 64x64, above parity at every width and above both other phases on both backends. **The condition therefore stands as `isa != Isa::Scalar` rather than being narrowed**, and the `narrows` rustdoc now cites a figure from each of the three backends it admits instead of NEON's alone.

  **The lane-count prediction is visible in the result, and so is the instrument's own resolution.** The win is smallest on the widest backend — 1.43x `neon`, 1.29-1.31x `sse4.1`, 1.10-1.12x `avx2` at 64x64 — which is what doubling sixteen lanes rather than eight should look like. The `scalar` control is sharper on this host than on the M1: the narrow arm is a loss at *every* row length (0.56x to 0.85x) and worse the longer the row, which is the second condition demonstrated rather than argued. Unlike the whole-decode pairing on this same machine, three consecutive invocations of the block sweep agree to within **±0.02x** on every cell against effects of 10-30%, so this instrument resolves what that one could not.

  **One gap is recorded rather than closed.** At a block width of exactly eight the vertical-only phase reads 1.00-1.02x (`sse4.1`) and 0.95-0.97x (`avx2`) against NEON's 1.37x, so the separate `w >= 8` condition is right on NEON and about a wash on x86_64. Tightening it means making the threshold instruction-set-dependent, which is a different change from the one this issue asked for and is filed as #440. No decoded sample, kernel or dispatch decision changes: the bit-exactness guards `every_backend_matches_scalar_filter_taps_narrow`, `every_backend_matches_scalar_luma_block` and `the_eight_bit_block_path_matches_the_per_sample_equations` are untouched and passing.

- Give the browser build a `SeekPreviewSource`, so `ARCHITECTURE.md` section 3.2's seek requirement is met on `wasm32` and not only on native (issue #432). #410 landed the preview tier and #416 stated the requirement it satisfies, but `previews` was gated `#[cfg(not(target_arch = "wasm32"))]` because its pass owns a thread, so nothing implemented the trait in a browser: a `wasm32` `ExactFrameReader::seek` could only ever return `Seek::Exact` from the presentation cache or `Seek::Pending`, and `examples/web_canvas` still walked forwards from a random-access point to reach a scrubbed position - seconds on the bundled sample, whose 768 frames offer exactly one place a decode can start, against the 50 ms the requirement states.

  **What was native-only was never the tier, only its driver.** `previews` is portable now, and what stayed behind the `cfg` is the loop alone. `PreviewOptions` and the stride it derives, the picture store with its nearest-with-fallback lookup, and the pass cursor that says which frame the next preview is of are shared rather than reimplemented: a new `PreviewStore` is the handle a seek reads and the `SeekPreviewSource` both drivers fill, and a new `PreviewPass` is the cursor both drive. `PreviewIndex` keeps its thread, its behavior, its API and its tests - it is the same pass, now written as `while let Some(frame) = pass.next_frame()` over the shared cursor.

  **The browser's driver is an idle callback, because that is the thread it has.** `web_previews::WebPreviewIndex` owns a `WebCodecs` decode session of its own - for the reason the native pass owns a decoder of its own, that the pass walks forwards once and a scrub jumps - and `step()` decodes exactly one preview and returns to the event loop. A frame that will not decode leaves its position empty and the pass carries on; an aborted step is the one failure that does not advance it, so the next call asks for the same position again rather than leaving a hole a later lookup would fall through. Through the wasm bindings this is `VideoStream.previews(options)`, `PreviewIndex.step(signal)`, and a synchronous `PreviewIndex.nearest(frame)` that decodes nothing, plus `PreviewOptions`, `Preview` and a `seekLatencyBudgetMs()` export so a browser caller budgets against the same constant the library's tests hold it to.

  **`examples/web_canvas` scrubs from it.** Every pointer sample draws the nearest preview at once and the walk goes after the exact frame underneath it, instead of the drag waiting on a walk through the group of pictures; the page advances the pass one preview per `requestIdleCallback`, and an overlay reports what each seek cost against the budget. `shouldDrawPreview` keeps the one new decision - a preview stands in for a picture that is not there yet, and is never drawn over the exact frame already on the canvas - in `scrub.js` with the walk's other pure rules, where `scrub.test.js` asserts it.

- Give the HEVC encoder's per-CTB SAO search the coded rate model, and settle what pricing SAO correctly then exposes at the slice-level acceptance rule (issue #400). #384 landed `coding_bins` - an exact model of what `code_sao` writes for a cell, the §7.3.8.3 merge flags plus the `sao( )` structure only when neither merge fires - as a *measurement*, and left the search pricing band syntax through a fitted `BAND_SYNTAX_CHARGE_NUM`/`_DEN` of 2.5x, re-derived there as the 2.47x of merge a band component forfeits. The search is now scored on `coding_bins` itself, and the two merges are candidates of it in their own right: `estimate_sao` walks the grid in the raster order `code_sao` writes it in, so the left and above cells are decided by the time this one is, and a CTB that can take a nearly-as-good neighbor's parameters for one flag takes them. `BAND_SYNTAX_CHARGE_NUM`, `BAND_SYNTAX_CHARGE_DEN` and the whole `SaoLambda` pair are gone with it - there is one multiplier again, because what the second one stood in for was the merge and the search counts the merge now. That is strictly better than the constant rather than merely equivalent to it: per QP the ratio the constant averaged ran 0.50x to 4.00x, since how much merge a band component destroys is a property of how much its neighbors agreed with each other, which is content and not rate.

  Scoring candidates the writer's way means the statistics have to outlive the candidate that generated them, because a merge takes parameters chosen for a *different* CTB's error - any class, any band position, any offsets. `PlaneStats` gathers a CTB's whole §8.7.3.2 picture up front, the per-category sums and counts of all four edge classes and all 32 bands, and `PlaneStats::gain` says what an arbitrary component buys here whether or not this CTB's own search would have proposed it. The per-component searches keep scoring marginally over leaving that component off, where the alternative really is this CTB coding its own structure; the cell-level decision between "off", the two merges and the standalone structure is taken on absolute `coding_bins`, with ties broken towards the cell that codes the least.

  What blocked this in #384 was that pricing SAO correctly makes it *cheaper*, and the slice-level rule then accepted grids at QPs where it used to decline - two of them landing under the writer's own SAO-off curve at CTBs carrying no band component at all, which no band-syntax charge at any value can suppress. That was read as `SAO_ACCEPTANCE_RESOLUTION_NUM` again, a rule deciding on margins one to two orders of magnitude finer than the 50.5% the acceptance model is measured wrong by. **It is not.** A two-point model read *inside* the interval its points measure is a measurement; read outside it, it is a prediction, and that is where the failures were being decided. SAO usually spends a fraction of one quantizer step, so the coded point and the probe's rung bracket the rate and the single-chord form is exact - but not always: on smooth 128x96 at QP 21 a grid worth 0.525 dB costs 344 bits against a step of 216, which puts the rate judged 1.57 steps out, and the log-log line read that far past its own anchor on a curve that is steeper further out predicted 389 of squared error where the writer's own ladder removes 957. The rule accepted that grid by a factor of 2.4 and it landed 0.015 dB *under* the curve. `bracketed_reachable_sse` keeps the read inside the interval instead, walking further rungs of the picture's own ladder towards finer quantizers until one codes at least the rate being judged and interpolating between the last two; `sao_threshold_sse` falls back to the single-chord form when the caller will not pay for another rung, and QP 0 keeps it because there is no finer quantizer to walk to. **No tolerance is widened anywhere**, which #344 established cannot work: a margin wide enough to refuse the failures refuses the 0.100 dB win beside them.

  The search's own price is read off the same curve rather than from the closed form. `lambda_q8` is the right instrument for choosing between two codings of one CTB at one QP, where the picture cancels out of the comparison, and that is what choosing an edge class or a band position is - but it is the wrong one for a merge, which is not a choice between two codings of a CTB at all: taking a neighbor's parameters gives up distortion to spend fewer bits on the *slice*, the same trade the acceptance rule makes and the one #287 measured the closed form wrong for by 0.4x to 2.5x. `sao_search_lambda_q8` is the curve's slope at the coded point - the tangent `reachable_sse` leaves at zero SAO rate - which is the quantity for pricing one candidate and needs no rate to be read at. Reading the interpolated *average* instead would need the search's own answer as its input and make the price chase the grid it is meant to judge: measured, a picture whose structure search finds nothing is read at the rate of an all-off grid, 13 bins over 12 CTBs, where the average clamps to the trust band's fine end, the search buys SAO at a quarter of the closed form and the slice lands 0.015 dB under the curve. Because the tangent is a *local* slope, a grid that spends more than the step the probe measured has been bought outside the stretch of curve it describes, so `sao_spent_lambda_q8` re-reads what the rate actually spent is worth per bit and the search runs again whenever that is dearer than what it charged. Only dearer - a re-read that would let the search buy *more* is the same extrapolation being trusted further out, which is what put a point under the curve to begin with. Every price here is clamped to `SAO_LAMBDA_BAND` and falls back to the closed form where the two points describe no curve, exactly as `calibrated_sao_lambda_q8` does.

  `every_accepted_sao_point_sits_on_the_writers_own_curve` holds over the QP 12-51 sweep on both test pictures at both sizes, with no tolerance widened and no assertion relaxed, and so do `the_slice_level_threshold_is_monotone_in_the_grid_it_judges`, `the_acceptance_model_cannot_resolve_the_margins_it_decides_on` and `the_coded_rate_model_agrees_with_what_the_writer_spends`. #274's four operating points survive: `the_sao_pass_is_worth_taking_where_the_writer_takes_it` still clears its floors at smooth 64x48 and 128x96 QP 12 and noise 64x48 and 128x96 QP 37. `the_band_settles_the_decisions_that_fall_outside_it` replaces `the_slice_level_test_only_probes_when_the_band_leaves_it_open`, because the probe is no longer lazy - the search needs the two curve points before there is a grid to judge - so what is asserted is the property that made the laziness safe rather than the laziness: a gain clearing the band's coarse end is kept and one missing its fine end is declined whatever the curve says, both checked against a curve that would decide the other way. `the_band_syntax_charge_is_the_merge_a_band_component_forfeits` and `a_band_component_forfeits_a_merge_that_no_bin_it_codes_pays_for` are removed with the constant they measured; `sao_sweep` now reports merges per grid alongside the band components. Addresses #384 and #396, and closes out the acceptance-rule limitation #344 and #345 describe from the other side.

- Answer what §8.5.3.3's 16-bit interpolation accumulation is worth to a whole decode, by fixing the instrument that could not resolve it rather than by looking for a quieter host (issue #426). #404 landed the narrow path and left one of its own acceptance criteria unmet on the record: paired against `main` through `hevc_decode_profile`, the `neon` arm read 1.10x in one round set and 0.83x in another, while the `scalar` arm — where `narrows` is false, so both binaries provably execute identical code and the true answer is exactly 1.00x — read 1.06x and 1.07x in those same sets. A ±7% miss on a known-1.00x control cannot underwrite a low-single-digit measurement, so the `hevc_inter_pred` and `inter_pred_filter` rows were left standing on an unbounded null.

  **The confound was the instrument, not only the host.** That pairing ran two *builds* in two *processes*, which is the arrangement `measure_narrow_vs_wide_block` and `measure_2d_ring_vs_flat` both already refuse in as many words. `zvidlib::hevc_narrow_interp` is a process-level override of the `narrows` decision, and `hevc_decode_profile --pair` uses it to run both arms inside one binary, over the same decoder and the same frames, with a third arm that runs the wide arm's code again — a null control with a known answer of 1.0000x, measured in the same rounds by the same instrument, so no reading is reported without what the instrument could resolve when it was taken. All three arms are asserted to decode bit-identically, an FNV digest over every plane of every frame, before anything is timed.

  **The control immediately caught two things the effect would otherwise have been credited with.** Run in a *fixed* arm order it read **0.9469x**: the third decode of a round is systematically slower than the first, and a fixed order lands that penalty on the same arm every round and carries it through the elementwise minimum. The order now rotates so each arm takes each position equally. The *statistic* was then carrying as much noise as the host — read as a ratio of the two arms' minima, the form #404 used, consecutive invocations of one binary read **0.9623x and then 1.0127x** with the control moving 0.9995x to 0.9843x underneath them, because two minima drawn from different rounds share none of the drift between those rounds. `--pair` reports a within-round paired ratio instead, median over rounds with an interquartile band.

  **The answer is bounded rather than resolved, which is what the issue asks for when a quiet host is out of reach.** On an Intel Core i9-10850K (10 cores, `Avx2`), 48 frames, 12 to 21 interleaved rounds, the null control's median reads **0.9623x to 1.0252x** against its known 1.0000x across repeated invocations, and the `narrows`-decides arm reads **0.9627x to 1.0117x** over the same runs — inside the control's own miss every time. The whole-decode effect is therefore **under about 4% on this host and not distinguishable from zero**. The `hevc_inter_pred` and `inter_pred_filter` rows accordingly still stand rather than moving, but they now carry that floor next to them instead of an unbounded null, and `benches/README.md` records the host, the control readings and what the control caught. No decoded sample, kernel or dispatch decision changes; the existing bit-exactness guards are untouched and passing.

  **The re-run asked for by issue #434 could not reach a quieter host, and adds a second reason not to look for one in `--rounds`.** The Apple Silicon machine the committed rows were drawn on was unreachable; the only host available was the same i9-10850K, busier than when the bound was drawn — its wide arm's *minimum* ranged 41.99 to 46.49 ms/frame across five further draws, an 11% spread on the output's most stable statistic. No draw beat the recorded ±4%, so **the bound is unchanged and no tighter floor is substituted for it**, though every shipped-arm median (0.9968x to 1.0376x) again landed inside its own control's miss, which is corroboration rather than resolution. Raising `--rounds` is not the missing lever: 51 rounds read a *worse* floor than 21 (6.37% against 4.43%), because the floor is an interquartile width of the host's own scatter — it estimates a spread rather than averaging one away, so it does not shrink as `1/sqrt(n)`, and a longer run only catches more interference. Raising the process priority put the control *median* within 0.31% of 1.0000x while its band stayed at ±4%, which is precisely the reading the band-based floor exists to refuse.

- State the seek requirement in `ARCHITECTURE.md`, and give the reader a `seek` that meets it (issue #416). #410 landed the tier - `previews::PreviewIndex`, a bounded pass that keeps one shrunk picture every stride frames - and measured why it has to exist. What was still missing is the requirement it satisfies and the entry point that reads it. `ARCHITECTURE.md` section 3.2 now says what a seek costs: a seek to any position of any track is constant time - independent of the seek distance and of the track length - and completes in under 50 ms in the worst case. It says explicitly that this binds `seek`, "what is at this position of the timeline", and not `get(n)`, "exactly which frame this is", with the figure that separates them: on a 1080p HEVC track coded as one group of pictures the last frame is 767 reference decodes from the only place a decode can start, over a second at the 700 pictures a second the hardware manages (#395's measurement), so a `seek` defined as a synchronous exact decode can never meet the bound and a requirement that named `get(n)` would be a requirement no implementation could keep.

  **`ExactFrameReader::seek` is the entry point, and it never decodes.** It reads the presentation cache first and returns `Seek::Exact` when the frame is still in it - a seek back to somewhere the reader has just been is exact for nothing - then the attached preview source and returns `Seek::Preview { picture, frame }` labeled with the frame the picture is actually of, and `Seek::Pending` when neither holds anything, so a caller falls through to its own exact request rather than blocking on the fast tier and the seek path never silently becomes the walk it is bounded against. `a_seek_anywhere_on_a_single_group_track_decodes_nothing` seeks to five positions of a 512-frame single-group track and asserts `samples_submitted` and `resets` are both still zero afterwards; `a_seek_to_any_position_answers_inside_the_latency_budget` holds `SEEK_LATENCY_BUDGET` - the 50 ms figure as one constant the tests and callers both quote - over a hundred positions on every run, rather than only in a host-specific measurement over the bundled sample.

  **What a seek may answer from is a trait, `SeekPreviewSource`, rather than `PreviewIndex` itself.** `ExactFrameReader` is portable and `previews` is native-only - its pass owns a thread - so a reader that named the concrete index could not be built for the browser at all, which is the target that needs the tier most. `PreviewIndex` implements the trait through a new `nearest_at`, which is `nearest` plus the frame the picture it returned is of; a browser-side source implements the same two methods against whatever it can decode ahead.

  Exactness is untouched: a preview is explicitly not the frame asked for, is labeled with the one it is of, and `get(n)` still returns exactly frame `n` or an error.

- State in `benches/README.md` what the synthetic encoder content's within-block value distribution is, and what it therefore cannot be asked (issue #425). Every encoder group generates its content rather than decoding it, and all three `synthetic_*` fixtures share one moving diagonal ramp whose luma closes with `& 0xff` — so a block straddling the wrap spans nearly the whole 8-bit range instead of the narrow one video's spatial coherence gives it, while the `% 24` chroma sawtooth is skewed the other way and is more concentrated than video everywhere. `tests/sao_band_occupancy.rs` puts numbers on it: over 168,840 CTBs of the bundled 1080p sample real luma occupies four §8.7.3.2 bands or fewer in 38.4% of them, against a mean band range of 15.5 and nothing at 8 or below across the synthetic content's 1,760. That makes the encoder groups a fair judge of any kernel whose cost scales with the number of samples it touches and an unfair one for any kernel whose cost depends on how those samples are distributed: a narrow-block fast path would run on over a third of real CTBs and on no synthetic luma CTB at all, so `hevc_encode_640x352_reconstruct` charges it as pure overhead whatever it is worth on video. #406's transposed SAO band kernel was measured against exactly that group, and while it was a null result for a separate and more decisive reason — narrowing the accumulators reads 0.66-0.81x before any vector unit is involved — its acceptance criterion was still stated against content that could not have shown the effect in question. The new section is placed with the encoder groups, is cross-referenced from the AV1 encoder suite and the fixtures table, and names `tests/sao_band_occupancy.rs` with the command to re-take the measurement, so prediction-mode selection, transform-size selection and anything else driven by local variance can check the content before trusting the group. The generators themselves are deliberately unchanged: clamping or reflecting the ramp would move every committed encoder baseline row and require re-drawing both tables, which is a larger change than the exposure warrants now that it is written down.

- Settle the AV1 encoder's `GainModel::PerBlock` transform-gain credit the way #412 settled the shipped `Linear` one, so a calibration sweep cannot rank an arm on a silently wrong number (issue #424). `FrameEncoder::corrected_trial_cost` still formed the per-block credit as `measured.saturating_mul(blocks) / probes`, the one defense #412 established was the wrong one: it does not fail loudly, it collapses the credit to `i64::MAX / probes`, which is *smaller* than the real credit, so the arm is under-credited and the transform-size ranking moves. `PerBlock` does not ship, so no bitstream was ever at risk, but it is not dead code either - it is one of the arms `measure_type_gain_models` ranks against each other, and a sweep is the one consumer for which a wrong number is worse than a panic, because a penalty that is an artifact of the accumulator's magnitude is indistinguishable from one the model earned. The product is now taken in `i128`, and `no_encoded_byte_depends_on_the_per_block_arm` pins the identity that makes this safe: `TYPE_GAIN_MODEL` is `Linear`, and an encode that selects it explicitly is byte-identical to one that takes the default, so the widened arm is off the shipped path entirely.

  **The headroom is much larger here than it was for `Linear`, which is why the two are separate issues.** `blocks` is `trial_searched_blocks`, at most 256 - a 64x64 coding block of 4x4 transforms - where `Linear`'s second factor was a whole coding block's summed cost near `2^43`; under the shipped `TYPE_GAIN_MEMORY` of 1 the accumulator holds a single probe block under `2^41`, so the shipped-window product is under `2^49` with a dozen bits to spare. The overflow needs the frame-wide accumulator only `with_type_gain_memory` reaches, at a `dct` past about `2^55` against 256 blocks - a test-only window and a test-only model on a large frame, which is exactly the combination a sweep is. The *result* was never the problem, and for a different reason than `Linear`'s: `Linear`'s rests on `measured <= dct` making the credit at most the trial's searched cost, while this one rests on `dct` being summed over `probes` blocks each under the `2^41` transform-block ceiling, so `measured / probes` is at most one block's cost however far the accumulator grows and the credit is at most `2^49`. That is now in the doc comment rather than implied. `the_per_block_credit_is_exact_where_the_saturating_product_had_a_cliff` reaches the old cliff at factors the enforced bounds admit and pins the ranking change it caused - the trialed size wins under the exact credit and loses under the saturated one - and `the_widened_per_block_credit_never_leaves_i64_and_matches_the_bound` sweeps the regime, holding the narrowed credit inside `i64` at every point and under `2^49` wherever the point respects the ceilings.

  **The third product in that function is now distinguished by measurement rather than by prose.** The trust shrinkage `measured * trust / TYPE_GAIN_TRUST_ONE` just above both credits stays a plain `i64` multiply, because on the shipped window it is unreachable rather than merely unreached: `trust` is at most `TYPE_GAIN_TRUST_ONE` = 16, asserted by the two setters, against a probe block under `2^41` and a coding block's ceiling near `2^43`, so it keeps about 16 bits of headroom over the ceiling where the two credits had none. #412 left it alone deliberately and said so in a test name; `the_trust_shrinkage_has_headroom_the_two_widened_credits_do_not` now asserts it, holding the shrinkage inside `i64` across the whole trust range and at 2^15 times the ceiling while showing both credit products leaving `i64` at their own factors. Where it *would* go is now named too, because it is not where the credits go: under the test-only unbounded window `with_type_gain_memory` opens it is the *first* of the three to leave `i64`, at a frame-wide `dct` near `2^59`, before either credit's product. It is left narrow deliberately at that point - it panics rather than saturates, which is the loud failure the two credits could not give and the reason they were widened instead - and the per-block sweep stops below it, because a sweep past that point is measuring the shrinkage rather than the credit. No transform decision, reconstructed picture or emitted byte changes.

- Close the encode-side §8.7.3 SAO band-search dispatch site to further vectorization attempts, with the one decomposition #382 named as untested now written and measured as a null result (issue #406). #340 measured the band-offset lane-scatter kernel at 1.10-1.53x in isolation and 1.00x (Intel) to 0.94-0.99x (AMD) in `hevc_encode_640x352_reconstruct`; #382 refuted both candidate causes, measuring the band search at 23-29% of that group's `avx2` arm and the once-per-CTB call shape as *worse* than the once-per-row one. What remained was a different decomposition rather than a third call shape: keep the 32-band histogram in registers across a whole CTB instead of in 32 memory slots re-read per row. Three shapes were built and asserted bit-exact against `band_offset_row_scalar` under every `simd::set_override` pin over strided rectangles - a portable narrow control that narrows and splits the accumulators without vectorizing anything, an AVX2 and an SSE4.1 lane scatter into those narrow accumulators, and a genuinely register-resident transposed kernel that keeps the histogram in `ymm` registers with no memory histogram and no scatter at all. The occupancy the transposed shape depends on was measured first, in the new `tests/sao_band_occupancy.rs`: real video is sparse (mean band range 6.4 over 168,840 CTBs of the bundled 1080p sample, 38.4% of them occupying four bands or fewer) but the synthetic content the deciding group searches is not, because its luma wraps a gradient at `& 0xff` for a mean range of 15.5 with nothing at 8 or below, so the one shape with a sparse-CTB advantage has no sparse luma CTB to take it on where it would have to show. The new `bench_band_offset_rect` then timed the two rectangles the site is actually called with, a 16x16 luma CTB and an 8x8 chroma CTB, including the per-CTB zeroing and fold a whole-CTB accumulator pays and a per-row one does not, and the premise turns out to be backwards: narrowing and splitting the accumulators is a loss *before any vector unit is involved*, the portable control reading 0.66-0.81x against the row reference, with `u16` counts worse again than `u32`. Pricing the fold away entirely - the ceiling any rewiring of the caller could reach - still only reaches 1.06-1.11x on luma and 0.94-0.99x on chroma, against a wide-scatter kernel already at 1.07-1.09x and 0.98-1.02x in the same interleaved rounds, so the narrow shape is not distinguishable from the kernel #340 already measured and #382 already showed does not transfer. Paired branch-against-base draws of `hevc_encode_640x352_reconstruct`, taken across several CPU models with the group's own `scalar` arm read as a control, agree: nothing separates. The site therefore keeps resolving to the scalar reference on every instruction set, all five x86 rect kernels stay `#[cfg(test)]` as the apparatus these figures were taken with, and the dispatch site and `benches/README.md` now record that three attempts across three issues have converged rather than leaving the question open for a fourth. No decoded or encoded output changes.

- Re-draw the whole committed x86_64 baseline table in `benches/README.md`, which had gone stale in the half of staleness `criterion_baseline.py staleness` cannot see. No dispatch site landed under the `b284c38a6391` draw, so that check reported it clean for its whole life; four repairs to kernels behind sites that *already* existed nevertheless moved six of its rows, and each was recorded in a re-measurement section of its own rather than folded in - the right call per repair, since a table attributable to no single host is what the six-round selection exists to avoid, but it left a reader chasing four sections to know what the crate does. Re-measured at `d39c8df519d5` on an **AMD EPYC 7763 64-Core Processor**, the model the superseded table names, as the elementwise minimum of three rounds with `ZVIDLIB_BENCH_LARGE=1`; six rounds were dispatched so three sharing a model could be selected, and the two that landed on an Intel Xeon 6973P-C and the one on an AMD EPYC 9V74 80-Core were measured and discarded. Six rows change their `Best` arm: `av1_encode_stage_coeff_ctx` and its `_1080p` variant read 3.66x `avx2` against 3.07x `sse4.1` where the old table read 3.04x `sse4.1` against 2.50x `avx2` (#362, #371), the two `hevc_encode_*_rdo_inter` rows read 2.31x and 2.34x `avx2` against 1.64x and 1.63x `sse4.1` (#370, #387), and the two whole-frame `hevc_encode_*` rows follow them from 1.58x/1.57x `sse4.1` to 2.11x `avx2` - about 28% of a whole HEVC encode handed back to an AVX2 host relative to the arm the old table pointed at. Three more rows move because #313 rebuilt what they measure: `hevc_sao` on the real CTB mix rather than a synthetic one (3.129 ms `scalar` against 32.116 ms, 1.94x against 1.75x), carrying `hevc_decode` to 1.38x from 1.21x and `hevc_decode_to_picture` to 1.25x from 1.11x. `av1_forward_dct_32x32` moves the other way, to 2.49x `sse4.1` against 2.16x `avx2` from 1.32x/1.48x, with both arms much faster - #405's accumulator fold landing on both widths and on the 128-bit one harder. The two `av1_encode_stage_iwht` rows lose the footnote marking them a pre-change draw: they read 1.06x and 1.06x against 0.83x and 0.89x, and their two vector columns now agree with each other to four significant figures exactly as `av1_encode_stage_wht`'s do, which is #342's routing of `iwht4x4` to `None` on x86_64 confirmed in the table rather than predicted in prose. Four `hevc_encode_*_reconstruct*_no_band_search` rows #382 added are drawn for the first time. Not one row's `Best` arm is now below parity, without a footnote, for the first time on this host. `av1_deblock` reads 7.95x against the superseded table's 6.28x, but the two rows are not the same benchmark: this draw ran `av1_decode.rs` second and so collected its side of the group-name collision #417 settled, where the superseded table collected `benches/codec.rs`'s, now `av1_deblock_luma`. The table accordingly carries an `av1_deblock` row and no `av1_deblock_luma` one. The four re-measurement sections stay as the record of their own repair and now say which of their claims the fresh table carries directly, and `av1_simd`'s `coeff_ctx` rustdoc stops citing the superseded table's 3.04x-against-2.50x as current.

- Take the AV1 encoder's shipped transform-gain credit in `i128`, so the transform-size ranking has no silent cliff in it (issue #412). `FrameEncoder::corrected_trial_cost` formed the `GainModel::Linear` credit as `measured.saturating_mul(trial_searched_cost) / dct`, and the `saturating_mul` was justified nowhere. It does not fail loudly: a saturated product collapses the credit to `i64::MAX / dct`, which is *smaller* than the real credit, so a trial that crossed the threshold was silently under-credited and lost to a size chosen by the accumulator's magnitude rather than by the block. The bound #398 landed is unaffected either way - `trial_rank_bound` already took the same product in `i128` and a saturated product is smaller than the real one, so the shipped credit was never larger than the bound's - and this is about the ranking rather than the bound.

  **The shipped encoder never reached it, and the reason is not the frame size.** Neither factor is a frame-wide quantity. `trial_searched_cost` is one *coding block's* summed `sse + lambda * bits`, and `dct` is one *probe block's* cost: `type_gain_memory()` is the shipped `TYPE_GAIN_MEMORY` of 1 outside tests, with no override reachable from a non-test build, so `decay` multiplies the accumulator by `0/1` before every `accumulate` and what a non-probing trial reads back is the single most recent probe rather than the frame-wide sum. `the_linear_credit_never_saturated_on_the_tuning_set` measures both halves over the whole tuning set at both sizes and all six quantizers: the largest product any frame forms is **1_619_126_546_051**, or **5_696_510x under `i64::MAX`**, and 2.5x the frame area buys no more than 2x the product - so 8192x8192, the largest `Limits::default` admits, is the same answer as 192x160. Since the two expressions differ only where the product leaves `i64`, that measurement *is* the demonstration that no frame's bitstream moves.

  **It is still widened rather than asserted away, because the bounds this crate enforces do not rule it out.** A transform block's `sse` is bounded by the reconstruction's `i16` clamp in `av1_intra::inverse_transform` rather than by the +-255 residual, which puts a 64x64 coding block's own ceiling near `2^43`; `2^43` squared is `2^86`, and `with_type_gain_memory` reaches the frame-wide accumulator directly. The credit's *result* was never the problem - `measured <= dct` makes it at most `trial_searched_cost` - so only the intermediate needed the width. `corrected_trial_cost` and `trial_rank_bound` are now the same expression in the same width, which upgrades the bound from valid-but-loose in the saturating regime to exact everywhere, and `trial_rank_bound`'s doc drops the caveat that said so. `the_linear_credit_is_exact_where_the_saturating_product_had_a_cliff` reaches the old cliff directly and pins the ranking change it caused - the trialed size wins under the exact credit and loses under the saturated one - and `the_widened_linear_credit_never_leaves_i64_and_matches_the_bound` sweeps the regime, holding the credit at or under `trial_searched_cost` and the bound equal to the ranking at every point. No transform decision, reconstructed picture or emitted byte changes.

- Settle what the library offers for an **exact** frame at an arbitrary point of a long-group-of-pictures track, which #383 left open when it answered the scrub half of #374 from a preview index. The cost had never been separated from the thing it was blamed on: every figure in #354, #363, #374 and #383 came from the bundled sample, which codes its 768 frames as one group of pictures, so "an exact seek is slow" and "an exact seek on a single-random-access-point track is slow" had the same evidence behind them. The new `exact_seek` bench target separates them, over a pair of fixtures that are the same 768 frames re-encoded at 512x288 with the same encoder, preset and quality and differing only in `keyint`. A cold `ExactFrameReader::get` four fifths of the way along the track, on Apple Silicon, reads **119.29 ms (hardware) and 1.6556 s (software)** with one random-access point against **18.77 ms and 31.17 ms** with twenty-four: **the cadence is 6.4x of the hardware cost and 53x of the software cost, and nothing else about the two tracks differs**. Two of the three candidate directions are rejected by that table. **Decoding the group of pictures in parallel across several sessions** is rejected by the 18.77 ms: it only helps a track with more than one random-access point, and such a track is already inside #374's 50 ms budget from cold on both backends, while the track that has the problem admits one walk from one entry point and has nothing to parallelize. **A proxy or re-indexed representation** is rejected by the same figure: the best a proxy can buy is that `raps=24` row, four orders of magnitude slower than the 1.109 µs a scrub lookup costs, for a full transcode of the source and a second copy of the media on disk. **What lands is the preview tier**, promoted out of `examples/native_gl/previews.rs` into the library as `zvidlib::PreviewIndex` with a `PreviewOptions` for its scale, cadence and memory budget: a lookup is **1.109 µs**, five orders of magnitude under the exact seek it stands in for, and the only measured answer under 50 ms for a single-random-access-point track on either backend. The example now uses the library's tier rather than keeping a second implementation, and its latency measurement moved with it to `tests/preview_index.rs`, where the pass covers all 768 frames of the bundled 1080p sample in 2.74 s through VideoToolbox. No decoded frame changes: the tier is additive and opt-in, `ExactFrameReader` is untouched, and the 768-frame fixture digests still hold. #395

- Stop rejecting a stream as malformed because its decoder handed the same presentation frame back twice (issue #415). `ExactFrameReader::publish` failed the whole request with `MalformedMedia` and `decoder produced the same presentation frame more than once without a reset` the moment a backend emitted a picture whose presentation index it had already published since the last reset. That is an assertion about decoder behavior rather than about the media, and nothing in the reader depends on it holding: `published_since_reset` exists only to decide whether a re-request can continue the open decode session or has to reset and re-walk from the random-access point, and a decoder that emits the frame again makes that decision conservative - one reset that was not strictly needed - rather than wrong. So the failure was the reader refusing a picture that was correctly identified, matched its normalized configuration, and was about to go into the cache, in a `publish` whose own neighboring rule already says the opposite for the harder case: a frame the reader had written off as suppressed or dropped in flight "is a cached frame again rather than a reset", because what the decoder handed back is what counts. A repeat is now published again and re-cached on the same principle, and the two genuinely malformed cases either side of it - an unindexed presentation frame, and output that does not match the normalized configuration - still fail. This also settles a disagreement between the two backends: `WebVideoDecodeSession::drain_pending_frames` in `src/web_decoder.rs` has always inserted a repeat into `published_since_reset` and the frame cache without checking, so the same stream and the same decoder behavior were an error on the portable path and fine on the web one. `a_frame_the_decoder_emits_twice_is_cached_again_rather_than_refused` drives a reader whose backend republishes each sample's predecessor alongside the current picture, and asserts the walk answers its targets and still serves the frames behind them from the cache without an extra reset. No decoded picture, cache-eviction order or reset decision changes for a decoder that does not repeat itself.

- Settle what makes `av1_deblock`'s `scalar` arm 25% slower between the two committed x86_64 table stamps, and stop two bench targets from claiming one criterion group name (issue #414). Nothing in the range moves the arm: `src/av1_filters.rs` and `src/av1_simd/filters.rs` are byte-identical at both stamps, both draws ran `rustc 1.98.0 (88d9e12ae)` five hours apart on the same day, and a nine-step bisect over the 32 commits between `b233f0a74f88` and `605f9a43a24c` — each step building *both* ends in two worktrees on its own runner and reporting the paired ratio over three interleaved passes, because this arm reads anywhere between 21.4 ms and 29.9 ms across the `ubuntu-latest` pool at one commit and an unpaired step would have measured the pool rather than the commit — reads **0.977x to 1.000x at every step**, the later commit never slower.

  **It is a collision, not a regression.** Criterion keys a group by its name alone, with no namespace for the target that registered it, and every `[[bench]]` target in this crate writes the same `target/criterion/` tree. `benches/codec.rs` and `benches/av1_decode.rs` both registered `av1_deblock`, so both wrote `target/criterion/av1_deblock/<isa>` and the target that ran second was the only one a collected baseline could still see — silently, because both groups still ran, both printed their timings and both passed their bit-exactness guard. The two measure different things: a synthetic 1080p luma plane at level 24 against a structured plane at level 32. Their **vector arms agree to 0.1% and their `scalar` arms are 27% apart**, because the vector kernels do fixed masked work per lane while the scalar reference branches per position on the §7.14.6.1 filter mask, so it is the only arm the content reaches — which is exactly the shape the issue reports, a `scalar` column that moved a quarter with both vector columns unchanged. The two x86_64 draws ran the targets in opposite orders and so collected opposite sides: #350's workflow ran a plain `cargo bench`, which walks targets alphabetically and puts `codec` after `av1_decode`, while #393's followed the recipe in `benches/README.md`, which names `codec` first. Read out of #350's own six rounds, on the three that landed on the AMD EPYC 7763 it named, the collected group reads 21.506 ms / 3.974 ms / 3.424 ms and the overwritten one 27.290 ms / 3.974 ms / 3.403 ms. So 21.506 ms and #393's 26.956 ms are two different benchmarks, not one benchmark that regressed.

  `benches/codec.rs`'s group is now **`av1_deblock_luma`**, pairing with the `av1_deblock_chroma` it is the luma half of, and `benches/av1_decode.rs` keeps `av1_deblock` as the narrow-filter member of its deblocking trio — the name the documented recipe's own target order already resolves to, and the name both the aarch64 table and #393's draw collected. `no_two_bench_targets_register_the_same_group_name` in `tests/bench_group_names_are_unique.rs` keeps it fixed: it reads the group names out of each declared target's crate root and fails on one that two targets claim, in the `Rust checks` job. Unlike the staleness report it fails rather than reports, because a collision is a naming mistake in the tree in front of it rather than a measurement to redraw, and it costs a file read rather than a draw.

  **No measurement changes and no kernel is touched.** The x86_64 table's row is renamed to `av1_deblock_luma` with its numbers untouched, because they always were that group's; the aarch64 table's `av1_deblock` row stands as measured, because #390 drew it in the recipe's order and so collected the other side. Neither table has a row for both groups, and each gains its missing one at its next draw. `benches/README.md` records the collision, the paired-bisect result and which side each table holds, next to the two ways it already documents a committed table going stale.

- Check the `Vectorized` column of `The HEVC per-stage groups` in `benches/README.md` against the kernels that actually exist, instead of leaving it as the one claim in that file nothing verifies (issue #391). #389 gave the *site-set* half of #369 a check - `criterion_baseline.py staleness` names committed baseline rows whose dispatch site postdates the commit the table was stamped at - and deliberately left this column out, because a site can exist and still resolve to the scalar reference on every arm, as `hevc_recon` does, so "is there a dispatch site" and "is there a vector kernel" are different questions and only the first is answerable from a commit that is not built. This column is the easier problem for exactly that reason: it is only ever asserted about `HEAD`, so it can be answered from a build. `the_per_stage_vectorized_column_matches_the_kernels_that_exist` in `src/simd.rs` parses the `Group | Stage | Vectorized` table out of the README and asserts each row's `yes`/`no` against whether that group's dispatch site resolves to a non-scalar instruction set through `active_by_site`, so a row claiming `yes` after its kernel was removed, or still claiming `no` after one landed, now fails the build rather than waiting to be noticed as a ratio that disagrees with the column. It fails rather than reports, unlike the staleness check, because this is an assertion about the current tree and cheap to keep true. Three things keep it honest: the group-to-site attribution is parsed out of the `SITE_GROUP_PREFIXES` table `.github/scripts/criterion_baseline.py` already encodes rather than restated in Rust, so the two mappings cannot drift; `hevc_cabac`'s `no, by design` is exempt by name and its cell text is asserted, so a group whose site was *deleted* cannot go quiet under an "unmapped means exempt" rule; and a group that maps to no site or to more than one fails with that as the message. On a host with no vector instruction set every site reports scalar whether or not it has a kernel, so the yes/no comparison is skipped there while the parsing and attribution still run. No kernel, dispatch decision or benchmark figure changes.

- Give the AV1 encoder's shipped transform-size trial the same exact cost bound the context-consistent trial gets (issue #398). #388 added the bound - a trial's cost is a sum of `sse + lambda * bits` over its blocks, so it only grows, and once the partial sum passes the incumbent size's the size has already lost - and gated it to the context-consistent arm, on the grounds that the shipped trial does not rank on the sum `code_block_transforms` accumulates but on `corrected_trial_cost`, which subtracts a transform-gain credit the trial has not finished measuring. That reason does not survive: under the shipped `GainModel::Linear`, a trial that does **not** probe reads its `(dct, best)` back from a per-size accumulator fixed before the trial starts and that nothing the trial does can move, so its credit is `measured * trial_searched_cost / dct` - a constant fraction of a quantity that grows only as fast as the sum itself. A block adds `c >= 0` to the sum and at most `c` to the searched cost, so the corrected cost moves by at least `c - ceil(measured * c / dct)`, which is non-negative exactly when the credit fraction is at most one; it always is, because `best` is `cheapest.min(dct)` and `TYPE_GAIN_TRUST` only shrinks the difference further, and at the ceiling of one the step is zero rather than negative, so the bound stays exact and merely stops firing. The two cases where the argument genuinely fails are refused rather than assumed away: a *probing* trial, whose credit is measured as it goes, and the per-block `GainModel`s, which credit a zero-cost block a whole block's worth of gain. Only every `TYPE_GAIN_SAMPLE_INTERVAL`-th size search probes and only `Linear` ships, so the bound covers the majority of shipped trials. The `(cost, larger transform)` tie-break is a property of the ranking's total order rather than of which cost is ranked, so it carries over unchanged.

  **It is exact, and it is worth an order of magnitude less than it is on the consistent arm.** `the_shipped_size_trial_is_bounded_by_the_incumbents_cost_and_the_bound_is_exact` asserts identity against `with_unbounded_size_trials` - the same encode with the bound switched off - on identical bytes, transform trace, reconstruction and every size decision at all six quantizers, and asserts `abandoned_trials > 0` so the saving is measured rather than assumed. On the 96x80 `test_pattern` the shortcut bound is stated on, it removes **0.14-1.00% of the transform-type candidates** on 18-26 abandoned trials per frame, and 0.03-6.60% across the tuning set at 128x96 (0.01-6.45% at 192x160). The 42-67 abandonments the context-consistent arm reports on the same frame buy far more because that trial searches five types on every block it reaches and the shipped trial searches one, so a block never reached is five candidates there and one here. `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` still holds at 0.05 dB / 1.5% / 4x unrelaxed, `the_type_gain_per_frame_penalties_are_pinned_at_the_shipped_sampling_interval` still passes at its recorded ceilings, and `the_search_is_independent_of_the_order_candidates_are_evaluated_in` still holds - the incumbent a bound is measured against depends on the order the sizes were walked, and the answer does not.

- A drag over the native example's timeline converts the pictures it publishes rather than every picture it passes, and the preview cadence goes back to publishing several times a second (issue #402). `ExactFrameReader::get` keeps, as well as the frame it was asked for, the frames immediately behind it that fit in the cache - the last `Limits::max_cached_frames` pictures of the walk, 32 by default. That tail is what makes stepping backwards a frame at a time free after a scrub, and as a bounded charge for one seek it is what #354 traded for. A drag's preview walk is not one seek: it calls `get` once per published picture, so it paid the tail once per publish, and once the stride was shorter than the tail the tails overlapped the whole span. #379 measured the result - a 150 ms cadence walking to frame 767 of the bundled sample converted **765** of its 768 pictures and landed the frame under the pointer in 7.03 s against 1.25 s with no previews - and worked around it by moving `PREVIEW_INTERVAL` out to 1.6 s, which is where the sweep stopped paying. The price per picture was never wrong; the count was.

  The tail now belongs to the request rather than to the reader. `ExactFrameReader::get_step` is the new entry point for a frame a caller is passing through on the way somewhere else: it converts the picture it was asked for and nothing behind it, while `get` is unchanged and still keeps its tail because a destination is very likely to be asked for its neighbors next. Frames at or after the target in presentation order are kept by both, so a stream with B-pictures still hands the next request its reordered frames rather than resetting the decoder and re-walking the group. `examples/native_gl/scrub.rs` asks for its intermediate steps as steps and its target as a destination, which is what makes a committed scrub still cheap to step backwards from, and `examples/native_gl/previews.rs` drops the `max_cached_frames: 1` reader #374 needed to escape the same cost from outside - the background index asks for every preview as a step and keeps the limits it was handed. `a_step_converts_its_own_picture_and_no_tail_behind_it`, `a_walk_of_steps_converts_what_it_asks_for_rather_than_what_it_passes` and `a_step_walk_that_ends_in_a_destination_still_leaves_a_cache_tail_to_step_back_through` hold the three halves of that: no tail on a step, one conversion per step over a walk whose stride is shorter than the tail, and a free backward step after the destination the walk ends on.

  Re-swept with `examples/scrub_preview_profile.rs` on an Apple M1 through VideoToolbox, three sweeps of five, five and seven runs against a 1.30-1.32 s no-preview baseline, the knee is gone and the whole band is flat: 150 ms converts **27-51** pictures rather than 765 and arrives in 1.32-1.48 s, 80 ms in 1.32-1.38 s, and 1.6 s - the value #379 had to retreat to - in 1.38-1.40 s, with the run-to-run spread on any one interval as wide as the spread across all of them. `PREVIEW_INTERVAL` therefore returns to the **150 ms** #363 chose by arithmetic, publishing about thirteen pictures over the 767-frame walk, one every 101-122 ms; the arithmetic was right and only the tail made it unaffordable. Playback's own requests are unchanged, every decoded picture is identical, and no library default moves.

- Settle why the HEVC encoder's §8.7.3 SAO band-offset kernel reads 1.10-1.53x in `bench_band_offset_row` on x86_64 but 1.00x (Intel) to 0.94-0.99x (AMD) in `hevc_encode_640x352_reconstruct`. #340 recorded two candidate causes and separated neither: a band search too small a share of a reconstruction for any ratio on it to show, or a `#[target_feature]` kernel the compiler cannot inline into a caller that invokes it once per 16-to-64-sample CTB row. Both are now measured, and **neither survives**. The share was taken by timing the reconstruction group with the band half of the search skipped - the new `hevc_encode_*_reconstruct_no_band_search` arms, built and timed in one process on one host - across six `ubuntu-latest` draws and one `macos-15-intel`, five interleaved rounds each: the band search is **23-29% of the group's `avx2` arm** on all five CPU models drawn (Intel Xeon Platinum 8573C, Intel Core i7-8700B, AMD EPYC 7763, 9V45 and 9V74), against a 1-6% round-to-round spread, so a 1.1-1.5x on it would have been several percent end to end and visible. The call shape was then tested directly by `band_offset_rect`, a once-per-CTB entry that walks a CTB's rows inside one `#[target_feature]` call - one call per 16x16 luma CTB rather than sixteen - over the same lane-scatter body; measured as a paired branch-against-base comparison with both trees built and timed on one host and interleaved within a round, it reads **0.872-0.891x on Zen 5 (five draws) and 0.966-1.003x on EPYC 7763 (six draws)** against a 1.001-1.015x `scalar` control, and 1.023x against a 1.010x control on the one readable Intel Xeon draw, so removing fifteen of every sixteen calls made the kernel *more* expensive rather than less. **No kernel lands and no crate code changes behavior**: the dispatched path is byte-identical to before on every instruction set, and no SAO decision, reconstructed picture or bitstream moves. `band_offset_rect` is kept as the site's entry point, resolving to the scalar reference everywhere, so a future attempt starts from the once-per-CTB shape rather than re-deriving that the per-row one is not the cost; both x86 rect kernels stay `#[cfg(test)]` beside #340's six once-per-row candidates, asserted bit-exact over strided rectangles. `benches/README.md` and the `band_offset_row` / `band_offset_rect` dispatch sites record both measurements and name what is actually left to try - keeping the 32-band accumulators in registers across a CTB rather than in 32 memory slots re-read per row, which is a different kernel rather than this one re-shaped. #382
- Put the web example's scrubbing rules under a test, so the two examples' copies of the same decisions are both checked by something other than reading them (issue #380). #363 and #373 gave `examples/web_canvas/main.js` a real walk - a restart at the random-access point at or before a target the reader is already past, a stride measured from what a frame is costing this walk rather than fixed at one frame, and a rule for which in-flight decode a retarget may abort - and `examples/native_gl/scrub.rs` asserts its own copy in `a_stride_is_what_fits_in_one_publishing_interval`, `a_walk_continues_forwards_and_restarts_backwards` and `a_target_snaps_back_to_the_random_access_point_that_decodes_it` while the web copy had nothing at all. The decisions were pure already but written as closures over `main()`'s state, which is what made them unreachable rather than untested: they now live in `examples/web_canvas/scrub.js` as `randomAccessPointAtOrBefore`, `scrubStrideFrames` and `scrubWalkStart`, taking the position, target, measured per-frame time and random-access list as arguments, and `main.js` imports the one it calls. `examples/web_canvas/scrub.test.js` holds the native tests' cases against the web copy - forward continuation, never overshooting the target, the backwards and canceled-position restarts, and the stride clamping at both ends, at one frame when nothing has been measured or a frame is slower than the whole interval and at `SCRUB_MAXIMUM_STEP` when a decoder is unmeasurably fast - plus the bundled sample's own shape, a single group of pictures where every backwards drag comes forwards from frame 0. It runs on Node's built-in `node:test`, so the example gains no dependency and CI gains no install step: `node --test examples/web_canvas/scrub.test.js` in the `Rust checks` job, and `pnpm test` in the example directory. No scrubbing behavior, decoded frame or shipped code changes; the extracted functions are the same arithmetic in the same order.
- Take the AV1 encoder's 32-point forward transform from below parity to 2.18x on `neon`, by removing a branch that only existed at that one size (issue #403). The re-drawn Apple M1 table read `av1_forward_dct_32x32` at 0.85x `neon` — the largest sub-parity figure anywhere on it, one of only two sub-parity rows with a vector kernel at all, and the one row a six-round elementwise minimum did not lift — against 3.4x to 5.9x for its 4-, 8- and 16-point siblings and 1.48x for the same group under `avx2` on x86_64. Three earlier readings had walked it 0.78x, 0.91x, 0.95x with no code change between them, and `benches/README.md` had read that walk as the measuring host getting quieter; a minimum over six rounds is a strictly tighter estimator and it landed *further* from parity, so the walk-to-parity reading had stopped explaining it.

  It was the kernel, and the way to tell was to stop comparing the two arms and compare the `neon` arm against itself. Cost per vector operation is a ratio internal to one arm, so host contention inflates every size of it equally and cancels out of the comparison: the 4-, 8- and 16-point forward kernels all ran at roughly the same cost per operation and the 32-point kernel ran about 2.9x slower per operation, on the same instruction mix. A cliff at one size is not something a noisy host produces. The cross-arm evidence agrees once it is read as a floor rather than a figure — the `neon` arm read 62 ms under both a quiet host and a load average of 17, while the `scalar` arm is the one that moves, and a minimum can only be pushed *up* by contention, so two arms whose floors sit 14% apart under the same contention were never going to be explained by it.

  What it was: `av1_simd::transforms::basis_row_rs14` folded its split-around-bit-14 accumulator every fourth term as `if index % 4 == 3`, written inside the innermost loop of an `O(N^2)` basis multiply that runs `N / 4` groups times `N` outputs times two passes per block. At 4, 8 and 16 points LLVM fully unrolls that loop, so the condition folds away at compile time and costs nothing. At 32 points it stops unrolling and the condition survives into a real branch taken once per term. Writing the fold as the tail of a `chunks_exact(4)` group is the same arithmetic in the same order — `N` is 4, 8, 16 or 32, always a multiple of four, so the last group is never partial — and removes the branch. Nothing about the dispatch decision changes: the kernel is repaired rather than routed around, so the size 32 arm keeps `fwd32_neon` instead of taking the scalar reference the way #342 and #347 decided the WHT family on x86_64.

  Bit-exactness is unchanged and is what says so: the forward transforms' equality tests against the scalar reference pass on every instruction set the host offers, and the restructure reorders no term and changes no intermediate. Measured on an Apple M1 with the arms interleaved slab-by-slab and an elementwise minimum over twelve rounds — interleaving rather than running group-at-a-time is what lets a contended host still give a usable floor — `av1_forward_dct_32x32` moves from 61.982 ms to 28.563 ms against a 56.681 ms `scalar` arm, or 0.91x to **2.18x**, a 2.2x improvement on the kernel itself. The other three sizes are the control and do not move, because they were already unrolled: 4x4 at 6.604 ms to 6.746 ms, 8x8 at 7.312 ms to 7.571 ms, 16x16 at 10.971 ms to 12.026 ms, all inside the round-to-round spread of a shared host. `benches/README.md` carries the round, marks the committed table's `av1_forward_dct_32x32` row as superseded, and its `Reading the sub-parity rows` discussion now records that the one row it could not explain was a kernel defect rather than the host — leaving `hevc_intra_pred` at 0.97x, inside the 9% band the no-kernel rows define, as the only kernel-bearing sub-parity row the walk-to-parity reading still covers.

- Give the HEVC encoder's motion search a batched SAD entry point, so the AVX2 arm has width to use and beats SSE4.1 on `rdo_inter` for the first time. #370 established that `rdcost::sad_avx2` never reaches its 256-bit loop under this encoder - `rdo.rs` searches a `CTB` of 16 and `candidate_partitions` subdivides it, so no block the motion search evaluates is 32 wide - and routed the narrow blocks to the SSE4.1 kernel, which stopped the wide arm losing without making it win. The width was never in the block: `motion_search` scores `(2 * radius + 1)^2` predictions of the *same* source block, and `_mm256_sad_epu8` reduces per 8-byte lane, so one instruction can carry two 16-wide candidates (one per 128-bit lane) or four 8-wide ones (one per qword), which is real work at the full width rather than a wider register doing a 128-bit job. `rdcost::sad_batch` is that entry point - a source block, a reference plane and one byte offset per candidate - and `rdo::motion_search` gathers candidates into fixed 16-entry batches to feed it, keeping the scan order and the `mv_order` tie-break exactly where they were, so the whole-pel winner, the SATD refinement that consumes it and the mode decision built on both are bit-identical to the unbatched search. Only the widths whose candidates tile a 256-bit vector exactly are batched; 12- and 24-wide partitions and every non-AVX2 instruction set keep the per-candidate path, which returns the same values. `sad_batch_matches_the_per_candidate_reference_on_every_instruction_set` holds the batched SADs against the scalar reference for every block shape, candidate count and instruction set the host offers, `the_batched_avx2_kernel_matches_the_scalar_reference` reaches the kernel through its own `#[target_feature]` wrapper so it stays covered if the routing moves, and `the_batched_motion_search_picks_what_the_per_candidate_search_picks` re-derives an unbatched scalar search - whole-pel stage and SATD refinement - and holds `motion_search` against it on every instruction set. The result is measured, not asserted: on an AMD EPYC 7763 64-Core - the host model the committed x86_64 table and #370's round both used - with `ZVIDLIB_BENCH_LARGE=1`, `hevc_encode_640x352_rdo_inter` reads 39.723 ms under `avx2` against 58.789 ms under `sse4.1` (2.34x against 1.58x of scalar) and the 1080p variant 373.63 ms against 558.10 ms (2.35x against 1.57x) - the two vector arms 32% and 33% apart with the wide one ahead, where #370's routing had brought them to within 1.0% and 1.3% of each other and every round before it had `sse4.1` ahead by 5%. The whole-frame `hevc_encode_*` groups carry it through at 2.14x/2.12x `avx2` against 1.53x `sse4.1`, so an x86_64 user encoding HEVC on an AVX2 host gets about 28% of a whole encode back where #370 recovered 2.8% of it, and `rdo_intra`, which scores intra predictions through `satd` alone and forms no batch, is the unmoved control at 1.49x/1.52x. `benches/README.md` carries the round and marks the committed x86_64 table's `rdo_inter` and whole-frame rows as pre-dating it. (#387)
- Give the §8.5.3.3.3 interpolation filters a 16-bit accumulation path, and route the one phase case that keeps its advantage to it (issue #378). #309 established by measurement that the 8-tap luma `filter_taps` kernel was already at the M1's integer SIMD multiply throughput at large prediction-unit sizes, and #312 tried tiling and tap folding against that ceiling and reverted both. The lever left was operand width: the sample planes and tap slices are `i32`, four bytes per sample for eight-bit content, so every `vmlaq_s32` covers four samples where an `i16` formulation covers eight.

  It does, and `simd::filter_taps_narrow` is that kernel on all four backends. Two things constrain where it can be used. The accumulator has to be `i16` and not merely the operands: a widening `i16` -> `i32` multiply-accumulate still produces four `i32` lanes per instruction, exactly what `vmlaq_s32` produces, and measures 1.00x at long rows - all of its small-row advantage is halved load bandwidth. And the `i16` accumulator is only in range at eight bits, where `shift1` is zero: a partial sum in tap order is a subset sum, so the widest §8.5.3.3.3.2 kernel bounds it to `-6120..=22440` with samples in `0..=255`, and at nine bits `88 * 511` leaves `i16` entirely. Held against `filter_taps` over #312's row-length sweep, in one process, interleaved, best of nine rounds, the kernel reads 1.34x at a row of 16, 1.84x at 64 and **1.89x at 256** on `neon` - the doubling the multiply-throughput ceiling predicted, minus the shift and the widening store.

  Only one of the four phase cases keeps it, and what separates them is the caller rather than the kernel. Through the whole of `interp_block`, at the half-pel phase, best of fifteen interleaved rounds, the vertical-only case reads 1.37x / 1.22x / 1.25x / 1.43x at 8x8 through 64x64 while horizontal-only reads 0.82x to 1.04x and the two-dimensional case 0.92x to 1.02x. The vertical-only case reaches its taps through `RefPlane::gather`, which materializes a buffer either way, so writing it as `i16` costs nothing and the kernel's advantage arrives intact; the other two reach theirs through `RefPlane::row_window`, which **borrows the plane outright with no copy** when the window lies inside it, so narrowing has to add a materialized pass the `i32` path never performs and that pass costs about what the wider lanes save. The two-dimensional case is worse again because only its horizontal pass can narrow at all - its vertical pass multiplies a 16-bit intermediate by up to 58, needs a 32-bit accumulator, and that is the lane count the `i32` kernel already issues. So `inter_pred::narrows` takes the narrow path for the vertical-only phase, at eight bits, on a vector backend, at rows of eight samples or more, and nowhere else; both arms stay spelled out inside `interp_block_with_width` so the table stays reproducible after the decision it justifies.

  The whole-decode effect is below this host's noise floor and is reported as such rather than claimed. `inter_pred_filter` is about 27% of decode proper and the vertical-only phase is 3 of the 16 Table 8-8 combinations, so the share in play is low single digits. Paired against `main` through `hevc_decode_profile` over 48 frames and twelve interleaved rounds, the `neon` arm read 1.10x in one round set and 0.83x in another - while the `scalar` arm, where `narrows` is false and both binaries execute identical code, read 1.06x and 1.07x in those same two sets. A ±7% disagreement on an arm whose answer is known to be 1.00x is larger than the effect, so the committed `hevc_inter_pred` and `inter_pred_filter` rows stand rather than being redrawn from it. `benches/README.md` carries all three measurements and the reasoning.

  No decoded sample moves on any backend or at any bit depth. `the_eight_bit_block_path_matches_the_per_sample_equations` runs every block shape, origin and phase of the eight-bit block path against the normative per-sample equations, which are `i32` throughout - the guard that matters, because `every_backend_matches_scalar_luma_block` compares the vector kernels against the scalar one and at eight bits both of its sides would be the narrow formulation. `every_backend_matches_scalar_filter_taps_narrow` and `the_narrow_kernel_agrees_with_the_wide_one_on_eight_bit_taps` cover the kernel itself across every tap count, row length, shift and instruction set the host offers.

- Re-draw the whole Apple M1 aarch64 baseline table in `benches/README.md`, whose `b6655bad215f` stamp predated three of the dispatch sites it recorded rather than the one #367 could name in prose. `criterion_baseline.py staleness` reports all three: `hevc_color_convert` (#222), `av1_coeff_ctx` (#253) and `hevc_recon` (#208) all landed after the draw, so `hevc_color_convert`'s 1.27x, `av1_encode_stage_tile`'s 0.96x and `hevc_encode_640x352_reconstruct`'s 0.98x were each measured before the kernel they name existed. Re-measured on this project's Apple M1 at `f3e7674fc5be` with `ZVIDLIB_BENCH_LARGE=1` and an elementwise minimum over six rounds rather than three - six because the host was running other work throughout, and rounds are the only lever the recipe has against that - those three rows now read 3.62x, 1.06x and 1.97x, and none of them is a near-parity row any more. The table grows by twenty-six rows that had no `neon` figure anywhere: every `_1080p` row, both `av1_encode_stage_coeff_ctx` rows, both `av1_encode_stage_iwht` rows - the inverse 4x4 WHT #342 added, which reads 1.08x and 1.12x on `neon` against 0.83x and 0.89x under `sse4.1`/`avx2` - `hevc_decode`, `hevc_decode_to_picture` and the whole `hevc_encode_1920x1088` family. Two figures the re-draw contradicts are corrected rather than left standing: `av1_encode_stage_wht` reads 1.03x and not the 2.72x `src/av1_simd/mod.rs` cited as the reason `fwht4x4` keeps its kernel on aarch64 - the kernel is still dispatched, and at parity rather than above it, which is still not below parity and so still not the x86_64 case - and the `Reading the sub-parity rows` discussion is rewritten against the new numbers. Its walk-to-parity reading survives for `hevc_intra_pred` at 0.97x, inside the 9% band the no-kernel rows define, and does not survive for `av1_forward_dct_32x32` at 0.85x, the largest sub-parity figure on the table and the one row a six-round minimum did not lift.
- Derive the HEVC encoder's SAO band-syntax charge from what a band component actually costs the writer, instead of leaving it fitted to the boundary where an invariant is next measured to break (issue #384). #344 established that the remaining defect cannot be repaired at the slice-level acceptance rule - the rule's own resolution is 0.13 dB where the failure is 0.003 dB - and left `SaoLambda::band_q8` at a 2.5x multiple of `lambda_q8` with nothing behind the number. What the per-CTB search misprices is §7.3.8.3's **merge**, and it is not a bit the band component codes: it is a structure its neighbors stop being able to elide. `code_sao` writes one `sao_merge_left_flag` or `sao_merge_up_flag` in place of a whole `sao( )` structure whenever a CTB's three components are exactly its left or above neighbor's, and the search scores every candidate against the structure it would code standalone, so a CTB about to cost one flag and a CTB about to cost twenty bins look the same to it. The blindness is not symmetric between the two types, which is what puts all of it on band offset: an edge component picks one of four classes and lets §7.4.9.3 infer its four signs, so two neighboring CTBs of one kind of content land on identical parameters routinely - 29 of the 48 CTBs of the noise picture at 128x96 and QP 12 merge - while a band component picks one of 32 positions and four signed offsets per component and two neighbors essentially never do. Pricing band offset at the closed form on that same picture takes the band components from 2 to 10 and the merges from 29 to 22: seven whole structures coded where seven flags had been, none of it a bin the band components code.

  The charge is that merge, measured. `coding_bins` is the search's rate model made exact - the flags `code_sao` codes for a cell, and the structure it codes only when neither merge fires - and `the_coded_rate_model_agrees_with_what_the_writer_spends` holds it against the bits the writer actually spends at six operating points, worst 9.5%, the residual being the merge and type-idx bins that are context-coded and cost less than a bin each. Summed over a grid by `grid_bins`, the bins band offset costs a picture with forfeited merges included, over the band-syntax bins the search can see, is 2517 against 1018 on the QP 12-51 sweep across both test pictures at both sizes: **2.47x**, which is the fitted 2.5x derived. The constant does not move and `sao_sweep` is byte-identical at 247/100 and at 5/2, so what changed is that the value is a measurement rather than a fit. It sits far above the 1.1x-1.4x the two-point probe prices a marginal bit at, and that is the expected answer rather than a discrepancy - the probe prices a bit of this slice's own coded rate, and the forfeited merge is not one. Per QP the ratio runs 0.50x to 4.00x, so a constant is the right shape only in aggregate: how much merge a band component destroys is a property of how much its neighbors agreed with each other, which is content and not rate.

  Giving the search `coding_bins` directly instead of a constant standing in for it was built and swept, and is not landed. It raises the merges on that picture from 29 to 32 and keeps every #274 operating point, but pricing SAO correctly makes it cheaper, and the slice-level rule then accepts it at QPs it used to decline - two of those acceptances landing 0.001 dB and 0.011 dB under the writer's own curve, at CTBs carrying no band component at all. That is `SAO_ACCEPTANCE_RESOLUTION_NUM` again, a rule deciding on margins forty times finer than it can resolve, and it is the blocker #344 recorded rather than anything about band offset; it is tracked separately. No shipped search, decision, reconstruction or bitstream changes: `every_accepted_sao_point_sits_on_the_writers_own_curve`, `the_slice_level_threshold_is_monotone_in_the_grid_it_judges` and `the_acceptance_model_cannot_resolve_the_margins_it_decides_on` all hold with no tolerance widened, and every `SWEEP` and `CURVE` line of the QP 12-51 sweep is unchanged.

- Stop the HEVC encoder's distortion metrics handing a narrow block to an AVX2 kernel that will not widen for it. #351's x86_64 table read `hevc_encode_640x352_rdo_inter` and `hevc_encode_1920x1088_rdo_inter` at 1.64x and 1.63x of scalar under `sse4.1` against 1.55x under `avx2`, and #362 established the family without fixing this member of it. `rdcost::sad_avx2` enters its 256-bit loop only at `w >= 32` and `satd_avx2` its `satd_8x8_pair_avx2` only at `w >= 16`, but `rdo.rs` searches a `CTB` of 16 and `candidate_partitions` subdivides it - so this encoder never reaches the 32-wide SAD branch at all, and drops every width-8 and width-4 sub-partition through the pair loop into `satd_8x8_sse41`. Both AVX2 metrics therefore execute their SSE4.1 counterpart's exact 128-bit body and add a fixed epilogue on top of it: a 256-bit zero, a `vextracti128` fold and the `vzeroupper` an `avx2` `#[target_feature]` function emits on return, on a `motion_search` issuing `(2 * radius + 1)^2` = 81 SAD calls per candidate partition plus its refinement passes - exactly the loop where a per-call cost cannot amortize. Each metric now routes blocks narrower than its own AVX2 body's threshold to the SSE4.1 kernel, `sad` below 32 and `satd` below 16, recorded at the dispatch site rather than left implicit; the alternative repair of batching several search candidates into one 256-bit call is where an AVX2 SAD would genuinely win rather than merely stop losing, but it changes the search's candidate ordering and early termination and is filed as #387. Bit-exactness is unchanged and now covered through dispatch on every instruction set the host offers, for every block shape an HEVC mode and motion search evaluates. Re-measured on the AMD EPYC 7763 the committed x86_64 table was drawn on, the `avx2` column of the two `rdo_inter` rows is the only thing that moves - 57.659 ms to 55.886 ms and 547.481 ms to 530.010 ms, both about 3% - while those rows' `scalar` and `sse4.1` columns and the `rdo_intra` rows that never call `sad` stay within 1% of the table. The two vector arms close from 5.3% and 5.1% apart to 1.0% and 1.3%, and the whole-frame `hevc_encode_640x352` and `hevc_encode_1920x1088` groups hand about 2.8% of a real encode back to an AVX2 host.

- Scrubbing the native example's timeline answers any position on the bar in under a millisecond instead of a second and a half, and the hardware decoder stops being serialized one frame at a time on the way to the exact frame (issue #374). The two halves are separate findings and only the second is a decoder change.

  The bundled sample codes its 768 frames as a single group of pictures - `ffprobe` reports exactly one key frame, matching the one sync sample its `stss` names - so the frame at the far end of the bar is 767 samples of reference decoding away from the only place a decode can start. #354 stopped converting those pictures to RGBA and #363 kept the window moving while they decode, and what is left is the decoding itself. Instrumenting a cold seek to frame 767 apart: 1.09 s inside `VTDecompressionSessionDecodeFrame`, 318 ms waiting on the 30 pictures the walk actually keeps, and 4.9 ms building sample buffers. The first of those is the session's own backpressure once its queue is full, which is to say the hardware's throughput - 765 1080p HEVC pictures at roughly 700 a second - so **no arrangement of one decoder answers "show me frame 767" in 50 ms from cold**, and the issue's target is not a decoder target. It is a target for a picture that was decoded already.

  `examples/native_gl/previews.rs` is that picture. A `PreviewIndex` walks the track once in the background, on a decoder of its own, keeping every twelfth frame - half a second of playback - at a quarter of its linear size, averaged over the block it replaces rather than point-sampled, because point sampling a 1080p frame down to 480x270 aliases hard on exactly the detail that says which shot this is. A drag looks the nearest kept picture up and uploads it before it asks the walk for anything, so the picture under the pointer is right for wherever the pointer now is while [`scrub`]'s walk goes after the exact frame underneath it and replaces the preview when it lands. The two answer different questions: the index's is "what is at this point of the movie", which a scrub asks continuously and needs immediately, and the walk's is "which frame is the pointer on", which a committed scrub needs exactly and can wait for. Over the bundled sample the index builds in 3.10 s and the worst of 101 lookups spanning the whole bar is 960 µs, against the 1.34 s the frame at the far end costs to decode exactly. Until the pass reaches a point, a drag there falls back to the nearest earlier picture, so the bar is progressively right rather than blank.

  The pass gives its reader `max_cached_frames: 1`, and that is most of what it costs. `ExactFrameReader` converts the last `max_cached_frames` pictures before every target it walks to - #354's bounded charge, which is what makes stepping backwards free for an interactive reader - and with previews twelve frames apart and the default thirty-two-frame tail, that is every picture in the track converted at full resolution for a preview about to be shrunk to a sixteenth of it: 9.93 s to build the index rather than 3.10 s. The pass never asks for a frame twice, so it wants no cache at all and takes the smallest the reader accepts. Memory is capped at 64 MiB and the stride is the larger of half a second and what that budget affords, so a longer track keeps previews further apart rather than more of them.

  The decoder change is that `VideoToolboxDecoder::submit` called `VTDecompressionSessionWaitForAsynchronousFrames` after every sample, which fully serializes the session: a submit and a block-for-completion round trip per frame, including for the reference-only samples whose pictures are discarded and which nothing is waiting on. Samples now carry `kVTDecodeFrame_EnableAsynchronousDecompression` and a suppressed one returns with the session still working; the wait happens where a picture is actually wanted, at a drain, at a reset and at drop, and each of those covers the whole backlog behind it rather than one frame. Turning output back on waits the backlog out first, so every frame in flight was submitted under the flag the callback is about to judge it by. Measured as a paired comparison on an Apple Silicon host - both trees built from the same checkout and the two test binaries interleaved within a round, five rounds - a cold seek to frames 76, 384 and 767 reads 413 ms, 884 ms and 1.336 s against 449 ms, 1.081 s and 1.700 s, or 1.09x, 1.22x and 1.27x, with every round signed the same way. NVDEC and Media Foundation are untouched; neither has a host available to this repository.

  No decoded frame changes on any backend: `tests/native_hevc_hardware.rs` holds the frames a skipping walk stops on, the frames it passed and the frames after it against the 768-frame fixture digests, and `tests/codec_conformance.rs` holds the software path. `a_preview_averages_the_block_it_replaces`, `a_preview_covers_a_source_the_scale_does_not_divide`, `the_stride_keeps_the_index_inside_its_budget`, `the_nearest_preview_falls_back_to_a_neighbor` and `a_preview_refuses_a_format_it_cannot_read` cover the index's own decisions and run in CI through `cargo test --features native --example native_gl`. Both figures above stay runnable as ignored measurements: `a_cold_hardware_seek_costs_this_much` in `tests/native_hevc_hardware.rs` and `a_preview_answers_any_position_without_decoding` in the example. What the exact frame at an arbitrary point of a single-group-of-pictures track costs is unchanged in kind and is tracked separately.
- Give the AV1 encoder's AVX2 coefficient-context kernel a shape that fills its lanes on 4x4 blocks, and route those blocks back to it. #362 had stopped the `av1_coeff_ctx` dispatch site handing a 4x4 block to AVX2, because `src/av1_simd/coeff.rs` stepped along a *row* of the block and a 4-wide row is one iteration under SSE4.1's four lanes and under AVX2's eight alike, four of them idle, with `store_masked` staging a partial store through a stack buffer on top - identical work at twice the width, plus a cost the narrow arm does not pay. That removed the regression but left AVX2 disabled on the one block size the encoder codes most rather than made it faster. `coeff::block_contexts_row_pairs` is the kernel that fills it: rows `r` and `r + 1` of a 4x4 block are eight consecutive outputs, because `base_out` and `br_out` are indexed `row * size + column` with no padding, so one vector holding row `r` in its low half and row `r + 1` in its high half covers a whole block-row-pair per iteration and writes it with one native full-width store, and the staged partial store disappears with it. The inputs are not contiguous across the halves - the padded stride is 14 at size 4 - so each of the five `Sig_Ref_Diff_Offset` and three `Mag_Ref_Offset` neighbors becomes two 128-bit loads joined with `vinserti128`, three micro-operations against the eight lanes of work they feed, and the row-dependent terms become per-half vector constants rather than scalars: the anti-diagonal adds `[row; 4] ++ [row + 1; 4]`, and the `coeff_br` near-corner predicate `row < 2` resolves per half instead of as a branch. The new `HalfPairs` trait is x86_64-only, since a 128-bit vector is exactly one 4-wide row already and NEON's is the same shape; every other size and instruction set keeps the generic row-at-a-time kernel unchanged, and the #362 redirect survives only for sizes 1 to 3 and 5 to 7, which no vector width fits and `choose_tx_size` never picks. Bit-exactness is unchanged - the arithmetic is the same operations in the same order, `the_context_pass_matches_the_scalar_reference_on_every_instruction_set` covers widths 1 to 64 on every instruction set the host has, and a new test holds the two kernels against each other at size 4 through their `#[target_feature]` wrappers so the pair kernel stays covered even if the routing ever moves. The re-enabled routing is measured, not asserted: on an AMD EPYC 9V74 80-Core with `ZVIDLIB_BENCH_LARGE=1`, `av1_encode_stage_coeff_ctx` reads 937.520 µs under `avx2` against 1.165 ms under `sse4.1` (3.74x against 3.01x of scalar) and the 1080p variant 8.643 ms against 10.738 ms (3.72x against 2.99x) - a 24% margin at both sizes, where #362's round had the two arms 0.13% apart because they were the same kernel - and `av1_encode_stage_tile` carries a share of it through at 1.23x against 1.22x. The `rdo_inter` control is unmoved at 1.62x/1.63x `sse4.1` against 1.55x `avx2`. `benches/README.md` carries the round and marks the committed x86_64 table's two `av1_encode_stage_coeff_ctx` rows as pre-dating both repairs.

- Make a committed baseline table that has outlived the kernel set it describes say so, instead of waiting for someone to chase a moved ratio down to it (issue #369). Every table in `benches/README.md` is stamped with the commit it was measured at, and `src/simd.rs` already refuses to let the *code* side of a new dispatch site go quiet - `the_documented_site_table_lists_every_dispatch_site` makes one impossible to add without a check - but nothing compared a stamp against the dispatch sites the crate has now, so a row silently stopped describing anything the moment a kernel family landed under it. That is what #361 turned out to be: `hevc_color_convert` read `1.00x / 1.00x` in the #261 table because at that commit `src/hevc/color_convert.rs` did not exist, and the reading was correct when it was taken. `criterion_baseline.py staleness` reads each stamp out of `benches/README.md`, reads the sites `active_by_site` documents at that commit, diffs them against the sites registered now, and names the rows whose subject site postdates the draw. Three implementation choices are what make it work on the commits that actually get stamped: the site set is read from `active_by_site`'s rustdoc table rather than from a build, since resolving a Rust value at a stamped commit would mean building it and the doc table is the same set by test; a stamp is routinely a checkpoint commit on a branch deleted at merge - both committed tables are - so `git show` fails on exactly the commits the check exists to read and it falls back to the GitHub contents API, reporting a stamp neither can resolve as unverified rather than as clean; and a row is attributed to a site only when the row's group is that site's own number, because a whole-frame group like `hevc_encode_640x352` crosses every site at once and naming it would bury the rows that can be attributed. Run against the file today it names three rows of the Apple M1 table - `hevc_color_convert`, and also `av1_encode_stage_tile` and `hevc_encode_640x352_reconstruct`, which the file's own prose had claimed were unchanged since the draw - and nothing on the x86_64 table, whose stamp carries the same eleven sites the crate has now. It runs in the `Rust checks` job and writes to the step summary; it reports and never gates, the same call the delta report's 15% threshold makes, because a stale table is a measurement to redraw rather than a broken build. `SITE_GROUP_PREFIXES` is guarded the way the site table itself is: a unit test asserts every site `src/simd.rs` documents has an entry, so a new dispatch site cannot be added without deciding which committed rows it invalidates. The `Vectorized` column in `The HEVC per-stage groups` is deliberately not checked - a site can exist and still resolve to scalar on every arm, as `hevc_recon` does, so it is a different question and not one answerable from a commit that is not built. No kernel, dispatch decision or benchmark figure changes.

- Establish that the AV1 encoder's transform-gain credit is a *magnitude* rather than a shape, and that the linear-in-searched-cost extrapolation is not the residual error at `base_q_idx` 1. #343 recorded that measuring the type set's gain on more of a size trial's blocks makes `qindex` 1 monotonically worse - +0.023 dB at one probe against -0.344 dB at two and -0.460 dB at six - and read that as the extrapolation: the credit grows linearly in the trial's searched cost, so it over-credits the size with the most blocks to extrapolate over, which is the smallest one. Every replacement that reading asks for is now built and swept, and none of them moves it. `GainModel` (`src/av1_encoder/tile.rs`) carries the shipped `Linear` credit alongside a per-block rather than per-cost ratio, a credit saturating in the trial's block count, and a credit amplified past what the probe measured; `measure_type_gain_models` crosses all four with probe counts from one block to sixty-four on the 96x80 `test_pattern`. Counting the gain per block instead of per unit of searched cost reads identically to the shipped credit at every probe count, so the cost weighting is not the axis. Making the credit independent of how much of the trial was probed - the monotonicity the reading requires, and what a saturation gives by construction - satisfies it exactly, flat at -0.203 dB from one probe to sixty-four, and satisfies it by crediting nothing: that is the bare DCT-only ranking's own reconstruction. What a sharper probe removes, in other words, is an *over*-credit, and the over-credit is the whole of what the correction is worth: a trial's first block measures a larger gain than the trial's mean, and the linear extrapolation multiplies that one-block sample over every block of the trial. Stating the over-credit explicitly instead of sampling it into existence - about three times the trial's own measured per-block gain, credited whatever the probe count - does restore `qindex` 1 with every block of every trial probed, and takes the candidate reduction to 2.46x against the 4x `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` requires. So the size ranking wants more credit at `qindex` 1 and the candidate bound wants less, the shipped configuration is the cell where the two meet, and the shape of the extrapolation has no freedom left in it - which is what #356 predicts of a scalar credit against a cost measured in contexts the emitting pass will not have. `the_type_gain_credit_is_a_magnitude_rather_than_a_shape` asserts all four corners of that as a normal test rather than an `#[ignore]`d sweep, so the next change to the credit's shape has to move those numbers rather than restate the reading, and `TYPE_GAIN_TRUST` and `TYPE_GAIN_PROBE_TRUST` are documented as staying for the reason they were already documented as biases. No shipped search, decision, reconstruction or bitstream changes: `TYPE_GAIN_MODEL` is `GainModel::Linear`, every other shape is reachable only from a test, and no bound, ceiling or assertion was relaxed or re-measured.

- Establish why the §8.5.3.3.3.2 8-tap luma `filter_taps` kernel's advantage over its auto-vectorized scalar reference decays with prediction-unit size - 1.43x at 8x8 to 1.04x at 64x64, with 93% of a real decode's luma samples in the two sizes where it has essentially none - and record that the cause #280 inferred is not the cause. #280 read the decay as the `w x ( h + 7 )` `i16` intermediate the two-dimensional path materializes between its passes turning a large block into the buffer case; instrumenting the two passes apart refutes it three ways. The horizontal pass alone, which writes a buffer nothing has yet read, decays 2.12x / 1.53x / 1.06x / 1.03x across the same sweep, and the one-dimensional `x_frac == 0` / `y_frac == 0` phases, which build no intermediate at all, decay with it. Stripping the block walk, the allocation and the intermediate out entirely - one 4 KiB L1-resident tap buffer, the same total sample count at every row length - reproduces the whole decay from the per-call row length by itself: 3.84x at 4 samples per call, 3.21x at 8, 2.06x at 16, 1.50x at 32, 1.33x at 64, 1.19x at 128 and 1.10x at 256, and the block walk issues one call per output row, so call size *is* block width. At 64x64 the intermediate is 18 KiB inside a 128 KiB L1D and was never spilling. What moves is the scalar reference, not the kernel: across that sweep the scalar loop improves 8.9x against the kernel's 2.5x, and at 256-sample rows the kernel issues 8.4M `vmlaq_s32` in 1.33 ms, about two per cycle at 3.2 GHz, which is the M1's integer SIMD multiply throughput - so the kernel is already at the hardware limit at large sizes and the 1.4-3.8x at small ones is the scalar call's per-invocation setup rather than headroom large blocks lose. The tiling #309 proposed was implemented anyway, as a wrap-around ring carrying only the rows the vertical pass has live, and lost at every size on both arms (0.56x / 0.81x / 0.92x / 0.98x on `neon`) because the modular slot index costs more than the intermediate does and replaces a constant row stride LLVM strength-reduces with an address that jumps; folding the palindromic half-pel taps to share multiplies lost too, at every row length. Both are reverted, the flat intermediate stands, and no kernel, dispatch decision, decoded picture or benchmark figure changes - the correction is to `benches/README.md` and the `hevc::engine::simd` block-path caveat, which both recorded the wrong mechanism, and to three new ignored same-process measurement tests that keep the evidence runnable. The remaining headroom is the operand width - plane, taps and intermediate are all `i32`, so every `vmlaq_s32` covers four eight-bit samples where an `i16` formulation would cover eight - which is a change to how `engine` represents sample planes and is tracked separately.

- Dragging either example's timeline bar keeps the picture moving under the pointer instead of holding one frame until the drag's target finishes decoding (issue #363). The two examples froze for opposite reasons, and both are fixed by the same rule. `web_canvas` walked forwards a frame at a time and drew each, but decoding only runs forwards, so a target *behind* the frame on screen could not be walked to at all: the scrub asked for it directly, which restarts at the group of pictures' random-access point and draws nothing until the whole span arrives - up to 767 frames on the bundled sample - and the next pointer sample aborted that request before it landed, so a backwards drag decoded continuously and drew nothing until the pointer stopped. `native_gl` had the forward walk too until #355 removed it: dropping those pictures is what bought #354 its 6.4 s-to-1.7 s arrival, and it left the window holding one picture for those 1.7 s, which is this issue from the other side.

  Both now walk the same way. A target behind the reader restarts at the random-access point at or before it and comes forwards from there, and each step of a walk is sized by measurement rather than fixed: it covers whatever fits in `PREVIEW_INTERVAL` at the rate the walk is actually decoding at, and the frames in between are never converted. Issue #379 then measured what that cadence costs the frame under the pointer, through the `examples/scrub_preview_profile.rs` this release adds, and moved the interval from the 150 ms this entry first shipped to 1.6 s (issue #402 then removed the cache tail that forced that retreat, and the interval is back at 150 ms; see its entry above): at 150 ms a walk to the far end of the bundled sample converts 765 of its 768 pictures rather than the dozen the arithmetic predicted - a published picture converts the reader's cache tail as well as itself - and the frame under the pointer arrives in 7.03 s against 1.25 s with no previews at all, which is worse than the 6.4 s #354 was opened for. At 1.6 s, which is where the sweep stops paying, it arrives in 1.82 s and still publishes five pictures on the way, one every 364 ms. Per converted picture the cost is 5.2 ms to 7.6 ms across the sweep, so #355's 6.6 ms was right and the picture count was what the estimate missed; issue #402 tracks the cache tail that drives it. That is what keeps #354's saving while answering #363 and it also stops the picture crawling behind a fast forward drag, which one-frame steps did even when they were continual. In `native_gl` the cadence applies to a drag's previews only: playback's own requests still ask for the frame the clock calls for and convert nothing they pass, which `an_exact_request_draws_its_own_frame_and_nothing_it_passed` now holds separately. `a_request_across_a_single_group_of_pictures_draws_the_frame_that_was_asked_for` asserted the behavior this issue reverses - that a frame the walk passes is never drawn - and is replaced by `a_preview_keeps_drawing_on_the_way_to_a_far_target_without_drawing_every_frame`, which asserts both halves: the picture moves during the walk, and the frame under the pointer is still the one it ends on. `a_stride_is_what_fits_in_one_publishing_interval` and `a_walk_continues_forwards_and_restarts_backwards` cover the two new decisions, and #355's removal of `KeyframeIndex` is undone because a backwards walk needs it again.

  `web_canvas` also stops throwing away decodes it still needs: a retarget used to abort the in-flight step unconditionally, including one still on the way to the newer position, which sent the walk back to a random-access point for nothing. Only a step the pointer has moved *behind* is aborted now, which is the rule `native_gl`'s `retarget` already followed. The random-access points are what the web example had no way to know, so `VideoStream` now exposes them: `randomAccessPoints()` returns the presentation indices a decode can start from, ascending, as `BigInt`s, parsed from the track's sync samples once and cached like `frameDuration()`'s timings already are, and rejecting with `INVALID_STATE` on an output stream. `random_access_points_are_the_frames_a_decode_can_restart_at` covers it, and a build that cannot read the sync samples falls back to restarting at frame zero, which is the one start every track has. Nothing in either decoder changes.

- Stop the AV1 encoder's coefficient-context dispatch site handing a 4x4 transform block to the AVX2 kernel on x86_64. #351's table read `av1_encode_stage_coeff_ctx` at 3.04x of scalar under `sse4.1` against 2.50x under `avx2`, with the `_1080p` variant agreeing to two decimals, and the cause is not lane-crossing, downclocking or the context gather: it is that `src/av1_simd/coeff.rs` steps along a *row*, and a row shorter than the vector cannot be split across more than one iteration however wide the vector is. A 4x4 block is one iteration per row under either arm, with four of AVX2's eight lanes idle in every one of them - identical work at twice the width, which is at best a tie. It is not even that, because the tail store is the one thing the two widths do not share: `store_masked` forwards a full vector straight to the store instruction and stages a partial one through a stack buffer, and `count` is `min(size, LANES)`, so at size 4 SSE4.1's four lanes are exactly full while AVX2 is partial and pays a 32-byte spill plus a 16-byte copy on every store, twice a row, for `base_out` and `br_out` alike. The site now routes blocks narrower than eight lanes to the SSE4.1 kernel and keeps AVX2 from size 8 up, where it genuinely halves the iterations per row and stores whole vectors - the same shape #337 gave `fwht4x4` in #342, and recorded at the site rather than left implicit. Bit-exactness is unchanged and already covered at every width from 1 to 64 on every instruction set the host has. Re-measured on x86_64, the two vector arms of `av1_encode_stage_coeff_ctx` now read 930.916 µs and 929.755 µs - 0.13% apart, against the 1.415 ms and 1.725 ms of #351's table - and `av1_encode_stage_tile` loses its 1.18x-against-1.17x split with them.

- Establish what the encode-side §8.7.3 SAO band-offset search is worth vectorizing, the scalar half #276 left behind the edge-offset search #208 vectorized, and record it as a measurement rather than an omission. `band_stats` in `src/hevc/engine/encoder/recon.rs` walked every sample of every CTB of every plane inline; it now gathers a row at a time through a new `band_offset_row` dispatch site in `src/hevc/engine/encoder/recon_simd.rs`, so the band search is a named `hevc_recon` dispatch point like the edge search rather than a loop with no seam. Every arm of that site resolves to the scalar reference, on NEON and on x86_64 alike, and both halves of that are measured. The band search is a 32-way scatter, and none of the instruction sets this crate targets has one - masking 32 accumulators per vector costs far more than the four to eight dependent read-modify-writes it would replace, so all that is left to vectorize is the clamp, shift and widened subtraction in front of the scatter. Both shapes that leaves were written and measured on an Apple Silicon host against the scalar reference over L1-resident runs of 16 to 1024 samples, best of interleaved rounds, then measured again from a standalone harness to check the first: classifying into staging buffers and then scattering them read 0.42-1.30x, and classifying and scattering straight out of the vector lanes read 0.44-1.24x. Neither separates from scalar - both straddle 1.00x by less than the spread between repeats of the same measurement on this contended host. On x86_64 the same classification *does* pay for itself in isolation, which the NEON measurement's analytical argument had been carried over to deny (issue #334), and it still does not reach the encoder. Timed across five CPU models - nine `ubuntu-latest` draws plus two `macos-15-intel` - best of nine interleaved rounds per draw and grouped by CPU model, because `ubuntu-latest` draws several models and they disagree by more than the effect: the same AVX2 arm read 1.10x, 1.45x and 0.97x on the first three draws purely because they landed on three different CPUs, while within a model the ratio reproduces to about +/-0.02. On that isolated harness the lane-scatter shape reads 1.11-1.16x at 16 samples and 1.10-1.53x at 64 to 1024 on the Intel Xeon 6973P-C, Xeon Platinum 8573C, Core i7-8700B and AMD EPYC 7763, with only Zen 5 failing to separate, and the SSE4.1 shape is ahead of scalar on every model at every length. The whole-picture `hevc_encode_640x352_reconstruct` group disagrees, and it is the one the decision was taken on. Run as a paired branch-against-base comparison - both trees built and timed on the same host, interleaved within a round, five rounds per draw, twelve draws across five models, with the group's own scalar arm as a control that has to read 1.00x and does to within +/-0.02 - the kernel arms read 0.99-1.02x on the Xeon Platinum 8573C, the Xeon Platinum 8370C and the Core i7-8700B, inside what the control itself moves by, and **0.94-0.99x on the EPYC 7763 and 9V74**, a 2% to 6% regression reproducing across independent draws with every round signed the same way. A shape that reads 1.10-1.53x called back-to-back over one L1-resident run of up to 1024 samples buys nothing where the encoder calls it once per CTB row over 16 to 64 samples, and on Zen it costs more than it saves. No kernel was landed on any instruction set, the same call `combine_weighted` got at four lanes. Both x86 shapes and both AVX-512 shapes stay behind `#[cfg(test)]` as the measurement apparatus, asserted bit-exact against the scalar reference under every `simd::set_override` pin at every run length that straddles a vector step, so the recorded figures are figures for kernels that would be correct to land. AVX-512 does not separate even in isolation: `ubuntu-latest` turned out to draw AVX-512CD hosts, so the `vpconflictd` shape #305 pointed at was reachable, and resolving the scatter's duplicate indices inside the vector unit reads 0.42-0.56x on every host that can run it, because the conflict-resolving pointer chase costs more than the read-modify-writes it removes at 32 bands over 16 lanes where duplicates are rare; merely widening the classification to 512 bits reads 1.14-1.52x on the Intel parts but 0.21-0.30x on Zen 5, whose double-pumped AVX-512 makes the wider classification a large loss. The dispatch site is kept rather than the call inlined so a future kernel has somewhere to land and a bit-exactness harness already pointed at it. No SAO decision, reconstructed picture or bitstream changes on any instruction set.

- Make an `av1_simd` kernel that has lost its instruction set to the inliner fail CI instead of waiting for someone to re-measure on x86_64. `#[target_feature]` widens the function it is written on and nothing that function calls, so the wrapper `simd_entry_points!` generates only widens the generic kernel it wraps for as long as LLVM keeps inlining that kernel into it. When the inliner declines, the kernel body is codegen'd at the target's *baseline* instruction set and every intrinsic in it becomes an out-of-line call through `core::core_arch` - the defect #336 measured and #337 repaired, which nothing enforced afterwards: the kernels stay bit-exact whether or not they keep the attribute, so no test fails and only a benchmark on an x86_64 host notices, and only if its ratio is read against scalar rather than against the previous run. `.github/scripts/check_simd_target_features.py` now enforces it from the emitted assembly rather than from the source: it builds the crate with `--emit=asm -C codegen-units=1 -C symbol-mangling-version=v0` and fails on either half of the defect's signature - a branch into `core::core_arch`, or a symbol for an `av1_simd` kernel monomorphized over one of the `av1_simd::vector` types, the kernel the wrapper was supposed to absorb left standing on its own. Removing `#[inline(always)]` from one entry point reproduces it: `deblock_edge_vertical::<Avx2>` reappears as a symbol, alongside 27 emitted intrinsics and the AVX2 wrapper branching into them. The first of those two rules is crate-wide and holds today with nothing to exempt, so it covers `hevc::engine::simd`, `hevc::engine::transform_simd`, `hevc::color_convert` and `av1_mc` too - an intrinsic emitted as a function is the same defect wherever it appears; the second is `av1_simd`-specific because only that module dispatches through generic kernels, the other sites writing their intrinsics directly inside the `#[target_feature]` function where there is no separate body to leave behind. The check runs in the `ubuntu-latest` Rust job and reports itself skipped elsewhere: on aarch64 NEON is in the baseline, so a kernel that lost its attribute still compiles to NEON and leaves no trace. Its parser is unit-tested from real symbols on every host through the existing `.github/scripts` suite, so the aarch64 runners still cover everything about it except the build it reads. No kernel's arithmetic changes and no output moves.

- Seeking into a long group of pictures no longer converts every frame it passes to RGBA, which was most of what the seek cost (issue #354). Reaching a frame means decoding every sample from the preceding random-access point, and each of those pictures went through the same full-resolution NV12-to-RGBA pass and 8 MiB allocation as the frame that was asked for, for nobody: on the bundled 1080p sample that pass is 6.6 ms against the 2.9 ms the decoding itself takes, measured through the `hevc_hardware_readback` seam, so two thirds of a seek was spent converting pictures nothing would draw - and the further along the timeline the seek landed, the more of them there were.

  `VideoDecoder` gains a defaulted `set_output_wanted`, which `ExactFrameReader` uses to tell the decoder that the pictures between where it is and where it was asked to be are wanted for reference only. VideoToolbox skips them with its own `kVTDecodeFrame_DoNotOutputFrame`; the software HEVC and AV1 decoders skip their color conversion while still taking each picture through the reorder queue. Two kinds of frame are kept anyway, because the request after this one is very likely to be for them: anything at or after the target in *presentation* order, since a walk arrives from behind and carries on forwards - deciding this by decode position instead discards exactly the reordered frames a stream with B-pictures asks for next, which on the bundled sample made every fourth request reset the decoder and decode the group of pictures again - and the frames immediately behind the target, as many as the cache can hold. The second is what keeps a backward step free: a seek fills the cache with the frames just before where it lands, exactly as it did before, so nothing that used to be a cache hit becomes a decode. What is skipped is only what the cache would have evicted anyway. A frame that was skipped is not lost, only unreachable without a reset, and the reader tracks that as it already tracks a published frame it has evicted; a decoder that ignores the hint produces everything as before and the reader takes what it was handed rather than what it asked for. `DecodeStatistics` reports the skipped samples.

  On the bundled sample, through VideoToolbox: a cold seek to the last frame costs 1.5 s against 6.4 s, to the middle 0.9 s against 3.4 s, and a tenth of the way in 0.35 s against 0.66 s; stepping back past the frame cache from the end of the track 1.5 s against 6.4 s. Playing the track through is unchanged and skips nothing, since every frame in turn is a frame that was asked for. No decoded frame changes: `tests/codec_conformance.rs` and `tests/native_hevc_hardware.rs` check the frames a skipping walk stops on, the frames it passed, and the frames after it against the 768-frame fixture digests on the software and the hardware backend. NVDEC and Media Foundation implement the hint too (issue #358): each forwards it over the command channel its worker already uses, and skips the readback for a suppressed picture - the `cuvidMapVideoFrame`/`cuMemcpyDtoH`/unmap sequence on NVDEC, the D3D11 staging copy on Media Foundation, and the NV12-to-RGBA pass on both - while still decoding it as a reference and still consuming its presentation identity. Issue #376 verifies both implementations on a Windows host with an NVIDIA RTX 4080: the skipping walk and the frames after it match the 768-frame fixture digests exactly through each backend. The readback avoided for every suppressed 1080p picture measures 10.19 ms on NVDEC (1.33 ms surface copy plus 8.87 ms color conversion), 91.2% of its steady-state decode, and 8.94 ms on Media Foundation (0.98 ms plus 7.96 ms), 93.0% of its steady-state decode.

  The native example's timeline drops its preview walk to use it. #319 and #339 had a drag stop on every frame between the decoder's position and the pointer and draw each one, so the picture would track the pointer - but with a single group of pictures every one of those stops is a frame from the *start* of the movie while the pointer is at the end, and each cost a conversion for a picture nowhere near where the pointer was. That is the "video frame freezes while it loads the next one" of #354. The worker now asks for the frame under the pointer and nothing else, and the window keeps the picture it has until that frame arrives: 1.7 s at the far end of the bar rather than 6.4 s, with the bar, the audio and the event loop as responsive as they already were. Committing a drag is still a cache hit, and so is stepping back a frame from where it landed.

- Attribute the one row #351's x86_64 re-take could not: `hevc_color_convert` moved from `1.00x / 1.00x` to 3.79x `sse4.1` / 4.76x `avx2` because #222 landed between the two draws, not because of the #337 codegen repair and not because of a harness artifact. #351 could only record that #337 touched `src/av1_simd` and never `src/hevc/color_convert.rs`, and deferred the cause. The tree #261 measured is the reason: `e115506f8bf6` is a checkpoint commit on the #257 branch whose merge base with `main` is `b9995b1` (#254), so it does not contain `f695a1a` - the #222 merge that closed #219 by adding `src/hevc/color_convert.rs` - even though #222 reached `main` fifty minutes before the checkpoint was written. At that commit there is no `src/hevc/color_convert.rs` at all and the conversion is a per-pixel scalar double loop inside `picture_to_rgba` in `src/hevc/mod.rs` with no `simd` dispatch, so all three arms ran byte-identical code and `1.00x` was the correct reading; that commit's own `benches/hevc_decode.rs` listed the group's `Vectorized` column as "no, today". The x86_64 "Reading the rows" paragraph in `benches/README.md` states this instead of deferring to #361, and records what now keeps a per-ISA group from silently having one implementation for all its arms: the `hevc_color_convert` entry in `simd::active_by_site` and the four `src/simd.rs` tests that hold every site there against hand-written lists. The same finding retires the aarch64 "Reading the sub-parity rows" claim that `hevc_color_convert`'s arms are the same code - true of the `b6655bad215f` draw, which also predates `f695a1a`, and false of the crate since - and that section now marks its 1.27x `neon` row as a scalar-versus-scalar reading that only a re-drawn aarch64 table will correct. Documentation only; no crate code changes.

- Route the AV1 encoder's vectorized inverse 4x4 WHT to the scalar reference on x86_64, and isolate it in a benchmark group of its own so that dispatch is a measurement rather than an inference. `av1_encode_stage_iwht` is the new group, alongside `av1_encode_stage_wht`, over the same plane at both sizes and with its coefficients built once outside the timed closure by the *scalar* forward WHT, so it times the inverse transform and not the forward one that produced its input. On an AMD EPYC 7763 64-Core - three rounds, elementwise minimum, the recipe the committed x86_64 table uses - the kernel reads 0.83x of scalar under `sse4.1` and 0.89x under `avx2`, the same pair at 320x180 and at 1080p. The inverse runs two `transpose4`s where the forward runs three, which is why the forward direction's measurement could not settle it; sixteen shuffle micro-operations are still sixteen more than the scalar loop LLVM auto-vectorizes out of `av1_encoder::wht` has. `neon` keeps the kernel and its win. Both directions of the family are now dispatched on their own numbers, and the committed x86_64 table carries the new group.

- Derive the AV1 encoder's transform-gain calibration from measurements of its own rather than from the intersection of two assertions. `TYPE_GAIN_TRUST` and `TYPE_GAIN_MEMORY` had gone inert once #299 corrected the rate model - every frame of the tuning set read within 0.63% at every value of either knob - and what actually chose the pair was a 66-cell grid of which `(memory 1, trust 8)` was the only cell holding both the 0.05 dB distortion bound and the per-frame ceilings at once. Two measurements replace that. The tuning set now separates the *type gain*: every frame it had varied the residual energy across a region boundary, which is the axis the sampling interval's error lives on and not the one a shrinkage carries, so three `gain_*` frames put a sawtooth ramp or hard diagonal edges - content the `ADST` kernels win on - next to full-range noise, where they cannot, and the ratio genuinely changes across the boundary at every quantizer. And the last unmeasured assumption in the mechanism is now a constant with a sweep behind it: a trial that probed was corrected by the ratio it measured in full, not because anything measured that it should be but because the ratio was its own. It should not be. An estimator probing every size search, where every trial is corrected in full, reconstructs 0.344 dB *below* the exhaustive search at `qindex` 1 against the sampled estimator's +0.023 dB. `TYPE_GAIN_PROBE_TRUST` shrinks it to seven eighths, chosen where the tuning set's worst frame is lowest, and with it in force the 0.05 dB bound holds over a `13..=16` by `8..=10` region of the `(probe_trust, trust)` plane instead of at one point. The worst frame of the tuning set falls from +1.99% to +1.44%, `scene_edge`'s ceiling *tightens* from 2.5% to 1%, and no bound, ceiling or test was relaxed to get there. The residual 0.2 dB the DCT-only ranking carries at `qindex` 1 is measured to be none of these constants' to fix: probing *more* blocks makes it monotonically worse - -0.344 dB at two probes, -0.460 dB at six - while the candidate reduction falls under the 4x the bound requires, so a sharper estimate of the same ratio produces a worse size ranking. That is the extrapolation model, which assumes the type search's gain scales with a trial's searched cost and so over-credits the smallest size where every block is coded; replacing it is #349, and until then these are shrinkages against a model error rather than a sharper estimator. Two structural repairs were measured and rejected on the way, and both are on the record as sweeps: more probes, and removing the probing asymmetry altogether, which costs the tuning set's worst frame between +6.4% and +37.9%.

- Establish what an AV1 transform-size trial would have to reconstruct for its ranking to be the emitting pass's own, and record that it cannot be afforded. #299 corrected the rate model and #343 re-derived the calibration on top of it, and about 0.2 dB of size-ranking error survived both at `base_q_idx` 1; #349 crossed every shape of *credit* that could be given to a probe's measurement and moved not one size decision. The residual is in what a size trial **is**. A trial codes its blocks with the type set's `DCT_DCT` and probes a sample of them purely to measure - the block keeps DCT's result, so the trial's cost and coefficient contexts are a DCT-only trial's - while the emitting pass writes the type its own search picks and reconstructs from it. The two rank different encodes, and no scalar correction applied on top of a cost measured in the wrong contexts can reach that. The new `with_context_consistent_trials` removes the counterfactual and nothing else: every block of every size candidate runs the full type set and *keeps* the winner, with no correction afterwards. On the 96x80 `test_pattern` that reproduces the exhaustive search's size decisions **exactly** - all 37 coding blocks at `base_q_idx` 1 and every decision it makes at all six quantizers, to identical bytes and 0.000 dB, against the shipped estimator's 32 of 37 and the bare DCT-only ranking's 34 - so the counterfactual is the whole of the ranking error rather than part of it. It also cannot ship: it is the exhaustive type search run once per size candidate, buying a candidate reduction of 1.69x-1.93x on that frame where `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` requires 4x, and across the tuning set at 128x96 it collapses to the whole exhaustive search (1.00x) on 30 of 48 frame-and-quantizer pairs and never exceeds 3.78x. `a_context_consistent_size_trial_ranks_like_the_exhaustive_search_and_costs_like_it` asserts both halves, the cost bound in the failing direction so that a future change which does bring it inside 4x is reported rather than missed. `TYPE_GAIN_TRUST` is therefore documented as what it is: a bias, permanently and by construction, damping a measurement of the wrong quantity because damping it costs less than believing it - not an estimator's shrinkage against noise - and it is to be re-derived by re-running `measure_type_gain_memory_against_trust`'s grid rather than reasoned about as a confidence. No shipped search, decision, reconstruction or bitstream changes, and no bound or ceiling was relaxed.

- Re-take the whole x86_64 SSE4.1/AVX2 table in `benches/README.md`, whose figures #261 drew at `e115506f8bf6` on an AMD EPYC 9V74 — before the codegen repair in #337 (issue #336) — and which therefore timed `av1_simd` kernels the compiler had stripped of their instruction set rather than the kernels that exist. Three rounds on a single AMD EPYC 7763 64-Core, elementwise minimum, with `scalar`/`sse4.1`/`avx2` logged in every round, replace it wholesale. Not one row's best arm is below parity now, where the old table recorded `av1_deblock_wide` at 0.13x under `avx2` and `av1_forward_flipadst_16x16` at 0.20x; the largest ratios are now the rows with real vector work — `hevc_encode_*_rgba_to_yuv420` at 6.27x, `av1_deblock` at 6.28x, `av1_forward_dct_4x4` at 5.55x — and `av1_encode_frame_q32` reads 1.49x against a recorded 0.52x, so the guidance that an x86_64 AV1 encoder user pays about twice over for having a vector path is withdrawn: they get about 1.5x back for it. The "Reading the sub-parity rows" discussion built on those figures is replaced, because there are no sub-parity rows left to read: the two rows that sit at parity for a stated reason are `av1_intra_smooth`, whose placeholder `smooth_row_{sse41,avx2}` arms #337 removed, and `av1_encode_stage_wht`, which #337 routes to the scalar reference on x86_64 (#342) so that all three of its arms run the same transform. Documentation only; no crate code changes.

- CI now caches its Rust builds, and stops compiling `wasm-pack` from source to run four commands with it. Every job in `ci.yml` and `docs.yml` started from an empty `target/` and an empty cargo registry on every run, so each of the five of them rebuilt the whole dependency tree before it checked anything - and the `Benchmarks` job rebuilt it under `[profile.bench]`'s `lto = "fat"` and `codegen-units = 1`, which is the slowest build this repository has. Each job gains a `Swatinem/rust-cache` step keyed on the job, the runner, the toolchain and the manifest, so the fat-LTO artifacts and the ordinary ones never share an entry, and a failed run still stores the dependency build it got to. `cargo install wasm-pack --version 0.15.0 --locked` is replaced by the published musl binary of that same tag, which is a download rather than a build of a tool that is not this crate. Superseded pull-request runs are also canceled now: the scarce resource is the runner pool, and a run for a commit that has already been pushed over queues ahead of one somebody is waiting on. `main` pushes and `workflow_dispatch` runs are never canceled, because the benchmark baseline artifact is a chain and a canceled link is a missing comparison for the run after it. `tests/ci_workflows_cache_cargo.rs` asserts every workflow job that invokes cargo carries the cache step, since a job that omits it is only slow, which is the one failure mode CI does not report on its own. No crate code changes, and no check was removed or weakened to make CI faster.
- Scrubbing an example's timeline is interactive rather than a multi-second freeze. #319 moved the native example's drag previews onto a worker thread, but everything else still decoded on the event loop: `PlaybackController::seek` only moves the clock, and the `current_frame` or `present` that follows it decodes forward from the preceding random-access point on whichever thread calls it. The bundled sample codes its 768 frames as a single group of pictures - its `stss` names exactly one sync sample - so committing a scrub decoded every frame from the start of the track on the thread that draws: 3.3 s a quarter of the way along the bar, 8.4 s at the end, against the 30 ms issue #333 asks for. Snapping a preview back to its random-access point, which #319 added to make previews cheap, had nothing to snap to on that sample either - every frame drawn during a drag was frame 0, so the picture never followed the pointer.

  `native_gl` now decodes every frame it draws on one worker thread, playback's included, and the event loop only ever collects what has arrived. The worker walks to the frame under the pointer from that frame's random-access point one frame at a time, publishing each one it passes, so the picture tracks a drag from the first intra picture onwards instead of holding still for the whole span; a newer pointer position redirects the walk, and one the current decode has already passed cancels it rather than being made to wait for a frame that will not be drawn. Playback reads through the same worker behind `PlaybackVideoSource`, so a frame that has not finished decoding is reported as the new `ErrorKind::WouldBlock` and the window keeps the picture it has and asks again on the next redraw - which is what lets playback resume immediately after a seek instead of stalling on the first `present`. Sharing the one reader is also what makes committing a drag free: the drag has already walked the decoder to the frame the commit asks for, so it is a cache hit rather than a second decode of the same hundreds of frames, and the example opens one decode session where it used to open two. On the bundled 1080p sample a scrub now costs the event-loop thread about 10 us and the picture follows within one 60 Hz redraw, against 3.3-8.4 s of frozen window before.

  `WasmVideoStream.get`'s `AbortSignal` now reaches inside the decode instead of only bracketing it. It was checked before and after the call, so a scrub that replaced a request left the decoder finishing the stale one - hundreds of frames of a single group of pictures - before the newest position could start. The signal is bridged to a `CancellationToken` the decode loop checks on every turn, so aborting frees the decoder part-way through. `web_canvas` uses it: a drag aborts the position it is replacing, and a target ahead of the frame on screen is walked to one frame at a time, drawing each, so the picture follows the pointer there too.

- Every AV1 SSE4.1 and AVX2 kernel that the x86_64 baseline recorded *below* the scalar reference was one the compiler had silently stripped of its instruction set, and they are all back above parity. `#[target_feature]` applies to the function it is written on and not to what that function calls, so a generic kernel body is only compiled with the feature enabled when it is inlined into the `#[target_feature]` wrapper `av1_simd`'s dispatch macro generates for it. The large kernels outgrew the inliner's size budget - the deblocking pair and all eleven transform drivers - and each wrapper degenerated into a tail call to a copy built at the target's *baseline* instruction set, where an intrinsic cannot be lowered inline and becomes an out-of-line call through `core::core_arch` with its operand spilled to the stack. `deblock_edge_vertical::<Avx2>` compiled to 961 such calls and not one AVX2 instruction. That is why the failure was x86_64-only and why AVX2 was so much worse than SSE4.1: NEON is in the aarch64 baseline and lowers inline either way, while on x86_64 the baseline is plain `x86-64`, so the SSE2-level operations still inlined and only the genuinely SSE4.1 ones (`pmulld`, `pminsd`, `pmovzxbd`, `packusdw`) became calls, against AVX2 where *every* operation did. Marking the fourteen kernel entry points `#[inline(always)]` - a correctness-of-codegen requirement here, not a speed hint, and documented as one at the dispatch macro - leaves no out-of-line `core_arch` call anywhere in the module. Measured on `ubuntu-latest`, before and after, `sse4.1`/`avx2` against each group's own scalar arm: `av1_deblock` 0.84x/0.24x to 6.73x/7.89x, `av1_deblock_wide` 0.62x/**0.13x** to 2.86x/3.08x, `av1_deblock_boundary` 0.91x/0.22x to 4.63x/4.34x, `av1_deblock_chroma` 0.79x/0.20x to 2.21x/2.37x, `av1_forward_dct_16x16` 0.25x/0.26x to 2.82x/3.06x, `av1_forward_dct_32x32` 0.26x/0.26x to 1.24x/1.55x, `av1_forward_flipadst_16x16` 0.20x/0.23x to 2.66x/2.92x, `av1_inverse_flipadst_16x16` 0.49x/0.49x to 1.44x/1.55x, `av1_inverse_adst_8x8` 0.69x/0.68x to 1.72x/1.43x. Two groups that were already above parity moved with them, because their drivers were outlined too: `av1_forward_dct_8x8` 0.86x to 3.31x/3.66x and `av1_forward_dct_4x4` 1.79x to 6.01x. At whole-frame level `av1_encode_frame_q32` goes 0.52x to 1.43x/1.52x and `av1_encode_frame_q160` 0.48x to 1.42x/1.49x, so an x86_64 user of the AV1 encoder stops paying roughly 2x for having a vector path and starts getting 1.4x back for it. Every kernel is unchanged line for line, `available_isas` still agree bit-for-bit at every pinned instruction set, and no decoded picture or emitted bitstream moves.

  Two rows in that table were not the inlining defect and are handled on their own terms. `av1_intra_smooth` read 0.47x/0.48x on x86_64 and 1.05x on `neon` for *identical arithmetic*: the §7.11.2.6 smooth predictor has no vector kernel, and its three per-instruction-set arms only forwarded to `smooth_row_scalar`. A `#[target_feature]` function can never be inlined into a caller that does not carry the feature, so on x86_64 those placeholders cost a call that could not be merged into the row loop, while on aarch64 the same wrapper adds no feature over the baseline and inlines away - which is the whole of the difference between the two hosts. The arms are removed and `smooth_row` calls the reference directly on every instruction set; a real kernel earns them back. `av1_encode_stage_wht` read 0.67x/0.69x before the repair and 0.67x/0.70x after it, so the forward 4x4 WHT is the one case where the vector form genuinely does not beat what LLVM produces from the scalar reference at `lto = "fat"` / `codegen-units = 1`. Its two passes are fourteen adds, subtracts and shifts of SSE2-baseline operations that LLVM already auto-vectorizes out of `av1_encoder::wht`, and what the kernel adds on top is three `transpose4`s - twenty-four shuffle micro-operations contending for one or two shuffle ports against a scalar loop with no shuffles at all. `av1_simd::fwht4x4` now returns `None` on x86_64 so the dispatch site falls back to that reference, with the reasoning recorded at the site, and the group reads at parity afterwards - 1.30x/1.24x at 320x180 and 1.23x/1.29x at 1080p, which is the same code under all three arms rather than a win. `neon`, where the shuffle issue width is what makes the kernel win 2.72x, keeps it. The whole set was re-confirmed on an AMD EPYC 9V74, the part the sub-parity table was drawn on: `av1_encode_frame_q32` 1.45x/1.54x and `av1_encode_frame_q160` 1.46x/1.54x there, against the 0.52x and 0.48x it recorded.
- Establish whether the calibrated SAO multiplier can price the §8.7.3 per-CTB search, the fixed 2.5x band-syntax charge #274 left in `band_offset_bins`, and record that it cannot. The charge is no longer a factor folded into a bin count: `band_offset_bins` is gone, `band_syntax_bins` in `src/hevc/engine/encoder/recon.rs` counts the five `sao_band_position` bins and the `sao_offset_sign` bins and nothing else, and what they cost is a price the search is handed, the new `SaoLambda`'s `band_q8`, beside the closed-form `mode_q8` every other bin is charged at. That separation is what let the question be measured rather than argued, and the QP 12-51 sweep on both test pictures at both sizes - `sao_sweep`, new and on the record - answers it three ways. Reading the price off the slice-level probe the way `calibrated_sao_lambda_q8` reads the slice-level multiplier lands at 1.1x-1.4x `lambda_q8`, whether the probe is read for its secant out to `sao_bits` or for the steepest thing it can give, the tangent at the picture's own coded point. Below 1.5x the writer accepts a band component at noise 128x96 QP 32 that puts the slice 0.003 dB under its own SAO-off curve, which is `every_accepted_sao_point_sits_on_the_writers_own_curve` failing. At `SAO_LAMBDA_BAND`, the trust bound, band offset is never selected at all and #274's operating points go with it. So the probe's own answer sits below the floor the invariant needs and the charge stays a constant, but a bracketed one: 2.5x is now recorded as sitting inside a measured window of [1.5x, 4x) rather than asserted as the coarse end of #273's departure. A second grid pass was written and rejected on the same evidence - it costs a whole extra §8.7.3 search and slice coding, the price #273 records the probe at, and where it changes the grid at all it changes it into one that breaks the invariant. What the constant stands in for is not a mispriced bit but the slice-level acceptance rule's own precision: it decides these operating points on margins of a few parts in a thousand, and it is not monotone in the grid, so a superset grid measured to be worth its own bits can fail the test its subset passes, because the multiplier is itself a function of the rate being judged. `sao_decision_cost` is unchanged at +11% to +143% of a SAO-off picture, no second pass having been taken, and no SAO decision, reconstructed picture or bitstream changes.
- Price a quantized coefficient in the AV1 encoder's transform search the way §5.11.39 actually codes one, so the size search stops preferring 32x32 for bits it was never charged. `estimate_rate` charged every level `2 + 2 * bit_length(level)`, a logarithmic curve that only matches the coefficient coder in its exp-Golomb tail: below `COEFF_BASE_PLUS_RANGE` a level is carried by a `coeff_base` symbol and up to four `coeff_br` symbols that each carry three more, so the real cost grows *linearly* through the base range where most coefficients on ordinary content sit. §7.12.3's `Dq_Denom` makes every `TX_32X32` level twice a smaller transform's for the same reconstruction, which turned that mismatch into a systematic one: the search bought 32x32's lower distortion at two estimated bits per coefficient when the bitstream was spending far more, and won size searches it should have lost. The estimate now counts the symbols and raw bits the coder writes - base symbol, base-range symbols, golomb tail, sign, and the end-of-block position - which improves the search's rate-distortion at every quantizer measured rather than only where it was failing: on the 96x80 test pattern the exhaustive search gains 0.38 dB at `base_q_idx` 160 and 0.35 dB at 1, and the fast search now matches it exactly at 160 where it previously trailed by 0.06 dB. The size search's two remaining calibration constants are re-derived against the corrected model together, because separately they no longer say anything: most of what read as the sampled estimator mixing regions' statistics was the rate model mispricing the large levels a region boundary produces, so `measure_type_gain_trust` and `measure_type_gain_memory_windows` now both read flat on the tuning set - every frame within 0.63% of the unsampled estimator at every quantizer, unchanged across the whole shrinkage range and across every window from one probe to the whole frame. What still separates them is the two assertions they have to satisfy at once, and a new `measure_type_gain_memory_against_trust` sweeps the pair against both: `TYPE_GAIN_MEMORY` becomes 1 and `TYPE_GAIN_TRUST` 8 - correct a non-probing trial by the freshest measurement at that size and believe half of it - which is the only cell of that 66-cell grid holding both the 0.05 dB distortion bound and the per-frame sampling ceilings. It is a grid search rather than a derivation and both constants now say so, along with the reason it is fragile: with the rate model corrected, the DCT-only trial ranking's own error at `base_q_idx` 1 is about 0.2 dB and no setting of either constant removes it, so which cells clear the bound turns on which way a handful of size decisions fall. Re-deriving that calibration on content that genuinely separates it is tracked separately. No bound was loosened to reach this. The sampling interval comes back to `2` with it: while the rate model mispriced large levels the sampled estimator's own error swamped the sampling rate, which is what let #278 take `8` for the candidate saving and left #323/#329/#332 with no rate-distortion upper bound to hold it by. Priced properly the ordinary bound returns and is sharp - on the 96x80 pattern `2` reconstructs within 0.033 dB of the exhaustive search at its worst quantizer and every longer interval from `3` to `64` sits at 0.203 dB, four times what the shortcuts are allowed - so #332's "nothing left to buy" assertion is replaced by `a_longer_type_gain_sampling_interval_costs_more_distortion_than_the_bound_allows`, which pins the interval by the distortion bound directly. The per-frame ceilings are re-measured at `2` as their own test requires and come out tighter than they were at `8`: the whole tuning set fits under 1% except `scene_edge` at +1.99%, where `bands` had needed 4%. `FIXED_FRAME_DIGESTS` is regenerated for the changed search choices.

- Make the AV1 encoder's non-lossless tile symbols conformant, so an independent decoder reconstructs the picture instead of noise. #211 closed every gap #195 enumerated and got ffmpeg 7.1 (dav1d) past the frame *header* of a non-lossless stream, but the tile layer still desynchronized: every measured configuration either failed outright or reconstructed at roughly 9-14 dB PSNR. Four separate divergences were responsible, and none of them could be caught in-tree because this crate's own decoders made the same assumptions the encoder did. First, §5.11.39 `coeffs` reads `transform_type()` *immediately after* `all_zero` and *before* `eob_pt`; the encoder and both software decoders coded it after the whole coefficient block, so an independent decoder desynchronized on the very first coded transform block of every non-lossless frame. Second, §9.3 derives `tx_depth`'s CDF context from whether the above and left neighbors already carry a transform at least as large as the block's `Max_Tx_Size_Rect`; the encoder and both decoders pinned that index to 0, which is only right for a block with no coded neighbor. Third, §7.12.3's `Dq_Denom[txSz]` divides every dequantized coefficient by 2 for `TX_32X32` and by 4 for `TX_64X64`; `inverse_transform` omitted it, so every 32x32 transform reconstructed at double amplitude. Fourth, the 2-D `IDTX` transform was an unscaled pass-through rather than §7.13.3's scaled identity; that one was diagnosed here but landed separately as #223 while this was in flight. The first three are fixed in the encoder and in both decoders together, and lossless output is unchanged bit-for-bit because it codes no `tx_type`, no `tx_depth`, only `TX_4X4`, and no `IDTX`. `tests/native_av1_encoder.rs` now asserts a real distortion floor against ffmpeg 7.1 across two quantizers, two frame sizes and two content patterns, replacing the header-only assertion that stood in for it. Conformance costs bits at 32x32: because §7.12.3 makes the effective quantizer `q / 2` there, the 96x80 test pattern now encodes to about 15% more bytes at `base_q_idx = 1` and 32% more at the coarsest quantizer, buying the finer quantization the specification asks for.
- The AV1 encoder's per-frame transform-gain ceilings now say what they are. `the_type_gain_sampling_interval_holds_on_content_it_was_not_tuned_on` asserted a rate-distortion ceiling per frame - `bands` 4%, every other frame 1% - against the same estimator probing every size search, and it read as a statement about what each frame's content costs the sampled estimator. #329 measured that it was not: the ceilings were set from the penalties measured *at* `TYPE_GAIN_SAMPLE_INTERVAL = 8`, and across every interval from `2` to `64` only `4` and `8` clear them, the rest exceeding one or more by between +1.05% and +3.27% with *which* frame pays moving between `quadrants`, `smooth` and `mosaic` as the interval changes. Nothing anywhere in that range passes +3.48%, so what the ceilings separate is the sampling phase `8` happens to draw rather than content the estimator handles from content it does not - and they were the thing that would fail first, and misleadingly, if the constant ever moved for an unrelated reason. So they are now an explicit regression pin rather than a content bound: the test is renamed `the_type_gain_per_frame_penalties_are_pinned_at_the_shipped_sampling_interval`, it asserts up front that `TYPE_GAIN_SAMPLE_INTERVAL` is still the `8` the values were fitted at and directs a reader who moves the constant to re-measure them from `measure_type_gain_intervals_past_sixteen` instead of relaxing them, and its doc comment states that the value-fitting is intended and that `bands`'s 4% is what `bands` measured at an interval of `8` and not a property of banded content. The content property is unchanged and still held by `the_type_gain_sampling_intervals_upper_bound_is_what_a_longer_one_buys`, as one `4.0%` bound over the whole swept range, which #329 chose for exactly this reason. No ceiling is weakened, no measurement moves, and nothing in the encoder changes: the same eight frames at 128x96 and 192x160 over the same six quantizers assert the same numbers, `bands` at +3.43% and every other frame at or under +1.27%, and the #278 bounds, the 0.05 dB / 1.5% shortcut bound and the emitted bitstream are all untouched.

- Establish what the encode-side §8.7.3 SAO band-offset search is worth vectorizing, the scalar half #276 left behind the edge-offset search #208 vectorized, and record that it is not worth a kernel. `band_stats` in `src/hevc/engine/encoder/recon.rs` walked every sample of every CTB of every plane inline; it now gathers a row at a time through a new `band_offset_row` dispatch site in `src/hevc/engine/encoder/recon_simd.rs`, so the band search is a named `hevc_recon` dispatch point like the edge search rather than a loop with no seam. Every arm of that site resolves to the scalar reference, which is the measured result and not an omission. The band search is a 32-way scatter, and none of the instruction sets this crate targets has one - masking 32 accumulators per vector costs far more than the four to eight dependent read-modify-writes it would replace, so all that is left to vectorize is the clamp, shift and widened subtraction in front of the scatter. Both shapes that leaves were written and measured on an Apple Silicon host against the scalar reference over L1-resident runs of 16 to 1024 samples, best of interleaved rounds, then measured again from a standalone harness to check the first: classifying into staging buffers and then scattering them read 0.42-1.30x, and classifying and scattering straight out of the vector lanes read 0.44-1.24x. Neither separates from scalar - both straddle 1.00x by less than the spread between repeats of the same measurement on this contended host, so those ranges are noise around parity rather than a win at any run length. The whole-picture `hevc_encode_640x352_reconstruct` group agreed, its NEON arm not improving. Neither kernel was landed, the same call `combine_weighted` got at four lanes. The site is kept rather than inlined so a future AVX-512 kernel, where `vpconflictd` and a real scatter change that arithmetic, has somewhere to go and a bit-exactness harness already pointed at it: the reference is asserted equal under every `simd::set_override` pin at every run length that straddles a vector step, and the whole-reconstruction equality test already covers the SAO decisions it feeds. x86_64 is untimed and tracked separately. No SAO decision, reconstructed picture or bitstream changes.

- Scrubbing the examples' timelines no longer freezes them. Both examples seeked on a bare pointer move, so merely crossing the bar queued one full seek per pointer sample - and in `native_gl` each of those ran `PlaybackController::seek` inline on the event-loop thread, which resets the decoder and then decodes forward from the preceding random-access point, so the window stopped drawing for as long as a whole group of pictures took to decode and the next pointer move queued another one behind it (issue #319). Scrubbing is now click-driven in both: `native_gl` begins a drag on a left button press over the bar and commits on release, with a hover only moving the bar's marker, and `web_canvas` drops its `mousemove` handler and keeps the range input's own `input` event, which already fires on a click and throughout a drag and only then.

  What a drag costs is the other half of it. `native_gl` gains a scrub previewer that owns a second `ExactFrameReader` on a worker thread: the render thread posts the newest pointer position and polls for a completed frame, never waiting on one, and a position the pointer has already moved past is both replaced and canceled part-way through its decode. Each preview is also snapped back to its random-access point, so it decodes one intra picture rather than a group of pictures, and the exact frame is decoded once - when the pointer is released. A pass across the bar therefore performs one seek where it used to perform hundreds, and none of them on the thread that draws. `PlaybackController::pump_audio` is new and public for the same reason: it tops up the audio scheduling window `present` would have without selecting or decoding a video frame, which is what keeps audio playing across a drag now that the render thread is not calling `present`. A backend that will not open a second decode session costs the preview and nothing else - the timeline still seeks on release.
- CI now lints the Windows and macOS native targets, not just Linux. The `native-platforms` matrix job has compiled `cargo check --all-targets --features native` on `windows-latest` and `macos-latest` since #98, so the `cfg(windows)` half of the tree - `src/hevc/windows_mf.rs`, the Windows arm of `src/hevc/nvdec.rs` and the `windows` crate feature list - has been built on every pull request; what it had never been was linted, because `cargo clippy --all-targets --features native -- -D warnings` ran only in the `ubuntu-latest` job, where none of those files compile. That step now runs in the matrix job too, under the same `-D warnings` gate, so a warning that only a platform-specific file can produce fails review rather than waiting for someone to build on that platform by hand. No crate code changes.
- Re-take the whole Coffee Lake column of the `hevc::engine::simd` module table, which #301 recorded from a single `macos-15-intel` draw and #321 found disagreeing with a fresh one in both directions. Five independent draws of the i7-8700B, three runs each, confirm thirteen of the sixteen figures; the two SAO and two deblocking rows widen slightly without changing what they say. Every figure that moved is a `combine_weighted` one, and the AVX2 L1-resident buffer arm moved by more than a factor of two, from a recorded 0.92-0.93x to 1.99-2.18x - level with AMD Zen, and the eight-lane kernel simply halving the four-lane scalar loop it is compared against. The same workflow reproduced the AMD and Emerald Rapids columns on the same day and the same compiler, so it is the recorded Coffee Lake figures that moved and not the harness. Coffee Lake therefore never had an AVX2 `combine_weighted` regression, and the Skylake-family `vpmulld` argument #301 built to explain one is recorded as superseded. No dispatch decision changes: AVX2 `combine_weighted` stays dispatched to unconditionally, now on a unanimous measurement rather than a two-of-three one, and the SSE4.1 combine is confirmed at ~1.00x rather than 0.75x and stays on the scalar reference. The one conclusion corrected is the claim that Coffee Lake reads lower than AMD Zen on everything bounded by vector width, which is not true of the re-taken figures.

- Fix the release-profile test binary aborting at launch on x86_64 macOS with
  `dyld: Library not loaded: @rpath/libswiftCore.dylib`, so
  `cargo test --release --features native --lib` runs on a `macos-15-intel`
  host with no `DYLD_FALLBACK_LIBRARY_PATH` set by the caller - the workaround
  #321 needed to re-measure the Coffee Lake column. The macOS hardware decode
  path links `apple-cf`'s statically-built Swift bridge, which leaves
  `@rpath/libswiftCore.dylib` and twelve sibling references in whatever links
  it. `apple-cf`'s build script does emit `-Wl,-rpath,/usr/lib/swift` for them,
  but `cargo:rustc-link-arg` applies only to the emitting package's own
  binaries, tests, examples, benches and cdylibs and is not passed on to
  dependents, so every `zvidlib` target linked with no `LC_RPATH` at all and
  dyld killed the process before `main`. A `build.rs` re-emits the same rpaths
  for this crate's targets, which is a link-time fix rather than an environment
  variable someone has to remember.

  The missing rpath was never arch-specific - an `aarch64` release test binary
  carries no `LC_RPATH` either, and `otool -L` shows it referencing
  `@rpath/libswiftCore.dylib` exactly as the x86_64 one does. Apple silicon's
  dyld resolves the runtime out of the shared cache regardless, which is the
  whole reason CI's `macos-latest` job stayed green while the Intel column
  could only be measured by hand and by hand meant discovering this. The
  shipped `cdylib` carried the same unresolved reference and is fixed by the
  same change; `macos_swift_runtime_rpath` asserts the baked-in rpath on both
  the test binary and `libzvidlib.dylib`, and `native-platforms` now runs
  `macos-15-intel` alongside `macos-latest` so the arm is covered rather than
  reached by accident.

- Establish why the AV1 encoder's `TYPE_GAIN_SAMPLE_INTERVAL` keeps `TX_4X4` at `4` and `8` but loses it at `3`, `6` and `12` on the 96x80 test pattern, and stop that single frame being the only thing holding the smallest transform. The non-monotone column is not the sampling-rate result it reads as, and it is not the probe-coverage failure it was assumed to be either: 30 of that frame's 37 size searches can reach `TX_4X4` and every interval from `1` to `16` probes between 1 and 30 of them, so the per-size accumulator is populated even at the intervals that lose the size. What differs is *which* coding blocks are sampled, and that decides the outcome because a trial that probed is corrected by its own measurement at full strength while every other trial's correction is shrunk to `TYPE_GAIN_TRUST` sixteenths - eight times weaker than the sixteen-fold extrapolation `TX_4X4` needs. The size is therefore selectable only at a coding block whose own size search probed, and this frame has exactly two of them, at MI `(0, 12)` and `(16, 12)`: `1` and `2` sample both, `4` and `8` sample the first, and `3`, `5`, `6`, `7` and everything from `9` up sample neither. The column is a phase against two search indices, and nothing about a stride sharing a factor with a trials-per-coding-block count. `measure_type_gain_phase_aliasing` is that measurement, printing per interval how many searches could reach each size, how many were probed, and every position that chose `TX_4X4` together with whether its search probed - `true` in every row of every interval and quantizer, which is the mechanism stated as data.

  The sampler is left alone, because the guarantee that would remove the dependence is worth less than it costs. Probing every size search that can reach the smallest transform - the cheapest rule that makes coverage a property of the sampler rather than of the interval's phase, kept as `with_forced_smallest_size_probes` so the rejection stays reproducible - does restore `TX_4X4` at every interval from `1` to `16`, at 28-70% more transform-type candidate evaluations, about 10% more encode time, and *worse* rate-distortion: +12.4% on `smooth` at 640x352 and `base_q_idx` 8, +10.0% at 192x160, +5.0% on `bands`, +1.7% on `scene_edge`, because the un-shrunk own-probe correction overshoots towards the smaller size - the same effect `measure_type_gain_sampling_intervals` already records as the sampled estimator costing less than the unsampled one. What changes instead is what the property rests on: `the_smallest_transform_is_selected_at_every_sampling_interval` asserts the smallest transform is selected at *every* interval from `2` to `16` across nine frame-and-size pairs from 96x80 to 640x352 - a smooth gradient, horizontal bands and four flat quadrants - so a change to superblock traversal, to the partition search, or to which trials are enumerated can move which strides alias on one frame without silently taking the size away. Both #278 bounds and the shipped constant are unchanged and no encode moves: the sampler is untouched outside tests, so the emitted bitstream is byte-identical and `a_fixed_frame_encodes_to_the_same_bytes_on_every_host` passes on its committed digests without regeneration.

- Explain the SSE4.1 `filter_taps` reading that #301 recorded over one long
  L1-resident buffer and could not account for: 1.1-1.3x on AMD Zen but
  0.85-0.86x on an Intel Emerald Rapids Xeon Platinum 8573C, on a kernel that
  reads 1.9-2.0x in the §8.5.3.3.3.2 block path on that same host. The cause is
  the benchmark's scalar baseline, not the kernel and not the hardware. The
  crate sets no `-C target-cpu`, so every host runs the same baseline-`x86-64`
  code and nothing is compiled to AVX-512; what the arm actually compared was
  two different computations. It passed the compile-time literal
  `LUMA_FILTER[2]`, and `filter_taps` is `#[inline]`, so the scalar reference
  inlined into the timing loop with the coefficients known and LLVM folded them:
  the ±1 taps became `paddd`/`psubd`, the 4 taps `pslld $2`, and — the filter
  being symmetric — the `-11` and `40` tap pairs were summed before being
  multiplied, leaving two vector multiplies per four samples instead of eight.
  The SSE4.1 arm calls the shared instantiation, which cannot be specialized
  because §8.5.3.3.3 indexes the filter table by a run-time fractional position,
  so it issues eight `pmulld`. The benchmark now times a second buffer arm with
  the coefficients hidden from the optimizer, which is the kernel-against-kernel
  comparison: across four `ubuntu-latest` draws and a `macos-15-intel` one the
  vector kernels' absolute times are identical between the two arms, and only
  the scalar baseline moves - by 2.4-2.8x on Zen 3, Zen 4, the 8573C itself and
  a Xeon 6973P-C, and not at all on Coffee Lake, whose single shuffle port
  retires the folded loop's shuffle traffic either way. A fresh draw of the
  8573C reproduces #301's number exactly, 0.85x on the folded arm, and reads
  2.33-2.36x on the opaque one. No call shape
  §8.5.3.3.3 issues can reach the folded form, so the SSE4.1 dispatch is
  unchanged and the `hevc::engine::simd` table now carries both arms with the
  cause written down. Re-measurement also moved one recorded number: the Coffee
  Lake SSE4.1 buffer figure reads 0.92-0.94x today rather than the 1.3x #301
  recorded, and the table carries the re-measured value.

- Re-derive the AV1 encoder's `TYPE_GAIN_TRUST` at the transform-size sampling interval of `8` that #278 shipped, having derived it in #281 while the interval was `2`. The two constants are coupled - the interval sets what fraction of size trials read a *remembered* gain ratio rather than probing, and so how much of the search the shrinkage governs - and at an interval of 8 about seven trials in eight read one back against about one in two before, so the value was carrying several times the load it was chosen under. Re-swept over the eight-frame content set at 128x96 and 192x160 and six quantizers, `2` still measures out best and the sweep now covers the shipped interval: it is the lower of the `2..=3` plateau where every frame but `bands` sits at its own minimum, `1` and `0` give up `smooth` by discarding more of the remembered correction than the estimate can spare, and `4` starts trading `smooth` back at both sizes. What moved is the stakes rather than the value - the worst frame reaches +78.70% against the unsampled estimator un-shrunk where it reached +9.32% at the old interval, and the shrinkage takes it to +0.11% - and the cost, which is now nil: 174,638 transform-type candidates against the un-shrunk 181,380, 3.7% fewer where it saved 2.8% before, at 0.5605 s against 0.5615 s, so the +1.3% of encode time the shrinkage used to cost is gone. No constant, ceiling or bitstream changes.
- The negative mean cost against the exhaustive search that `TYPE_GAIN_SAMPLE_INTERVAL` records at every interval past 1 - the sampled estimator reconstructing at better rate-distortion than the same estimator probing every size search - is attributed rather than left as a curiosity: it is the shrinkage, not the sampling. A size trial that probes is corrected in full by its own measurement, so the interval-1 arm is the un-shrunk correction expressed on every trial and is the only trust that arm can express; it measures +0.10% / +0.19% *worse* than the exhaustive search, while the shipped arm measures -0.42% / -0.41% better and the same arm un-shrunk measures +1.69% / +1.67% worse. The unsampled estimator is therefore not a strict upper bound on quality - the correction is a bias on top of a DCT-only ranking, and an over-large bias moves the ranking away from what the exhaustive search would have picked - and `measure_type_gain_trust` now prints the exhaustive comparison beside the penalty so the two effects stay separable.
- Settle the AVX2 §8.5.3.3.4 `combine_weighted` regression that #224 recorded on Intel and could not explain, by measuring it on an Intel core newer than the one that produced it. #224 timed the kernel at 1.4x of scalar in the block path and 2.0-2.2x over an L1-resident buffer on an AMD EPYC-class `ubuntu-latest` runner but 0.93-0.95x and 0.92-0.93x on an Intel Coffee Lake `macos-15-intel` host, kept it dispatched to unconditionally on the strength of those two data points, and left open whether the loss was an Intel property or a Skylake-family one - `vpmulld` throughput changed on Ice Lake, and a Coffee Lake reading cannot tell the two apart. A third host answers it: an Intel Emerald Rapids Xeon Platinum 8573C (family 6 model 207, `sse4_1` + `avx2` + `avx512f`), drawn from the same `ubuntu-latest` pool that also yields the EPYC parts, reads 1.13-1.25x in the block path and 1.5-1.6x over the buffer - the same side of 1.00x as Zen - across four independent runner draws of three best-of-five-interleaved-round runs each. The regression is Skylake-family, not Intel, and the kernel stays dispatched to on every AVX2 host: two of the three microarchitectures measured profit, the third loses a few percent of a kernel that is a small share of §8.5.3.3, and a CPUID split would cost a second dispatch arm to keep bit-exact for one stale core generation. The `hevc::engine::simd` module table now carries three x86_64 columns instead of two vendor columns, with the §8.7.2 deblocking and §8.7.3 SAO rows re-taken on the new host as well (deblock 1.24-1.29x, SAO 4.2-4.5x, both nearer Zen than Coffee Lake), and the dispatch-site comment records the decision and what it now rests on. One row does change side and is called out rather than smoothed over: SSE4.1 `filter_taps` over the long L1-resident buffer reads 0.85x on Emerald Rapids against 1.1-1.3x on Zen and 1.3x on Coffee Lake, but that arm is a microbenchmark of one long run rather than a call shape §8.5.3.3.3 issues, and the same kernel reads 1.9-2.0x in the block path on that host, so no dispatch moves. `every_backend_matches_scalar_*` passes on every backend on the new host. No dispatch, kernel or decoded output changes; this is the measurement and the decision it justifies.
- The native audio output now picks the sample format it opens the default device in, instead of taking whichever configuration the device enumerated first. `DefaultAudioOutput::open` matched a supported output configuration on channel count and sample rate alone and then built a stream only for `f32`, `i16` or `u16`, so a device whose first matching configuration was any other format was refused outright — which is what `cargo run --example native_gl --features native` hit on Windows, where WASAPI leads with `u8` on a device that also offers `f32` (issue #311). Selection is now ranked: the configurations that match the media's rate and channel count are ordered by a preference list headed by `f32`, the format the decoder already holds so the device takes its samples unconverted, and the writer builds a stream for every sample format `cpal` can name rather than three of them. A device is therefore only turned away for a rate or channel count it does not have, and the error for that case now names the formats it did offer. Nothing changes on a host that was already opening in `f32`.

- The HEVC decoder's §8.4.4.1 inter-prediction write-back is no longer a per-sample loop, and the §8.5.3.3 stage attribution it was hiding inside is now three rows rather than one. Issue #189's breakdown put `inter_pred` at a third of decode proper and marked it vectorized, and issue #280 asked why a stage that large and that well covered moved the whole-frame arms so little. It was not a slow kernel. Splitting the profiled scope shows that a third of the stage — `inter_pred_write`, the `Clip1( predSamples + resSamples )` store, plus the §8.5.3.3.2 reference-plane setup around it — reached no vector kernel at all, so no isolated kernel measurement could ever have predicted the stage's ratio: with the kernel at 1.25x and a third of the stage invariant, its ceiling was 1.15x. The write-back was also the cheapest thing there to fix. It called `Picture::set_sample` per output sample, re-resolving the plane and re-deriving its stride every time, and branched on the `Option` residual per sample; resolving the plane once per prediction unit and hoisting that branch out of the row loop leaves two row slices of known equal length that LLVM vectorizes on its own. Measured on 48 frames of the bundled 1920x1080 sample on Apple Silicon, `--release`, minimum of six interleaved rounds per arm: the write-back falls from 1.89 to 0.97 ms/frame on the `neon` arm (1.95x) and 1.84 to 0.98 on `scalar` (1.88x), taking a whole frame from 20.33 to 19.32 ms on `neon` — 5.0% — and 28.10 to 27.23 on `scalar`, and the whole-frame `scalar`-to-`neon` ratio from 1.38x to 1.41x. The arithmetic is unchanged, in `i32`, in the same order, so decoded output is unchanged bit-for-bit; `tests/codec_conformance.rs` passes on its committed per-frame SHA-256 digests without regeneration, which is what says the samples written are the same ones rather than merely similar.

  The other half of the answer is that the `hevc_inter_pred` benchmark was timing the wrong blocks, and it now times the ones a decode runs. It drove a uniform grid of 16x16 bi-predicted *luma-only* blocks; the bundled sample's 48 frames reconstruct 89,213 prediction units over 100,156,544 luma samples that are 62.1% 64x64, 31.1% 32x32, 5.3% 16x16 and 1.4% 8x8 by sample, 38.4% of them uni-predicted, each luma sample bringing half a chroma sample through the §8.5.3.3.3.3 4-tap filter. That mix is now what the group runs, and a test pins it so a schedule that drifted back towards one size would read as a narrower workload rather than a faster kernel. It matters because the 8-tap kernel's margin over the auto-vectorized scalar reference is a function of block size and runs the opposite way to the ticket's assumption — 1.43x at 8x8, 1.25x at 16x16, 1.10x at 32x32, 1.04x at 64x64 — the same effect the `engine::simd` table already records as 1.6-1.9x in the block path against ~1.0x over one long L1-resident buffer, since a 64x64 two-dimensional 8-tap needs a 64x71 intermediate and is the buffer case in all but name. Sample-weighting that sweep predicts 1.07x for the real mix and the rebuilt group measures 1.09x, against the old grid's 1.25x on the same host on the same day; neither uni-prediction nor chroma moves it, so block size accounts for the whole difference. With both accounted for, the isolated group at 1.09x and the in-decode kernel arm at 1.07x agree: the two measurements were consistent and the expectation was wrong.

- Make the native AV1 encoder's serial range coder faster, which is the first change to move the lossless encode end to end. With the §8.3.2 coefficient contexts vectorized, a `sample` profile put 64% of `FrameEncoder::encode` inside `SymbolEncoder::encode_symbol` - and that is serial by construction in the same way the HEVC §9.3.5 CABAC encoder is, so it took the two serial changes the HEVC side had already measured wins from rather than another SIMD dispatch family. First, the bit sink: `src/av1_encoder/symbol.rs` followed `od_ec` in buffering every output byte as a `u16` so a pending carry could live in bit 8, then resolving all of them in a second reverse pass over the whole stream at `finish`. It now normalizes each byte as it arrives - a carry can only sweep the trailing run of `0xFF` bytes, which the encoder tracks, so the sweep is amortized constant time - which halves the sink and drops the pass entirely. Second, the literal-bit runs: coefficient signs, the `eob` extra bits and the exp-Golomb tails were each coded a bin at a time through the generic CDF path. `encode_literal` is now a specialization of the interval update for the one CDF `read_bool` ever uses, where both branches collapse onto the same split point, so a run keeps `low`, `rng` and `cnt` in registers across all of its bits instead of reloading them per bit; and the call sites hand it whole runs, the Golomb tail as a single field because `len - 1` zeros followed by `x` in `len` bits is just `x` written in `2 * len - 1` bits.

  Best of interleaved rounds per arm on an Apple Silicon host, `--release`, five rounds at 640x352 and seven at 1920x1080: `av1_encode_stage_symbol` 2.20 ms to 1.77 ms and 21.4 ms to 16.7 ms, `av1_encode_stage_tile` 36.5 ms to 33.0 ms and 400 ms to 310 ms, `av1_encode_frame_q0` 38.4 ms to 34.9 ms and 442 ms to 318 ms - 1.24x to 1.39x depending on the group and the size, and the whole-frame groups moving with the tile group for the first time. The encoded bitstream is byte-identical: every benchmark group's `bench_across_isas` guard reports the output byte count it reported before, and the encoder's `one_frame_encodes_identically_under_every_instruction_set` and `a_fixed_frame_encodes_to_the_same_bytes_on_every_host` digests are unchanged. The unrolled literal path is asserted byte-identical against the bit-at-a-time reference engine at every run length from 1 to 24 - exhaustively over every value up to 10 bits, sampled with the extremes above that - and again over a 50,000-event stream that interleaves runs with CDF-coded symbols, so the runs are entered at arbitrary coder state rather than only from a fresh encoder. The eager carry sink is asserted against a transcription of `od_ec_enc_done`'s reverse pass over adversarial digit sequences, including a carry sweeping 64 `0xFF` bytes and a carry off the front of the stream that both engines discard. `benches/README.md`'s "Why the tile group barely moves" gains a "What the serial work bought" section, so its 64% figure now reads as the state before this rather than the state now.

- Vectorize the HEVC encoder's lossy reconstruction path. The §8.6.6 add-and-clip of the encode-side reconstruction was only vectorized for the exact-residual (PCM) writer; the quantized residual writer - the path a real encode takes - still wrote back `Clip1(prediction + coded)` one sample at a time through `Picture::set_sample`. `src/hevc/engine/encoder/recon_simd.rs` gains an i32 add-and-clip kernel with SSE4.1, AVX2 and NEON backends dispatching through the existing `hevc_recon` site, and the quantized writer now reconstructs a whole transform-block row per call. The kernels stay in 32-bit lanes because a dequantized residual does not fit the 16-bit lanes the exact-residual kernel uses, so the result is bit-identical to the scalar reference on every instruction set: asserted directly against each backend over every run length that exercises a partial vector and a scalar tail, and end to end by a reconstruction that must come out byte-identical on every instruction set at every QP the round-trip tests cover. `benches/hevc_encode.rs` gains a `*_reconstruct_quantized` arm so the path is measurable, since the existing `*_reconstruct` arm only exercises the exact-residual path. That arm also caught a latent panic in the same writer: §7.3.8.8 transform blocks bottom out at 4x4, but the 4:2:0 chroma half of an asymmetric 16x4 or 16x12 partition measures 8x2 or 8x6 and is not a whole number of them, so the residual loop indexed past the end of the chroma plane on any picture whose mode search picked one. The cause was modeling the transform tree on the prediction partition; §7.3.8.8 hangs it off the coding unit instead, which is why a 16x16 coding unit keeps an 8x8 chroma transform block however its prediction is split. The residual round trip and the §8.6.6 write-back are therefore driven from the coding unit rather than from each partition — one 16x16 luma and two 8x8 chroma transform blocks per CU, tiling it exactly, so no block is ever clipped or zero-padded and none can reach past the end of a plane. The prediction geometry is still each partition's own, gathered into a coding-unit-sized buffer that the residual coding reads whole; a picture is now asserted to reconstruct identically under every partitioning that predicts the same samples, which is the property the per-partition tree did not have.

- Vectorize the native AV1 encoder's §8.3.2 `coeff_base` / `coeff_br` context derivation, the data-parallel half of the coefficient coding loop that `benches/av1_encode.rs` identified as the lossless encoder's remaining hot spot. `src/av1_simd/coeff.rs` is a new SSE4.1/AVX2/NEON dispatch family, registered as the `av1_coeff_ctx` site of `simd::active_by_site()` so `simd::set_override` pins it like every other kernel. It derives a whole transform block's contexts in one pass ahead of the serial symbol loop rather than one position at a time inside it, which is legal because both offset tables reach only down and to the right while the loop walks the up-right diagonal scan backwards - so every neighbor a position consults is already final, or zero past the end-of-block. The levels live in a zero-padded plane whose border is written once per block size, turning each neighbor into an unaligned load with no per-lane bounds branch. Every backend is a lane-by-lane transliteration of the scalar reference, so the encoded bitstream is byte-identical under every instruction set: asserted by the existing `bench_across_isas` guard, by unit tests over every width from 1 to 18 and at 32 and 64 - covering the partial trailing vector at both lane counts - and by a test that replays the incremental derivation the coding loop used to do, for every end-of-block a block can have.

  The measured result is that this was worth less than the issue expected, and the benchmarks now say so rather than leaving it to be re-derived. A new `av1_encode_stage_coeff_ctx` group measures the pass on its own and shows the kernel plainly - 3.05 ms scalar against 1.69 ms NEON at 640x352 on an Apple Silicon host, best of interleaved rounds, 1.8x - but `av1_encode_stage_tile` and `av1_encode_frame_q0` stay within run-to-run noise of their `main` numbers, because the pass is only about 9% of a tile encode. A `sample` profile says where the other 91% is: 9,164 of 14,411 samples inside `FrameEncoder::encode` are in `SymbolEncoder::encode_symbol`. What remains of coefficient coding once the contexts are vectorized is the range coder, which is serial by construction in the same way the HEVC CABAC encoder is, so the remaining AV1 lossless headroom is a serial question - a wider bit sink, unrolled literal-bit runs - and not another dispatch family. `benches/README.md` records that under "Why the tile group barely moves".

- Record what the NVDEC and Media Foundation hardware HEVC decoders cost, or rather why they still cannot be costed. `benches/hevc_hardware.rs` (#170) measures whichever fixed-function backend the host provides, and only its VideoToolbox arm had ever run; the `benches/README.md` section is now a table with one row per measurement run, each naming its host, and both remaining backends were run for on real hosts rather than reasoned about. Neither could be measured, and each row says so with the backend probe's own words: NVDEC on a standard `ubuntu-latest` runner reports `libcuda.so.1: cannot open shared object file` because GitHub's hosted Linux VMs have no attached GPU or driver, and Media Foundation on `windows-latest` reports `D3D11 video decode is unavailable: No such interface supported (0x80004002)` because the image's only display adapter is `Microsoft Hyper-V Video`, which exposes no `ID3D11VideoDevice` for the `D3D_DRIVER_TYPE_HARDWARE` device the backend requires - and `CLSID_MSH265DecoderMFT` is not registered there either, so no software MFT stands in. Both need a host with the hardware; the bench itself needed no changes to establish that, building and skipping cleanly on both platforms as designed. The VideoToolbox side gains the setup-latency columns it never had - 16.7 ms warm per-session, 114 ms cold - measured alongside its own software arm, and the table now carries two VideoToolbox rows whose hardware numbers agree within a few percent while their software numbers differ by 2.5x, which is where the whole spread between the previously recorded ~11x ratio and this run's ~4x lives. The Windows run is also the first time the crate has been compiled and run on Windows at all, since CI has only ever had Linux jobs; the `windows` and `libloading` target dependencies, the Media Foundation backend, and the whole benchmark suite built without a warning.
- Vectorize the two scalar stages that dominate the pure-Rust HEVC encoder's reconstruction pass, and register them as a SIMD dispatch site of their own. `benches/hevc_encode.rs`'s `..._reconstruct` group barely separated across instruction sets because the in-loop filter kernels it calls -- the decoder's, already vectorized -- are a minority of its cost: the §8.6.6 reconstruction loop in `src/hevc/engine/encoder/recon.rs` formed the prediction, differenced it against the source and clipped one sample at a time over every plane of every partition, and `class_offsets`, the encode-side §8.7.3 SAO parameter search, classified every sample of every CTB into a §8.7.3.2 edge category once per candidate edge-offset class -- four full scalar passes over the picture before the filter itself ran. Both now dispatch through a new `src/hevc/engine/encoder/recon_simd.rs` to SSE4.1 or AVX2 on `x86_64`, NEON on `aarch64`, or the portable scalar reference elsewhere, exactly as `rdcost.rs` already did for the distortion metrics. Reaching them needed the surrounding loops restructured, not just their bodies replaced: the prediction of a row is now gathered contiguously once, by both the exact-residual path the kernel then reconstructs whole and the quantized path that transforms it block by block (a plain copy whenever the motion vector keeps the row inside the reference, falling back to the per-sample §8.5.3.3.2 edge clamp only for a row that hangs off an edge) so the add-and-clip is a straight-line run, and the SAO search's per-sample neighbor bounds test is hoisted into a row range, since for a fixed edge-offset class "both neighbors are inside the plane" is a whole-row condition vertically and a contiguous run horizontally. The public `simd::active_by_site()` gains an entry of its own, `hevc_recon`, so `simd::set_override` is observably reaching these kernels and every benchmark group's override guard covers them. Both kernels are asserted bit-exact against the scalar reference on every instruction set the host supports, at every run length that exercises a full vector body, a partial one and the scalar tail, and the whole reconstruction -- including the SAO decisions it signals -- is asserted identical across every available instruction set for both an intra and an inter picture. Nothing about the encoder's output changes; only how fast a reference picture is reconstructed.
- The AV1 encoder's emitting pass no longer reads a transform-type search back from a size trial's probe. The reuse was added earlier in this same unreleased cycle and is measured out and withdrawn here; what remains of it is the shared reconstruct-and-code path the two searches were made to share, which is worth keeping on its own. What killed it is a ceiling rather than a tuning miss, and `measure_probe_reuse_coverage` is the measurement rather than the argument: on the 640x352 frame at `base_q_idx` 32 the emitting pass writes 1,870 transform blocks and only 44 of them run a transform-type search over more than one candidate at all, because the zero-block shortcut decides 1,716 of them outright and every 32x32 block's §5.11.48 reduced set names a single type. Reading a probe back could therefore never have spared more than those 44 blocks - 220 of the frame's 18,957 candidate evaluations, 1.2% - and at `base_q_idx` 160, where every emitted block is 32x32, the ceiling is zero of 220. The cache reached 21 of the 44. The rest of the gap is where the two key sets diverge, which the same measurement classifies: of the 898 distinct blocks probed at 32, 382 are at a position the winning partition emits at a *different* transform size and 495 at a position that is not the start of an emitted block at all, while not one is a prediction mismatch - a probe lands on the first searched block of every trial of every *candidate* coding block, and the emitting pass walks only the winning partition's blocks. Removing it costs the 105 candidate evaluations it was saving at 32 (0.6%, 18,852 back to 18,957) and none at 160, and no wall-clock change this host can resolve: from the minimum of eight interleaved rounds per arm over three sessions, 0.210 s with the reuse against 0.179 s without at 32 and 0.203 s against 0.182 s at 160 - where the two arms evaluate byte-identically the same 17,044 candidates and produce the same 29,005 bytes, so that 10% spread is the noise floor and not a cost either way. The emitted bitstream is unchanged, `a_fixed_frame_encodes_to_the_same_bytes_on_every_host` passing on its committed digests without regeneration, and `FrameEncoder::probed`, `without_probe_reuse` and the probe's whole-set winner are gone with it; a probe measures what the type search is worth at a size and nothing else, which is what it was for.

- The native HEVC encoder can now be given a target bitrate instead of a fixed quantizer, which is what puts its rate-distortion mode decision into production. `native_hevc_video_encoder_factory`'s backend-private configuration gains a third form beside the existing `[]` (lossless PCM) and `[qp]` (lossy at that `SliceQpY`): four big-endian bytes giving a nonzero target in bits a second, so `1_000_000_u32.to_be_bytes()` asks for a megabit a second. The lengths discriminate, and both existing forms are byte-identical to before, because a caller that names a QP is asking for a picture rather than a rate and a caller that configures nothing should not have its output change. `engine/encoder/ratecontrol.rs` is the new piece: a one-step per-picture QP feedback loop over the standard model that a quantizer step doubles the rate every six QP, so the budget the frame duration implies and the bits the *previous* picture actually cost decide the next picture's `SliceQpY`. The writer is intra-only and every access unit an IDR, so there is no frame-type hierarchy to allocate across and no propagation to model; the loop opens on the bits-per-pixel the budget implies, measured against this writer rather than assumed, and moves at most one full rate doubling a picture so a cut cannot slam the quantizer to a limit. It is all integer arithmetic, including the base-2 logarithm, because a QP that landed differently on a different host would make the bitstream unreproducible. The bitrate path codes through `ModeSearch::RateDistortion` — the decision from the previous release that charges each intra candidate for the residual bits it would code, worth 4 to 9 percent at the same QP — which nothing selected before, because saved bits are only worth saving when there is a rate to spend them under; the variant's dead-code exemption is gone with it. A stream settles within 25 percent of its per-picture budget, which is about as tight as an integer QP picked once a picture can promise, and decodes through `native_hevc_video_decoder_factory` like any other.
- Hardware HEVC decoding now reports what it spends on frame readback separately from the fixed-function decode. Every backend — NVDEC, Windows Media Foundation, and VideoToolbox — maps its own surface and converts it to RGBA inside `submit`, so a caller has only ever seen the two as one number, and for a playback pipeline the host round trip is often the part that bounds throughput. `zvidlib::hevc_hardware_readback` (internal and unstable, alongside `hevc_decoder_bench` and `hevc_decode_profile`) charges each delivered frame to two phases: the surface copy that makes the decoded surface CPU-readable — `cuvidMapVideoFrame` plus `cuMemcpyDtoH`, the staging-texture `CopySubresourceRegion` plus `Map`, or `CVPixelBufferLockBaseAddress` — and the NV12-to-RGBA pass over those bytes. `benches/hevc_hardware.rs` gains a `hevc_hardware_readback` group measuring each phase over the same 32-frame window `steady_state` uses, and prints both as ms/frame and as a share of the decode they are part of. The instrumentation is unconditional, two `Instant::now()` reads and a relaxed `fetch_add` per phase per frame, and its accumulators are process-wide atomics rather than thread-locals because NVDEC and VideoToolbox deliver frames from a callback that need not run on the submitting thread. The decoder's public output is unchanged: a zero-copy surface output path was considered and declined — three platform handle types and an NV12 output family whose contracts the crate does not own — with the reasoning recorded in `benches/README.md`.

- The native HEVC encoder's §8.7.3 SAO search now considers band offset (`SaoTypeIdx == 1`) alongside the four §8.7.3.2 edge-offset classes. `engine/encoder/recon.rs::estimate_sao` evaluates all 32 `sao_band_position` candidates per component — the four consecutive bands each taking their own mean error, clamped to the §7.4.9.3 signalable magnitude and signaled with a `sao_offset_sign` each — and scores them against the edge classes and against leaving SAO off under one `D + lambda * R` comparison, so the type is chosen by what it buys net of what it costs. Band offset's own syntax, the five position bins and its signs, is charged at 2.5x the closed-form multiplier, the coarse end of the departure the slice-level calibration measured, because it is rate that multiplier has never been checked against. The §7.4.9.3 chroma inference still holds: Cb and Cr share one type, each carrying its own offsets and, under band offset, its own `sao_band_position`. Band offset reaches the error edge offset cannot — a CTB biased over a *value range* rather than around a local edge — and the writer's §7.3.8.3 band path, previously never exercised, now reaches the bitstream. Measured over the QP 12–51 sweep on both test pictures against the same writer with SAO off: the noise-carrying picture at 64x48 QP 12 gains an operating point the edge-only search declined outright, +0.100 dB for +0.5% of slice, and at 128x96 five points it already took improve for one to eight bytes more — +0.120 dB at QP 12 against +0.106 before, +0.190 at QP 13, +0.167 at QP 14, +0.118 at QP 17 and +0.127 at QP 19. Every other point of the sweep is byte-identical, no point regresses, and every accepted point still sits on or above the SAO-off writer's own rate-distortion curve. Band offset is never selected on the smooth picture at any QP: that content's error is edge-shaped.
- Equal-cost transform and partition decisions in the AV1 encoder are now settled deliberately instead of by table order. The transform-type search compared candidates with a strict `<`, so a block whose best two types scored an identical `sse + lambda * bits` cost kept whichever one the derived transform set happened to list first - measured at exactly zero margin between `ADST_ADST` and `DCT_DCT` on a 4x4 block of the encoder's own test pattern, with a second block only four units away from a tie between `DCT_DCT` and `IDTX`. That was reproducible, but arbitrary: the winner was a property of a table's order rather than of the block, and any one-unit change to either cost silently flipped it. The type search now ranks on a total order over `(cost, symbol)`, breaking a tie towards the smaller `tx_type` symbol - the one the decoder reads earliest in the set and the cheaper of the two to signal - and the transform-size search breaks its own ties towards the largest transform, whose `read_tx_size` depth symbol is likewise the smallest. The partition search already preferred `PARTITION_NONE` on a tie, the cheaper side to signal, and now says so. Emitted bitstreams are unchanged: both tie-breaks were chosen to be the decision the previous candidate order already produced, so no committed digest moves. What changes is that the encoder no longer has a decision that only holds still because a table has not been reordered - the searches are now asserted to encode identically with their candidates evaluated backwards, and the ties that assertion depends on are asserted to actually occur.
- Re-take the HEVC engine's x86_64 SSE4.1 and AVX2 kernel ratios on an Intel host, so the `hevc::engine::simd` per-kernel table no longer speaks for x86_64 from one vendor's readings. The figures #215 recorded all came from an AMD EPYC-class `ubuntu-latest` runner; the same two `#[ignore]`d stage benchmarks have now been run on an Intel Coffee Lake host (`macos-15-intel`, i7-8700B, `sse4_1` + `avx2`, no AVX-512), three runs of best-of-five-interleaved-rounds each, against a same-day AMD control run so the two are compared on the same code. The question the ticket asked - whether the §8.5.3.3.4 `combine_weighted` SSE4.1 kernel, which measured 0.95x of scalar on Zen and is therefore dispatched to the scalar reference, lands on the other side of 1.00x on an Intel core whose `pmulld` behaves differently - is answered no: with the kernel temporarily restored so it could be timed, it read 1.00x in the block path and 0.75x over an L1-resident buffer on Coffee Lake, further below scalar than on Zen rather than above it. That dispatch is confirmed across both vendors and is unchanged, as is every other dispatch decision: no kernel changes which side of 1.00x it is on between the two. What does differ is magnitude, and the table now carries both vendors side by side rather than one: Intel reads materially lower on everything bounded by vector width (§8.7.3 SAO 2.7-3.0x against 4.6-7.4x, AVX2 `filter_taps` over a buffer 1.7-1.8x against 2.5-2.7x, two-dimensional 8-tap luma 1.6-1.9x against 2.1-2.7x) and slightly higher on §8.7.2 deblocking, which is bounded by edge shape instead. The one kernel whose *sign* is vendor-dependent is the AVX2 `combine_weighted`: 1.4x in the block path and 2.0-2.2x on a bare buffer on Zen, but 0.93-0.95x and 0.92-0.93x on Coffee Lake, where a 256-bit `vpmulld` is two uops against the four-lane `pmulld` LLVM auto-vectorizes the scalar loop into. It stays dispatched to unconditionally - the AMD win is large, the Intel cost is a few percent of one kernel, and splitting on a CPUID vendor check would add a second dispatch arm to keep bit-exact for it - and both the module table and the dispatch site now say so rather than leaving the AMD figure to stand for x86_64. No dispatch, kernel or decoded output changes; this is the measurement and what it is recorded against.
- Vectorize the HEVC decoder's 8-bit 4:2:0 YUV-to-RGBA output conversion, which was the largest single stage in a whole-frame decode and the only large one with no vector kernel at all. `picture_to_rgba` applied the fixed BT.601/709 limited-range integer matrix one sample at a time, and the issue #189 stage attribution measured it at a third of everything the whole-frame benchmark groups time - on the path of both `hevc_decode_1080p` and `hevc_decode/<isa>`, so every whole-frame SIMD number the suite reported was diluted by roughly a third for a stage no HEVC kernel touched. The conversion now lives in `src/hevc/color_convert.rs` with SSE4.1, AVX2 and NEON backends beside the scalar reference, dispatched through `zvidlib::simd` like every other kernel family in the crate: `simd::set_override` reaches it and `simd::active_by_site` reports it as `hevc_color_convert`. Each backend computes four (SSE4.1, NEON) or eight (AVX2) pixels at a time in `i32` lanes and writes each pixel's four components as one little-endian `R | G<<8 | B<<16 | 0xFF00_0000` word, so the RGBA interleave costs two shifts and two ORs rather than a byte-level pack, and each row's tail runs the scalar reference. Every backend is bit-exact with that reference - the arithmetic is `i32` throughout in the same order with the same arithmetic `>> 16`, a decoded 8-bit picture's samples are clipped to `0..=255` so no product can reach the scalar path's saturation, and a new test checks all of it across widths that leave a tail for both vector widths and across both chroma column parities. Decoded output is therefore unchanged bit-for-bit. Measured on 48 frames of the bundled 1920x1080 sample on Apple Silicon, `--release`, color conversion falls from 9.86 ms/frame to 1.98 ms/frame (5.0x) and the whole-frame decode from 30.20 ms/frame to 21.39 ms/frame, moving the `scalar`-to-`neon` whole-frame ratio from the ~1.06x that prompted issue #189 to 1.41x. A new per-ISA `hevc_color_convert` criterion group in `benches/hevc_decode.rs` times the stage under the same bit-exactness and per-site override guards as the other `hevc_*` groups, the `Stage::ColorConvert` profiler classification now counts as vectorized, and the breakdown in `benches/README.md` is re-measured with both arms reported side by side.
- `AacSampleReader::get_range` no longer throws away its decoded-packet cache every time a read advances. `ensure_decoded` treated `decoded` as all-or-nothing: any packet missing from the requested window reset the decoder, cleared the map, and re-decoded the window plus `preroll_packets`. Forward playback, which shares almost every packet with the read before it, therefore cost the same per request as a cold seek - about 100 us against about 1.5 us for a range already resident. The reader now tracks the contiguous run of packets the decoder has produced and, when a request starts inside that run or immediately after it, decodes only the access units past its end with no reset and no preroll; cold, backwards, and gapped requests keep the reset-plus-preroll path a real seek needs. Retained packets are bounded by the `Limits` knobs that already govern a decode - at most `max_decode_samples_per_seek` packets holding at most `max_allocation_bytes` of samples - with the packets furthest behind the request evicted first, and the per-read copy now visits only the buffers that overlap the request rather than the whole cache. Measured on an Apple Silicon host with the two bench binaries interleaved, `aac_reader_sequential/forward_walk_stereo_48k` goes from about 300 us to about 28 us per request, which takes a forward read from more expensive than a cold seek to roughly 3x cheaper than one, and `aac_reader_seek/random_seek_preroll_stereo_48k` does not regress. Decoded output is unchanged.

- The native HEVC encoder's lossy residual writer now runs the ITU-T H.265 §8.7.3 sample adaptive offset filter behind the §8.7.2 deblocking pass, in the §8.7.1 order. `engine/encoder/lossy.rs` emits `sample_adaptive_offset_enabled_flag == 1` in the SPS and the `slice_sao_luma_flag` / `slice_sao_chroma_flag` pair in the slice header, and codes the §7.3.8.3 `sao( )` structure per CTB — merge flags, `sao_type_idx`, `sao_offset_abs`, `sao_offset_sign`, `sao_band_position` and `sao_eo_class` — with the §9.3.3 binarizations and §9.3.4.2 contexts the decoder already parses. The parameters come from `engine/encoder/recon.rs::estimate_sao`, which was already there and unused by this writer; it now decides the two chroma components together on one shared class, because §7.4.9.3 infers `SaoTypeIdx[2]` and `SaoEoClass[2]` from cIdx 1 and a Cb and a Cr that picked different classes are not a bitstream. What `write_idr_residual_slice` returns is therefore still exactly what a conforming decoder reconstructs, sample for sample, at every QP, on both the smooth and the noise-carrying test picture.

  SAO is on, and the writer turns it off per slice when it does not pay. Unlike deblocking, which is signaled once in the PPS, SAO costs a `sao( )` structure on every CTB including every CTB it does nothing to, so the decision is taken twice. Per CTB a class is signaled only when the squared error it removes clears the bins it would be coded with, against the same closed-form `rdo::lambda_q8` the mode search uses — inside a picture already committed to the syntax, that is a choice between two codings of one CTB at one QP, which is the trade that multiplier is derived for. Per slice the whole pass is kept only when the error it actually removed clears the bits the whole grid actually costs, and that decision is taken against a multiplier measured off this picture's own rate-distortion curve rather than the closed form: the choice there is between spending bits on SAO and spending the same bits on a finer quantizer, so what the bits are worth is a property of the content, and the closed form misses this picture's own slope by 0.4x to 2.5x over the sweep. `curve_point` codes the same picture one QP finer, `calibrated_sao_lambda_q8` reads off the curve through those two points what the grid's bits are worth, and `keeps_sao` takes that probe only where its answer can still change the decision — outside the band the calibrated multiplier is clamped to, the closed form settles it alone, which over the sweep is half the pictures. When the pass is declined the reconstruction reverts to the deblocked one and both slice flags go out as 0, which §7.3.8.3 reads as "code nothing" and leaves the cost at the two header bits.

  Measured against the same writer with SAO off, at the same QP with the same mode decisions, in whole-picture PSNR and slice bytes over a QP 12 to 51 sweep on both test pictures at 64x48 and 128x96: the pass is taken at 36 of those points and buys +0.07 to +0.89 dB for +0.4% to +13.4% of the slice, including +0.73 dB for +11.4% on smooth content at QP 12 at 64x48 and +0.89 dB for +13.4% at 128x96. At every other point of the sweep the slice-level test declines it and the slice is the deblocked writer's to the byte, or within one byte of it. Every accepted point sits on or above the SAO-off writer's own rate-distortion curve, interpolated in log-rate at the same slice size — from +0.001 dB at the closest to +0.55 dB at the two clear wins. That is what the fixed multiplier could not do: it declined 30 of these points and accepted two others, the noise picture at QP 32, that sat 0.08 and 0.14 dB below that curve. The measurement costs the writer a second decision pass on the pictures where it is taken: the whole SAO stage is 19% to 25% of a picture's encode time where the band settles the decision without a probe, and 127% to 148% where it does not.

  The coding loop is now two passes over the picture rather than one, because §7.3.8.3 puts a CTB's SAO parameters at the head of that CTB's slice data while §8.7.1 only lets them be searched once the whole picture is coded and deblocked: a decision pass searches every coding unit and builds the reconstruction, the filters run, and a bitstream pass codes the recorded decisions with the `sao( )` syntax in front of each. Nothing a decision depends on changes in between — §8.4.4.2.2 intra prediction reads the unfiltered reconstruction, which the decision pass has already built — so the picture that is coded is exactly the picture that was searched, and no coding unit is searched twice.

- Bound the HEVC encoder's `BitWriter::ue`/`se` to the §9.2 `codeNum` cap of `2^32 - 2`, the same cap `BitReader::ue` already enforces with `ExpGolombOverflow`. `ue(u32::MAX)` computed `codeNum + 1 == 2^32` and emitted a 33-bit codeword with a 32-zero prefix - outside the range §9.2 defines and outside what this crate's own reader, or any conforming decoder, reads back - and `se(i32::MIN)` mapped to `2 * 2^31`, which overflowed the `u32` `codeNum` and so wrapped to `0` in release builds, silently writing the wrong value. Both now assert their documented bound (`BitWriter::MAX_UE`, `BitWriter::MIN_SE`/`MAX_SE`) instead, because reaching it is a caller computing a syntax element wrongly rather than bad input data: every `ue(v)` field the HEVC writers emit - parameter-set ids, picture dimensions, reference-list counts - is bounded far below the cap, so no shipped caller's bits move. With `codeNum + 1` now guaranteed to fit `u32`, the 33-bit special case `ue` carried disappears and the codeword is one `put_bits` pair again. Tests pin the boundary in both directions - `2^32 - 2` emits the bit-at-a-time reference codeword and round-trips through `BitReader::ue`, the codeword one past it is what the reader rejects, and `u32::MAX`/`i32::MIN` panic - alongside `se`'s own extremes at `i32::MIN + 1` and `i32::MAX`.

- The native HEVC encoder's lossy residual writer now runs the ITU-T H.265 §8.7.2 in-loop deblocking filter. `engine/encoder/lossy.rs` emits `pps_deblocking_filter_disabled_flag == 0` in the PPS (plus the `slice_loop_filter_across_slices_enabled_flag` §7.3.6.1 requires alongside it), and `engine/encoder/recon.rs` gains `deblock_reconstruction`, which drives the decoder's own §8.7.2 kernels over the writer's reconstruction rather than carrying a second implementation of the filter. The filter runs as one whole-picture pass after the last coding unit is coded, not interleaved into coding order, because §8.4.4.2.2 intra prediction reads its neighboring samples *prior to* the in-loop filter process - the filtered samples are the picture's output, never this picture's own prediction input. What the writer returns is therefore still exactly what a conforming decoder reconstructs, sample for sample, at every QP. Measured against the same writer with the filter off, on the same picture at the same QP, whole-picture PSNR improves by 0.55 to 0.95 dB on smooth 64x48 content (luma 0.39 dB at QP 20, 0.56 dB at QP 26, 0.85 dB at QP 32, 1.01 dB at QP 44) and by up to 1.16 dB at 128x96. On content carrying per-sample noise the §8.7.2.5.3 `d < β` decision correctly declines most edges and the gain falls to 0.01 to 0.29 dB, which is the filter behaving as specified rather than a shortfall. §8.7.3 SAO stays off: it is a per-CTB parameter search plus §7.3.8.3 slice-data syntax, a decision independent of deblocking, and it is tracked separately.

- Recover almost all of what the AV1 encoder's transform-size gain correction cost. That correction keeps the fast size search fair to the smaller transforms by probing one block of a size trial with the whole transform-type set and extrapolating the measured gain over the trial's remaining blocks, and it was paid on every trial of every coding block, whether or not the ranking was ever in doubt. What a probe measures, though, is a ratio between the whole set's cost and DCT's on the same block, and that ratio is a property of the frame's content and its quantizer far more than of the individual block - so it is now measured on a sample of the size searches, one coding block in two, and the blocks in between are corrected by what the frame has already measured at each transform size. The sample is taken per *coding block* rather than per size trial because a block ranks its sizes against each other: correcting one of its trials from a fresh probe and another from a remembered ratio compares two different estimators, and doing that made `TX_4X4` unselectable on the 96x80 test pattern again. A block whose search does probe still uses its own measurement, exactly as every block did before, so sampling every block reproduces the previous encoder bit for bit. Transform-type candidate evaluations on a 640x352 frame fall from 22,837 to 16,065 at `base_q_idx = 32` and from 20,462 to 14,551 at 160, against 14,921 and 13,606 for the same search with the correction removed entirely - 86% of the correction's evaluations at both quantizers, and the frame's coded bytes are identical in all three. In wall-clock terms, from the minimum of eight interleaved rounds per arm of `av1_encode_frame_q{32,160}` at 640x352 on a contended Apple Silicon host, running the shipped search, the previous one, and a correction-free build in the same session: 201/145 ms scalar/neon at q32 and 170/123 ms at q160, against the previous 223/158 ms and 215/151 ms - 1.09-1.26x - and against 194/147 ms and 166/127 ms with no correction at all, which the sampled search is at or inside the noise of in all four groups. The search's own bounds are unchanged and still enforced: `the_search_shortcuts_stay_within_their_rate_and_distortion_bound` holds at 0.05 dB and 1.5%, `non_lossless_frames_round_trip_within_a_distortion_bound` still finds every signalable transform size selected by the shipped search, and `TX_4X4` is still selected on the 96x80 pattern. The emitted bitstream does change on that pattern, so the digests `a_fixed_frame_encodes_to_the_same_bytes_on_every_host` pins are regenerated; lossless (`base_q_idx = 0`) searches nothing and is untouched. The candidate counts and wall-clock figures above were taken at the sampling interval of eight the correction first shipped with, which was chosen on the 96x80 test pattern alone. That interval has since been calibrated against the same estimator probing every size search, on six 192x160 frames whose statistics differ from that pattern - a hard scene edge, four unrelated quadrants, full-range noise, a smooth surface, directional edges, and the pattern itself - and moved from eight to two. Costed in the encoder's own `sse + lambda * bits` at equal quantizer, the worst frame's penalty against the unsampled estimator falls from +78.7% at eight to +44.1% at two, and the mean penalty against the exhaustive search from +1.97% to +1.05%; two spends 155,143 transform-type candidate evaluations across that set against eight's 136,250 and the exhaustive search's 700,004, so the four-fold reduction the shortcuts exist for still holds - at one it would not, with 181,557 - and 7% more encode time. Every worst case is the same frame at the same quantizer, a scene edge whose halves have unrelated statistics, and what is left at two is the estimator mixing regions rather than the sampling rate. The 96x80 pattern cannot see any of this - every interval from one to sixteen lands within 0.03% of the unsampled estimator on it - so `the_type_gain_sampling_interval_holds_on_content_it_was_not_tuned_on` measures the varied set at 128x96 against per-frame ceilings the previous interval of eight exceeds on three of them. That remaining regional error is now addressed as well: the per-size gain a probe measures is a property of the content around the block it was measured on, so accumulating every probe of a size equally over the whole frame lets the far side of a scene edge outvote a block's own neighborhood, and no sampling interval can undo that. Each accumulator is therefore aged by `(n-1)/n` before a new probe joins it, so a probe's weight decays geometrically over the following `n` and - since the size searches that probe are visited in the decoder's superblock raster order - the ratio a block reads back is the one measured around it, following the content across a region boundary within a few coding blocks instead of never. The window is four, chosen over a per-superblock-row reset (too coarse on a small frame, and it drops the correction entirely at the start of each band) and over a per-region ratio (which needs a region map the encoder does not have) by measuring each frame's worst penalty at both 128x96 and 192x160 over the six quantizers: at 192x160 the scene edge falls from +44.1% against the unsampled estimator to +9.3%, and at 128x96 from +30.0% to +2.1%, while `quadrants`, `smooth`, `noise`, `diagonals` and the pattern itself all stay exactly where the frame-wide accumulation left them. Shorter windows start trading that back - two costs `quadrants` +1.5% and one, which remembers only the last probe, costs the pattern +3.1%, a single probe being too noisy to rank a size on - and longer ones give the improvement up, +16.4% at eight and +30.0% at thirty-two. The correction stays cheap: 155,392 transform-type candidate evaluations against the frame-wide accumulation's 155,143, 0.16% more against the exhaustive search's 700,004, and 0.971 s against 0.954 s over that set from the minimum of five interleaved rounds per window, +1.8%. `the_type_gain_sampling_interval_holds_on_content_it_was_not_tuned_on` takes the scene edge's ceiling from 40% to 4% accordingly; the other five frames' ceilings, the 0.05 dB / 1.5% shortcut bound, the size coverage in `non_lossless_frames_round_trip_within_a_distortion_bound` and `TX_4X4` selection on the 96x80 pattern are all unchanged and still hold. What the window left behind was one frame at one size - the scene edge at 192x160, still +9.3% against the unsampled estimator where every other frame was at or under +0.5% - and it turned out not to be a locality failure at all. A per-superblock-column accumulator, whose most recent probes when a superblock starts are the ones directly above it, measures +9.9% on that frame and blends with the running one to +9.3%, and steadying the estimate instead - from one probed block per size trial up to sixteen - leaves it between +9.3% and +9.5% throughout. What the frame's decisions actually show is an over-large correction: the whole penalty sits at one quantizer, where 29 of its 156 transform-size decisions differ from the unsampled estimator's, spread over the entire frame rather than gathered at the boundary, and 27 of the 29 code the block in *smaller* transforms. The correction is the measured gain times the trial's summed searched cost, so it grows with the trial's block count and an inflated gain hands the ranking to the size with more blocks. A trial that probes is still corrected in full by what it measured on its own block; one that reads back a *remembered* ratio is now corrected by an eighth of it, which is what a ratio measured on other blocks is worth. The scene edge falls from +9.3% to +1.3% at 192x160 and from +2.1% to +0.1% at 128x96, `smooth` from +0.5% to +0.1%, `test_pattern` from +0.4% to 0.0%, and no frame at either size regresses; a sixteenth either side of the value changes nothing, discarding the remembered correction entirely gives up `smooth`'s +0.5%, and a quarter starts trading `test_pattern` back. It evaluates 151,019 transform-type candidates against the un-shrunk correction's 155,392, 2.8% fewer, for +1.3% encode time over the six frames at six quantizers - the candidates it stops evaluating are the cheapest ones, being the small transforms it no longer promotes. `the_type_gain_sampling_interval_holds_on_content_it_was_not_tuned_on` now runs at 192x160 as well as 128x96, so the larger frame that carried this is asserted rather than visible only from an `#[ignore]`d sweep, and its ceilings tighten to 2.5% on the scene edge and 1% on every other frame. That window has since been removed, because the shrinkage above made it unmeasurable. `TYPE_GAIN_TRUST` corrects a trial that reads back a *remembered* ratio by an eighth of it, and under that shrinkage every window from two probes to a frame-wide accumulation measures the identical penalty - on the varied set, and on three frames built specifically to separate them: the scene edge's two statistics alternating every sixteen rows, the same two on a 32x32 checkerboard so the boundaries run in both axes rather than only across rows, and a spatial frequency rising continuously across the frame, each at 128x96, 192x160 and 320x256. All fifteen frame-and-size pairs are flat across the windows. The only cell in the sweep that moves at all is a window of one - which remembers a single probe, and is the value the original sweep rejected for costing the 96x80 pattern +3.1% - on one of the fifteen. So the aging is gone and each accumulator is a running sum again, taking `with_type_gain_memory` and the two sweeps that chose the window with it. What that gives back is the arithmetic and nothing else: 151,034 transform-type candidate evaluations across the set at 192x160 against the aged 151,019, 0.01% more, and 0.4371 s against 0.4480 s from the minimum of five interleaved rounds per arm over three sessions - 2.4%, which is inside the 0.441-0.472 s a single session's whole window sweep spans, so this host cannot resolve it as a saving. Nothing else moves: the emitted bitstream is unchanged, with `a_fixed_frame_encodes_to_the_same_bytes_on_every_host` passing on its committed digests without regeneration, and `the_type_gain_sampling_interval_holds_on_content_it_was_not_tuned_on` still measures the scene edge at +0.10% (128x96) and +1.27% (192x160) against the same ceilings, with the 0.05 dB / 1.5% shortcut bound, the size coverage in `non_lossless_frames_round_trip_within_a_distortion_bound` and `TX_4X4` selection on the 96x80 pattern all unchanged. The alternating-band and checkerboard frames join `content_frames` and that assertion at a 1.0% ceiling each - measured at +0.58% and +0.62% - so a correction that needs the frame's content to hold still is now held to content that changes many times and in both directions, not only to content that changes once. The sampling interval itself has now been re-measured against that shrunken estimator, and it moves from two to eight - back to the value the correction first shipped with, for the opposite reason. What kept it at two was accuracy: under the frame-wide accumulation it was calibrated against, the worst frame's penalty against the unsampled estimator ran +44.1% at two and +85.8% at sixteen. `TYPE_GAIN_TRUST` collapsed that column. Across the eight-frame set at both 128x96 and 192x160, every interval from one to sixty-four now lands within +3.5% of the unsampled estimator, and the mean cost against the exhaustive search is *negative* at every interval past one - the sampled estimator reconstructs at slightly better rate-distortion than probing every size search, the probes it skips having been worth less than the shrunken correction standing in for them. What is left is not even monotone, three and four costing more than eight and sixteen do, because at that magnitude which neighborhood a block reads back comes down to where its probes happened to fall. So the interval is chosen on coverage and cost instead, and coverage is what binds it: the per-size correction is what makes `TX_4X4` selectable at all, and on the 96x80 pattern - few enough coding blocks that a long interval never probes a trial carrying the smallest size - sixteen loses the size outright, as do three, six and twelve, which alias against the block raster the sample walks in. Eight is the largest interval that keeps it, and it takes the whole saving available inside that bound: 174,638 transform-type candidate evaluations across the set at 192x160 against two's 203,477 and the exhaustive search's 920,503, 14% fewer for 6% less encode time. The emitted bitstream moves, so the digests `a_fixed_frame_encodes_to_the_same_bytes_on_every_host` pins are regenerated - the 96x80 pattern codes to fewer bytes at three of the six quantizers and the same at two - and `the_type_gain_sampling_interval_holds_on_content_it_was_not_tuned_on` moves two ceilings with the interval: `bands` to 4%, from a measured +3.43% at 128x96, and `scene_edge` down to 1% from +0.20%, the frame that used to set the loosest ceiling here now setting one of the tightest, which is the shrinkage working as intended - what is left to pay for is content that changes faster than the sample can follow, not content that changes once and is then averaged across. A new `the_type_gain_sampling_interval_is_the_longest_that_keeps_tx_4x4` pins the constant from the side that now binds it, asserting that the shipped interval selects the smallest transform and that doubling it does not, so raising it for its candidate count alone fails a test. The 0.05 dB / 1.5% shortcut bound and the four-fold candidate reduction both still hold, the latter more comfortably than before, and the size coverage in `non_lossless_frames_round_trip_within_a_distortion_bound` is unchanged.
- Widen the HEVC encoder's RBSP bit writer and give byte-aligned PCM sample data a path that bypasses the bit accumulator entirely, which makes writing a lossless access unit roughly 23x faster and the raw syntax writer roughly 5.9x faster. `BitWriter::put_bits` walked its field one bit at a time through `put_bit`, so every fixed-length `u(n)` field cost `n` read-modify-write passes over the same trailing byte and a 32-bit field cost 32 of them; it now writes a chunk at a time - whatever fills the trailing partial byte, then whole bytes appended directly, then the remainder as a new partial byte - and `ue(v)` routes its codeword suffix through that path instead of its own bit loop (which every codeword the §9.2 `codeNum` cap permits now fits, so the suffix needs no splitting). `align_zero` stopped writing padding bits at all: partial bytes are pushed zeroed and only ever ORed into, so the padding is already zero and only the bit counter has to move. The second win is the larger one and is not a widening but a bypass - a new `BitWriter::put_bytes` extends the output buffer directly when the writer is already byte-aligned, and §7.3.8.7 `pcm_sample[]` data always is, because `pcm_alignment_zero_bit` immediately precedes it, so a PCM CTB's 16-byte luma rows and 8-byte chroma rows are now a bulk copy rather than 384 trips through the accumulator. Unaligned callers of `put_bytes` still get correct MSB-first packing. This changes throughput and never bits: `tests/hevc_bitstream_byte_identity.rs` pins whole PCM access units at three picture sizes and the raw syntax stream to digests captured from the pre-rewrite writer, and unit tests check the widened `put_bits` against the bit-at-a-time reference it replaced at every field width from 0 to 32 crossed with every starting bit offset, `put_bytes` against the per-byte path aligned and unaligned, and the zero-fill `align_zero` no longer performs. Measured on a contended Apple Silicon host as the best of seven interleaved rounds per arm: `hevc_encode_bitwriter` 3.43 ms -> 0.58 ms and `hevc_encode_640x352_pcm_write` 8.32 ms -> 0.35 ms. Both groups still read identically under every instruction set, which is the expected result rather than a null one - a widening rewrite adds no `simd::active_by_site()` dispatch site, so there is no SIMD axis for it to move on, and `benches/README.md`'s "Where the SIMD axis reads flat" section now says so explicitly and records the scalar speedup separately so a flat SIMD arm is not read as no work having been done.

- Settle whether the HEVC encoder's §9.3.5 CABAC bypass bins are cheaper coded a run at a time than a bin at a time, and record in `benches/README.md` that they are not, correcting the 1.73x that section previously predicted for the change. §9.3.5.5 unrolled over `n` bins is `ivlLow = ( ivlLow << n ) + ivlCurrRange * value` followed by the same carry-controlled emission of the top `n` bits, and that part holds exactly: implemented against the bin-at-a-time engine it is byte-identical and leaves an identical `ivlLow` and `bitsOutstanding` for every run length from 1 to 32 from every primed engine state, and the lossy residual writer's bytes do not move at any QP. It is simply not faster - measured as the best of 25 rounds of the two paths interleaved in one process on an Apple Silicon host, the ratio is 0.91x at a run length of 2, 0.90x at 4, 1.06x at 8, 0.98x at 16 and 0.95x over a mixed 1-16 workload, straddling 1.00 without ever leaving the noise, and batching a whole run's resolved bits into one byte-at-a-time `BitWriter::put_bits` did not move it either. What a bypass bin costs is the three-way, data-dependent Figure 9-13 decision - emit a bit, emit a carry-resolving bit, or defer one - which the unrolled step still runs once per bin, plus the `put_bit`-at-a-time sink underneath it, so the encoder is unchanged and the reachable headroom is in the bit sink. `benches/hevc_encode.rs` gains the `hevc_encode_cabac_bypass` group and `zvidlib::hevc_encoder_bench::cabac_encode_bypass_runs` behind it, measuring the §9.3.5 encoder over contiguous bypass runs of 1 to 16 bins rather than the single interleaved bins `hevc_encode_cabac` codes - the shape 62% of the lossy residual writer's 1,472,210 bins per access unit actually have, and the group any future attempt at this has to move - run once per instruction set under the same bit-exactness and `active_by_site()` guards as every other per-ISA group, and expected to read flat across them because nothing here is vectorized.
- Add `criterion_baseline.py variance`, which reads the per-group run-to-run spread off a series of stored `main` baselines: for each consecutive pair it takes every benchmark's absolute median delta -- the same quantity the delta report thresholds -- and reports each group's median, p95, worst observation, and the smallest whole 5% step that clears that worst observation. Per group rather than one number for the suite, because a whole-frame 1080p group and a microbenchmark do not share a noise floor and a single global threshold may be the wrong shape for both. Arms that appear or disappear between runs are listed separately instead of being folded in, since a runner pool that stopped offering AVX2 is not a percentage, and a group that does it cannot be gated on at any threshold; the report names the groups whose entire spread fits under a candidate gate, which is the precondition `--fail-on-regression` has been waiting on. Samples below ten pairs mark themselves provisional, because a p95 read off a handful of observations is just the worst thing seen so far. The 15% threshold is unchanged and still uncalibrated: the timed job that stores baselines landed alongside the delta report, so no run of consecutive `main` baselines exists to calibrate against yet, and `benches/README.md` now says so plainly and documents the one command that does the calibration once they accumulate.
- Run the criterion benchmark suite in CI, with stored baselines and a per-group delta report. `cargo bench --benches --no-run` now runs on every pull request across all seven bench targets: one build, no measurement, guarding against the way benchmark suites usually die - the bench code stops compiling against the crate and nobody notices for months. Timed runs happen only on `main` pushes and `workflow_dispatch`, because GitHub's shared runners vary between two runs of the same commit by far more than the regressions worth catching, and a PR check that fails on noise gets disabled rather than fixed. Each timed run measures the full suite -- every `[[bench]]` target, not one of them, since naming a single target would let the other six rot unnoticed -- including the opt-in 1080p groups, reduces `target/criterion/` to one small JSON baseline, and diffs it against the newest baseline artifact from a previous `main` run, writing a per-group table of criterion's median point estimate to the job summary. Anything past a deliberately loose 15% threshold is flagged there rather than failing the job: the suite's real run-to-run variance on the runner pool is not known yet, and a threshold guessed tighter than the noise floor produces false regressions immediately. The job also lifts `zvidlib::simd::available()`, the widest detected instruction set, and `active_by_site()` into its summary, which every bench target now prints before timing anything through the shared `log_host_isas` group - `bench_across_isas` runs one arm per available instruction set, so on a runner without AVX2 the `avx2` arm is absent rather than silently reporting scalar numbers under a vector label, and an arm that vanished because the runner pool changed otherwise looks identical to one that never existed. `benches/README.md` gains a committed baseline table of scalar versus each instruction set, per group and per codec, with the measuring host's CPU named, since a benchmark number without a stated CPU is not comparable to anything. That table is generated by the same script rather than hand-typed (`criterion_baseline.py table`), from the elementwise minimum across several rounds -- contention only ever makes a measurement slower, so the fastest observation of an arm is the closest any round got to an uncontended one. On an Apple M1 it puts 53 groups on the record, from the AV1 forward 4x4 DCT at 6.46x over its scalar arm down to a handful of arms sitting at or just below parity. The table is stamped with the commit it was measured at, because kernels land often enough that a table without one cannot be told from a stale one. Committing it also settled a question a one-off measurement would have gotten wrong: three independent measurement sets put `hevc_intra_pred` at 0.62x, then 1.04x, then 1.09x of its scalar arm with the kernel unchanged, and `av1_intra_paeth` and `av1_forward_dct_32x32` walked from 0.78x to 0.98x and 0.95x the same way -- what moved was the load average on the measuring host, not the code. On this host no arm is reliably below parity except the ones with no vector kernel at all, and the near-parity rest is the auto-vectorization story this crate already documents. That is also why the CI threshold is loose, compares medians rather than means, and reports rather than fails: a shared runner is a noisier host than this one, not a quieter one.
- Cut the AV1 encoder's non-lossless per-frame cost by 2.5-2.9x at `base_q_idx = 32` and 3.9-5.6x at `base_q_idx = 160`, by taking three pieces of work out of the mode/size/type search that the search's own cost function shows cannot change its answer, and one that changes it only marginally. The search minimizes `sse + lambda * bits` over partitions, transform sizes and transform types, and `benches/av1_encode.rs` now has whole-frame `av1_encode_frame_q{0,32,160}` groups (640x352 by default, 1920x1080 behind `ZVIDLIB_BENCH_LARGE=1`) that measure it end to end rather than by inspection, alongside the existing forward-transform kernel groups. What they show is that the cost is candidate *count*, not per-candidate work: a 640x352 frame at `base_q_idx = 32` evaluated 158,965 transform-type candidates - a forward transform, quantize, dequantize, inverse transform and rate estimate each - for a frame that finally writes a few thousand blocks. First, the partition and transform-size decisions were recomputed once per level of the partition tree: `decide_split` trial-codes the whole block and all four subtrees, and then the emitting pass ran the identical search again from the identical state, at every level. Both decisions are now memoized per `(block size, MI position)`, which is exact - a block is only ever searched from one encoder state per frame, because every trial rolls the state back with the same snapshot the emitting pass then replays from - and it alone leaves the output bit-for-bit identical. Second, a block whose residual energy plus the one `all_zero` bit already costs less than the cheapest block that codes any coefficient at all (`sse + lambda < 7 * lambda`) is now written as an all-zero block without running a single transform, which is a consequence of the cost function rather than an approximation of it, and is most of a flat picture. Third, `decide_split` returns early when the unsplit cost is already at or below the header charge a split would pay, since a subtree cost is a sum of squared errors and positive bit counts and so can never be negative. Fourth and last, the trials that rank *sizes* and *partitions* now score each block on the transform set's DCT alone instead of on all five types of `TX_SET_INTRA_2`; the type each block finally writes is still chosen by the full search on the emitting pass. That fourth one is the only approximation, and it is bounded: candidate evaluations fall about 10.6x (158,965 to 14,921 at 640x352, `base_q_idx = 32`), the stream is byte-for-byte unchanged at `base_q_idx` 1, 8, 32, 80 and 160 on that frame and 1.2% *smaller* at 200, and on the smaller 96x80 pattern the worst case across those quantizers is 0.8% more bytes reconstructing 0.13 dB better. The one behavioral change is that the shipped search no longer selects `TX_4X4`, whose wins came from exactly the per-block type search the trials no longer run; the emitting path is unchanged and still writes every signalable size, which is now asserted against the exhaustive search the shortcut stands in for. Lossless (`base_q_idx = 0`) is untouched: it searches nothing, its code path is unchanged, and its output is unchanged. The speedups above are the minimum of three interleaved runs per arm of `av1_encode_frame_q{32,160}` at 640x352 on an Apple Silicon host under concurrent load (base 952/533 ms scalar/neon at q32 and 1357/667 ms at q160, against 334/212 ms and 243/173 ms); a single run on that host is worth several times its own value in noise, so the ratios come from the interleaved minimums rather than from one pass.
- The native HEVC encoder's lossy writer can now score an intra candidate on the full rate-distortion cost. `engine/encoder/rdo.rs` gains `residual_rate_bits`, which estimates what one transform block's quantized levels cost by running the real §7.3.8.11 `residual_coding( )` walk against a sink that only counts the CABAC bins it is asked to write, and `engine/encoder/lossy.rs` folds that into both the luma and the chroma decision behind the operating point the writer is asked for. The shipped operating point is unchanged and its output is byte-identical: with no bitrate target to hit, the public factory's job at a given QP is still the closest picture, so it charges a candidate for its mode signaling only. The rate-constrained operating point charges the residual too, and on the same picture it codes 4 to 9 percent fewer bytes at the same QP while landing 0.04 to 0.43 dB *above* the fixed-QP writer's own rate-distortion curve at equal rate, measured through `native_hevc_video_decoder_factory`. Nothing outside the tests that measure the two against each other selects it yet, because the encoder has no bitrate target for the saved bits to be spent on.
- The native HEVC encoder's lossy residual writer now chooses its intra prediction mode instead of coding every coding unit as DC. `engine/encoder/rdo.rs` gains `shortlist_intra_luma_modes`, a rough-mode-decision pass that ranks all 35 Table 8-1 luma directions by the prediction's SATD against the mode's own §7.3.8.5 signaling cost; `engine/encoder/lossy.rs` re-scores the four cheapest on what they actually cost after quantization - the squared error of the reconstruction a decoder will hold - and codes the winner per §7.3.8.5, writing `prev_intra_luma_pred_flag` and `mpm_idx` when the mode is in the §8.4.2 candidate list derived from the left coding unit and `rem_intra_luma_pred_mode` when it is not. Chroma is no longer pinned to the luma mode either: all five Table 9-46 `intra_chroma_pred_mode` values are scored on the Cb and Cr pair the single syntax element covers. The reconstruction the writer returns is still the decoder's own output sample for sample, because the mode search predicts from the same partially reconstructed neighbors the block is then coded from. Measured against the DC-only writer at a fixed QP on the same picture, whole-picture PSNR improves by 0.20 to 0.41 dB (luma 0.14 to 0.35 dB, Cb up to 13 dB where the chroma planes do not share luma's orientation) *and* the slice gets 1.5 to 4.8 percent smaller, and the round trip through `native_hevc_video_decoder_factory` gains 0.19 dB at QP 37. The in-loop filters stay neutralized in this change - SAO off in the SPS, deblocking disabled in the PPS - since enabling them is a decision separate from mode search; deblocking is enabled by the entry above.
- Assert that the native AV1 encoder produces a reproducible bitstream, which nothing previously checked. `native_av1_video_encoder_factory` was observed selecting different transform types for the same frame on different machines, and its transform-type search is decided by `sse + lambda * bits` sums that a single-coefficient difference can reorder - every one of those coefficients coming from `av1_encoder::transform::forward_transform` or `av1_intra::inverse_transform`, both of which dispatch on the host's instruction set. Two tests now pin the property from both directions. `one_frame_encodes_identically_under_every_instruction_set` pins each entry of `simd::available()` in turn through the crate-wide `simd::set_override` and asserts the access unit bytes and both searches' `(size, tx_type)` traces are identical across all of them, so the kernels *and* the dispatch around them are covered - a size the vector driver declined on one host and not another would fail it too. `a_fixed_frame_encodes_to_the_same_bytes_on_every_host` pins six committed digests, one per quantizer, because a per-host loop cannot see a difference *between* hosts and the reported divergence was exactly that. No kernel or dispatch divergence was found: the encoder is byte-identical under scalar and NEON on `aarch64`, under scalar and SSE4.1 on `x86_64`, across those two architectures, and across all three CI runners, and every forward and inverse transform entry point instantiates the same 128-bit kernels on AVX2 as on SSE4.1. What the search does contain is an exact tie: on the 96x80 test pattern the smallest emitting-pass margins between a block's best and second-best transform type are 4 and 0, the zero being a 4x4 block that scores `ADST_ADST` and `DCT_DCT` identically and is decided by candidate order under a strict `<` alone. Which type such a block writes was therefore never a robust property to assert, even though the bitstream itself is reproducible; the tie-break rule and the measured margins are now documented where the comparison lives.
- Break the native AV1 encoder's cost down by stage. `benches/av1_encode.rs` gains `av1_encode_stage_{wht,symbol,tile,bitstream}` groups beside its existing whole-frame `av1_encode_frame_q{0,32,160}` groups, measuring the forward 4x4 WHT, symbol coding over the encoder's static CDF tables, whole-tile encoding, and sequence/frame header writing with OBU LEB128 framing - each at 640x352 by default and 1920x1080 behind `ZVIDLIB_BENCH_LARGE=1`, and each run once per instruction set `zvidlib::simd::available()` reports under the same bit-exactness and `active_by_site()` guards as every other per-ISA group. `zvidlib::av1_encoder_bench` is the `#[doc(hidden)]`, internal and unstable per-stage access they need, the AV1 counterpart to `hevc_encoder_bench`. The breakdown is what a whole-frame number cannot show: tile encoding is within a small factor of the whole frame, the WHT and the symbol coder are each an order of magnitude cheaper, and header writing is two to three orders cheaper again - microseconds against a 1080p tile encode's hundreds of milliseconds - so coefficient coding and its context derivation inside `tile.rs`, not the transform, are the next encoder-side vectorization target. The symbol and bitstream arms read identically under every instruction set because those stages are scalar; that flatness is reported rather than omitted, since it is what says vectorizing them is the work that has not been done yet.
- Settle whether the HEVC encoder's §9.3.5 CABAC arithmetic encoder can be made bin-parallel, and record in `benches/README.md` why it stays serial, so `hevc_encode_cabac`'s flat SIMD arm reads as a closed question rather than an open vectorization target. Measured on an Apple Silicon host as the best of nine interleaved rounds per arm, reproduced across three runs: running the shipped engine over the `hevc_encode_cabac` workload with its bit sink progressively removed gives 74.5 Mbin/s as shipped, 84.9 over a word-accumulating sink, 129.8 emitting no bits at all, and 275.5 for the per-context §9.3.4.3.2.2 state transitions alone. That last figure is the ceiling on the whole question - it prices the interval arithmetic, the renormalization and every bit of output as entirely free, which is the most a bin-parallel or speculative formulation could ever deliver, at 3.7x - and what remains at that point is another serial chain, because a context's state after one bin is what the next bin codes against. Ablating the CABAC entry points out of the access-unit writers at 640x352 also corrects the premise the question was filed under: CABAC is 4-10% of the lossless PCM writer, where the other 90%+ is raw sample bytes going through the `put_bit`-at-a-time loop, but 64-66% of the lossy residual writer the encoder gained alongside its public QP control, over 1,472,210 bins per access unit. The stage is therefore worth working on; bin-parallelism is not how. Two exact serial changes take most of the reachable headroom: §9.3.5.5 unrolled over a whole bypass run - `ivlLow = ( ivlLow << n ) + ivlCurrRange * value` and the same carry-controlled emission of the top `n` bits, checked byte-identical against the bin-at-a-time engine for every run length from 1 to 24 and measured 1.73x on a run workload, against the 62% of the lossy writer's bins that are bypass - and widening the bit sink, worth 1.14x for this stage on its own. No encoder or decoder code changes, so every bitstream is byte-for-byte unchanged.
- Make the pure-Rust HEVC encoder's lossy residual path reachable from the public factory. `native_hevc_video_encoder_factory` previously always wrote `pcm_flag == 1` PCM coding units, because `VideoEncoderConfig` carried no way to ask for a quality operating point, leaving the conformant residual writer added alongside it usable only from inside the engine. `VideoEncoderConfig::configuration` now selects the operating point exactly as the native AV1 encoder's `base_q_idx` byte does: an empty configuration is lossless PCM and stays the default, and a single byte carrying `SliceQpY` in `0..=51` routes the encoder through `encode_idr_residual_au` to emit §7.3.8.11 quantized residual at that QP. Lossy output decodes through the crate's own HEVC decoder with distortion that tracks the requested QP, the encoder now carries the residual writer's own reconstruction forward as the next picture's reference instead of rebuilding one from the source, and callers that configure nothing get byte-identical samples and `hvcC` bytes to before. HEVC QP `0` is the finest quantizer step rather than a lossless request, so `vec![0]` still takes the residual path.
- Vectorize the HEVC encoder's RGBA8 to YUV420 input conversion, which every encoded frame pays before mode search and which the encoder benchmarks previously showed reading identically under every instruction set. The per-pixel arithmetic moves out of `hevc::encoder::rgba_to_yuv420` into a new `hevc::engine::encoder::colorconv` module exposing two row kernels - `luma_row` for the BT.601 studio-swing luma of one pixel row, and `chroma_row_pair` for the Cb and Cr of one chroma row, each averaged over the 2x2 source block it subsamples - which dispatch through cached runtime CPU feature detection to SSE4.1 or AVX2 on `x86_64`, NEON on `aarch64`, and the portable scalar reference elsewhere. The kernels keep luma in 16-bit lanes and narrow chroma with a saturating pack, which the BT.601 coefficients make exact rather than approximate: their reachable ranges are precisely the studio-swing ranges the scalar code clamps to (16-235 luma, 16-240 chroma), so saturation *is* the clamp and every vector path stays bit-identical to the scalar one - enabling SIMD changes how fast a frame is converted, never what the encoder codes. Because `Orientation` only decides which source row a destination row reads, a bottom-up frame vectorizes exactly like a top-down one. The conversion registers as `hevc_colorconv`, the encoder's second `simd::active_by_site()` dispatch site after `hevc_rdcost`, so `simd::set_override` pins it like any other kernel and the `..._rgba_to_yuv420` benchmark group now measures a real scalar-vs-vector delta instead of reading flat: on an Apple Silicon host, 357 -> 594 Mpx/s at 1920x1088, where the conversion is memory-bound, and 160-183 -> 640-1688 Mpx/s at 640x352, where the frame stays in cache. Tests drive both kernels against the scalar reference at every width across the vector tail boundaries, over the corners of the RGB cube to prove the clamps stay unreachable, and under every instruction set the host offers. `benches/README.md`'s "Where the SIMD axis reads flat" section now records what is still flat - PCM access-unit writing, CABAC, and the raw bitwriter - and why the remaining two are a widening rewrite and a bin-parallel-algorithm question rather than more vector kernels.
- Widen the x86_64 SSE4.1/AVX2 HEVC inverse-transform butterfly (§8.6.4.2) the same way the aarch64 NEON kernel was widened: a whole transform row is now accumulated in registers in one sweep of the input, dispatched by an exact match on `nTbS`, instead of in 16-lane (AVX2) or 8-lane (SSE) tiles that re-scanned the whole mostly-zero input once per tile. Measured on an AVX2 host, the butterfly on a realistically sparse 32-coefficient column goes from 2.18x to 3.67x scalar on AVX2 and from 1.09x to 2.41x on SSE4.2, and the full §8.6 dequantize-plus-inverse-transform block path at 32x32 goes from 1.75x to 2.43x on AVX2 and from 1.01x — i.e. no better than scalar — to 1.93x on SSE4.2. Decoded output is unchanged: every backend is still asserted bit-exact with the scalar reference.
- Widen the aarch64 NEON HEVC inverse-transform butterfly (§8.6.4.2) so a whole transform row is accumulated in registers in one sweep of the input, instead of in 8-lane tiles that re-scanned the input once per tile. At `nTbS == 32` the old kernel re-read and re-tested every input four times over, which put it *behind* the auto-vectorized scalar reference on a realistically sparse column (0.91x); it is now 3.4x, and the full §8.6 dequantize-plus-inverse-transform block path is ~2x scalar at 32x32 and ~1.7x at 16x16 where it was 1.1x-1.2x. The `hevc_inverse_transform` stage benchmark reports the NEON arm above the scalar arm rather than below it. Decoded output is unchanged: every backend is still asserted bit-exact with the scalar reference.
- Give the pure-Rust HEVC encoder a bitstream writer that codes quantized residual coding units, so it emits lossy streams rather than only `pcm_flag == 1` PCM blocks. `engine/encoder/residual.rs` writes §7.3.8.11 `residual_coding( )` as a direct mirror of the decoder's parser, importing every §9.3.4.2 `ctxInc` derivation from `binarization.rs` rather than restating it, so the two directions cannot drift apart; `engine/encoder/lossy.rs::encode_idr_residual_au` assembles a conformant IDR access unit at a caller-chosen `SliceQpY`, keeping the PCM writer's fixed geometry (one unsplit 16x16 `PART_2Nx2N` intra coding unit per CTB, one 16x16 luma transform block and two 8x8 chroma ones) but with `pcm_flag == 0` and quantized levels. It reconstructs as it codes, since a lossy writer cannot predict from the source it was handed: each block predicts through the decoder's §8.4.4.2 intra DC kernel from the samples reconstructed so far, and its residual comes back through the decoder's own §8.6.2 `residual_block`, so the picture the writer returns is the one a conforming decoder derives from the stream - checked sample for sample at QP 0, 12, 26, 37 and 51. Encode-side reconstruction gains a matching `ReconConfig::quantized_residual` option that round-trips every transform block of every partition through `engine/encoder/transform.rs` and back, so the mode search in `rdo.rs` predicts from a reference that genuinely diverges from the source rather than from a lossless copy of it. The option defaults off and the public `native_hevc_video_encoder_factory` still writes lossless PCM: there is no quality or bitrate control on `VideoEncoderConfig` to select a QP with yet.
- Separate HEVC decode from RGBA output conversion in the whole-frame benchmark groups, so a scalar-versus-SIMD ratio taken off them is a decode ratio. The `hevc_decode/<isa>` and `hevc_decode_1080p` groups time a `submit`-to-frame round trip, which ends in `picture_to_rgba`; the stage attribution added for #189 put that pass at **33.5% of what those groups measure**, with no vector kernel behind it. A third of the measured interval therefore cannot move no matter what any HEVC kernel does, and a reader comparing `hevc_decode/scalar` to `hevc_decode/neon` was reading a ratio whose denominator is a third color conversion. `benches/hevc_decode.rs` now reports both intervals rather than one blended one. `hevc_decode_to_picture/<isa>` is a new whole-frame group that decodes the same access units of the same sample, the same number of frames, through the same `HevcDecoder`, and collects the decoded pictures instead of converting them - it is the group a decode ratio is read off. `hevc_decode` stays exactly as it was, because the round trip is what an application actually pays and dropping it would trade one misleading number for another, and `hevc_decode_1080p` gains a matching `sequential_from_keyframe_to_picture` arm next to its existing reader arm. A new per-stage group, `hevc_color_convert`, times `picture_to_rgba` itself over a full 8-bit 4:2:0 picture, so the conversion is measured directly rather than inferred by subtracting one whole-frame group from another - it has no vector kernel today, so its arms come out equal, which is the finding rather than a null result. The decoder gained the seam this needs: `HevcDecoder`'s access-unit push and its output collection are now separate, `collect_pictures` returns the decoder's own product in presentation order, and `collect` converts what it returns, so the picture-only path and `VideoDecoder::submit` share the same bitstream handling and differ only in what happens to the finished picture - a unit test decodes a generated PCM stream both ways and asserts that converting the collected pictures reproduces `submit`'s frames byte for byte. Both whole-frame groups now identify their output with the same cheap FNV fold, so the interval between them is the conversion rather than an artifact of the guard: `hevc_decode` used to take a `FrameDigest` per frame inside the timed loop, and SHA-256 over an 8 MB RGBA frame cost more than the decode being measured, inflating that group by more than the conversion it was hiding. `benches/README.md` states which group answers which question and why the distinction exists.
- Parse the AV1 frame header's `delta_q_params` bit and carry the specification's real coefficient CDF tables in both software decoders, so a non-lossless AV1 frame is read the way an independent decoder reads it. Three separate gaps sat between this crate and an interoperable non-lossless stream. First, §5.9.17 `delta_q_params` reads `delta_q_present` f(1) for *every* frame with `base_q_idx > 0`, gated on the quantizer alone and not on segmentation; neither `av1_intra_decoder` nor `av1_inter_decoder` read it, so every non-lossless frame header was one bit short from `delta_q_params` onward and each later field was shifted by one - which is why ffmpeg 7.1's dav1d rejects such a frame outright while still parsing the header (`zero_bit out of range: 1, but must be in [0,0]`) rather than mis-decoding it. Both decoders now read the bit, require it to be 0 (no per-block delta-Q is implemented, and §5.9.18 `delta_lf_params` is then absent entirely because it is gated on `delta_q_present`), and a lossless frame still reads no such bit, so existing lossless streams are unchanged bit-for-bit. Second, `av1_cdf` carried only the `qctx = 0`, `txSzCtx = 0` slice of `TXB_SKIP`, `COEFF_BASE`, `COEFF_BASE_EOB`, `COEFF_BR`, `DC_SIGN` and `EOB_EXTRA` - exactly what a lossless `TX_4X4`-only stream reaches and nothing more - while `EOB_PT_64`/`EOB_PT_256`/`EOB_PT_1024` and the `tx_depth` CDFs were invented approximations rather than the specification's defaults. All of these are now the specification's `Default_*_Cdf` tables carried in full, in a new `av1_cdf_tables` module, with their real quantizer-context dimension (`base_q_idx <= 20 / 60 / 120 / else`) and transform-size-context dimension; the decoders select the slice per frame and per transform instead of always using slice 0, and `tx_depth` selects the `Default_Tx_Size_Cdf` category its coding-block size calls for rather than one table for 8x8 and one for everything larger. Every `qctx = 0` / `TX_4X4` slice is pinned against the values the crate carried before, so no lossless stream changes meaning. Third, §8.3.2 `getTXBSkipCtx` returns context 0 outright when the transform covers the whole coding block, without consulting a neighbor; neither decoder implemented that case. It cannot fire on a lossless stream (transforms are all 4x4 while the partition reader never splits below an 8x8 coding block) but fires on nearly every block of a non-lossless one, and both decoders now implement it. The `ext_tx` CDFs are now the specification's `Default_Intra_Ext_Tx_Cdf`/`Default_Inter_Ext_Tx_Cdf` too, carried with their `txSzSqr` and intra-direction dimensions, so no invented probability model is left anywhere in `av1_cdf`. All three fixes land on the encoder as well as on both decoders, since a context or table that disagrees across them desynchronizes the round trip: `av1_encoder` writes `delta_q_present`, selects every coefficient CDF through the same shared accessors rather than through its own `qctx = 0`/`TX_4X4` copies (which are deleted, leaving one source of truth), and derives the same whole-block `getTXBSkipCtx`. ffmpeg 7.1 now parses a non-lossless frame header from this encoder instead of rejecting it, which `a_non_lossless_frame_header_is_accepted_by_independent_ffmpeg` pins. Its *tile* symbols are still not conformant - an independent reconstruction comes back at roughly 10-13 dB PSNR across every quantizer, frame size and content pattern measured, so at least one further context derivation disagrees with the specification - so that test asserts the header stage only and the encoder remains, as documented, a backend whose output is guaranteed interchangeable only in its lossless profile.
- Attribute HEVC decode time to stages, and settle where it actually goes. `cargo run --release --features native --example hevc_decode_profile` decodes the bundled 1080p sample through the ordinary public decoder with a new exclusive-time stage profiler running (`zvidlib::hevc_decode_profile`, instrumented on the decode path itself rather than behind a cargo feature, so what it measures is the build that ships) and prints each stage's share of the total, its share of decode proper, its per-frame cost and whether it reaches a vector kernel. Nested scopes are charged exclusively - the §7.3.8.11 residual parse is subtracted from the §7.3.8 slice-data walk it sits inside rather than counted in both - so the shares sum to the profiled total, and work in no scope is reported as its own `unattributed` row rather than spread across the stages. Profiling is off unless started, costs one thread-local flag read per scope when off, and is a no-op on `wasm32`, where there is no monotonic clock to attribute against. The measured breakdown, recorded in `benches/README.md`, contradicts the standing assumption that entropy decoding is why whole-frame SIMD reads flat: `slice_data_cabac` and `residual_cabac` are together 5.5% of the total and 8.2% of decode proper, while the already-vectorized stages cover 46.3% of the total and 69.6% of decode proper - an Amdahl ceiling of 1.86x that the observed ~1.06x falls well short of rather than being explained by. The largest single item is not decoding at all: the YUV420-to-RGBA `color_convert` pass every whole-frame measurement takes on the way out of the decoder is 33.5% of the total and has no vector kernel, so every whole-frame SIMD number is diluted by roughly a third for a stage no HEVC kernel touches. That, not CABAC, is the next target.
- Give the AV1 forward transforms a caller: `native_av1_video_encoder_factory` grows a non-lossless encode path, so `forward_transform` and its SSE4.1/AVX2/NEON kernels are now reachable from a real bitstream instead of only from tests and the benchmark. The profile is selected by the encoder's backend-private `configuration`, which was previously required to be empty and is now either empty (lossless, unchanged, still the default and still the only output verified against ffmpeg) or a single byte carrying the frame header's `base_q_idx`. A non-lossless frame signals `base_q_idx`, all-zero `loop_filter_params`, and `TX_MODE_SELECT`; each coding block chooses a square transform size through §5.11.16 `read_tx_size`, each transform block chooses a `tx_type` from the set §5.11.47 `get_tx_set` derives for it under `reduced_tx_set = 1` (`TX_SET_INTRA_2`, i.e. `IDTX`, `DCT_DCT`, `ADST_ADST`, `ADST_DCT`, and `DCT_ADST`, below 32x32, and `TX_SET_DCTONLY` from 32x32 up), so the forward ADST kernels are reachable too, and the quantized residual is coefficient-coded with the same §5.11.39 contexts the lossless path already derived, generalized from 4x4 to every square size. Forward quantization is the exact inverse of the `dc_q`/`ac_q` dequantization `av1_intra::inverse_transform` applies, and the encoder dequantizes and inverse-transforms every block it codes, so intra prediction runs off the same reconstruction the decoder builds rather than off the source. Transform size, transform type, and the partition split down to 16x16 are all chosen by minimizing `sse + lambda * bits`. On a 96x80 synthetic frame the encoder now spans roughly 52 dB at 4.8 KB (`base_q_idx = 1`) through 21 dB at 1.0 KB (`base_q_idx = 200`), against 6.3 KB for the lossless path, and a round-trip test asserts a distortion floor and a monotone quality-for-size trade at each step while covering every transform size and type the encoder can emit. The searches are exhaustive rather than early-terminated, so non-lossless encoding is currently tens of times slower than the lossless path (one 1920x1080 frame of the crate's synthetic test pattern took roughly 6.6 s at `base_q_idx = 32` against 0.15 s lossless, in the `dev` profile on an Apple Silicon host); lossless remains the default and is unaffected.
- Record the scope this leaves open: a non-lossless stream from this encoder round-trips through the crate's own AV1 decoder but is not yet interchange-grade. The symbols only a non-lossless frame reads (`eob_pt` above 16 coefficients, `tx_depth`, `ext_tx`) use this crate's placeholder CDFs rather than the specification's default tables, whose coefficient CDFs are additionally indexed by a quantizer context and a transform-size context this crate does not carry; the encoder also omits the `delta_q_present`/`delta_lf_present` bits and the `getTXBSkipCtx` whole-block special case, matching the decoder's parse rather than the specification. ffmpeg's dav1d rejects such a stream while still parsing the frame header (`zero_bit out of range`), which is the missing `delta_q_present` bit. Lossless output is byte-for-byte unchanged.
- Establish what the HEVC engine's x86_64 SSE4.1 and AVX2 kernels are actually worth, the half of #166 that #179 left open, and stop the SSE4.1 §8.5.3.3.4 weighted combine from being slower than the code it replaces. Measured on an AVX2-capable AMD x86_64 host with the two `#[ignore]`d stage benchmarks, each reporting the best of five interleaved rounds: two-dimensional 8-tap luma 2.1-2.3x (SSE4.1) and 2.4-2.7x (AVX2), two-dimensional 4-tap chroma 1.4x and 1.5x, `filter_taps` alone over an L1-resident buffer 1.1-1.3x and 2.5-2.7x, §8.7.3 SAO 4.6-4.8x and 6.3-6.7x, and §8.7.2 deblocking 1.3x on both - identical because a four-row edge segment is exactly one 4-lane vector, so the AVX2 path deliberately runs the same 128-bit kernel. The §8.5.3.3.4 combine was the one kernel behind, and it splits by vector width rather than by architecture: at SSE4.1's four lanes it measured 0.95x of scalar in the block path and level with it on a bare buffer - the same result #179 measured for the four-lane NEON kernel - because one or two multiply-accumulates, a shift and a clamp per sample is exactly what LLVM already vectorizes `combine_weighted_scalar` into under the crate's `lto = "fat"` / `codegen-units = 1` profile. `combine_weighted` therefore now dispatches to the scalar reference on SSE4.1 as it already did on NEON, and its SSE4.1 kernel is gone; the AVX2 kernel is kept and unchanged, since eight lanes is width the auto-vectorization does not reach and it measured 1.4x in the block path and 2.2x on a bare buffer. `filter_taps` keeps its kernels on both instruction sets. `bench_in_loop_filters` now reports one arm per instruction set the host offers rather than only the detected one, which is what makes a separate SSE4.1 reading obtainable on an AVX2 host, and asserts through `zvidlib::simd::active_by_site` that each pin actually reached the in-loop kernels, so a mis-routed override cannot be misread as a kernel that is not faster. The module's per-kernel table now covers x86_64 and aarch64 side by side instead of disclaiming that the x86_64 figures were never taken on x86_64 hardware. Every backend remains bit-exact with scalar and the existing equality tests are unchanged.
- Add the half-identity `V_*`/`H_*` inverse transform kernels, so every entry of every AV1 transform set is now decodable. `Tx1d` gains an `Identity` kernel and `Av1TxType` gains `V_DCT`, `H_DCT`, `V_ADST`, `H_ADST`, `V_FLIPADST` and `H_FLIPADST`; `inverse_transform` runs the identity along the axis the type names and the DCT or ADST butterfly along the other, with the flip where the type calls for one. Until now those types decoded correctly out of `get_tx_set`/`read_tx_type` but had no kernel and were rejected as `Unsupported`, which left `TX_SET_INTRA_1` (4x4/8x8 intra), `TX_SET_INTER_2` (16x16 inter) and especially `TX_SET_INTER_1` (4x4/8x8 inter, ten of whose sixteen entries were unimplemented) only partly decodable, so a conforming stream that picked one failed to decode. The identity pass carries AV1's own identity scale, `sqrt(N / 2)` in the same 14-bit fixed point the butterflies multiply in, because it shares a block with a butterfly pass whose gain it has to match - without it a half-identity block would reconstruct two to four times too small. The 2-D `IDTX` type runs that same scaled identity on both axes and takes the same `transform_shift` as every other type, so it reconstructs at the magnitude a conforming decoder produces rather than at the raw dequantized one, and it dispatches to the vector kernels like the rest instead of taking a short path around them; only the ADST passes still fall back to the DCT above `TX_16X16`, since the identity is defined at every size. The encoder-side `forward_transform` applies the same scale, so a round trip through a half-identity type cancels exactly as it does for the others, and the SSE4.1/AVX2/NEON kernels cover the new types bit-exactly against the scalar path rather than falling back to it. New coverage decodes a bitstream signaling each new type - `V_DCT`/`H_DCT` from `TX_SET_INTRA_1` and `TX_SET_INTER_2`, and all sixteen `TX_SET_INTER_1` entries from an 8x8 inter transform block under `TX_MODE_SELECT` - and checks each reconstructs bit-exactly through the matching kernel and distinguishably from every other type. Decoded output for the checked-in AV1 elementary streams is unchanged: they signal no `tx_type` symbol.
- Select the AV1 luma deblocking filter length at the spec's transform-size thresholds. `av1_filters::filter_length_for_edge` required transforms twice as large as §7.14.5 does before each wide luma filter engaged - 16x16 for the 8-tap filter and 32x32 for the 14-tap - where the spec derives `filterSize` as `Min(16, Min(txDim, prevTxDim))` and §7.14.6 maps `4`/`8`/`>= 16` to `filter4`/`filter8`/`filter14`. An 8x8 transform edge that should take `filter8` was left on the narrow 4-tap filter and a 16x16 edge that should take `filter14` took `filter8`, so wide luma edges were under-smoothed relative to the reference decoder and luma disagreed with the chroma path, which already followed §7.14.5 exactly. Luma now takes the narrow filter at a perpendicular transform dimension of 4, the 8-tap filter at 8, and the 14-tap filter at 16 or more, with 32x32 and larger clamping to the same `filterSize` of 16 as 16x16 rather than being the only sizes that reach `filter14`. Decoded luma output changes for every edge in that range, and the selection is now checked against spec-derived vectors - a step edge deblocked end to end through `deblock_frame` at 8x8 and at 16x16 transform grids, compared against `Round2` sums computed from §7.14.6.3/§7.14.6.4's tap lists rather than from this crate's own tables - on every instruction set the host supports. The wide-filter weights themselves are unchanged.
- Add an encoder-side forward transform and quantization stage to the pure-Rust HEVC encoder (`src/hevc/engine/encoder/transform.rs`), the inverse of the decoder's §8.6.3 scaling and §8.6.4 transformation processes. `forward_transform` is the transpose of the §8.6.4.2 synthesis and covers the 4x4/8x8/16x16/32x32 DCT-II and the 4x4 DST-VII the intra luma path selects; `quantize` inverts the §8.6.3 scaling loop, applying `ScalingFactor` matrices as per-position reciprocals and deriving `qbits` from the same `bdShift` the decoder uses, so a forward-then-inverse pass reproduces its input to within one quantization step. `transform_and_quantize` runs both for a block, and `luma_qp` / `chroma_qp` derive the §8.6.1 quantization parameter (including Table 8-10) the two stages need. The transform reuses the decoder's vectorized butterfly by feeding it the transposed basis; quantization dispatches through a new AVX2 / SSE4.1 / NEON kernel registered as the `hevc_fwd_transform_quant` site in `zvidlib::simd::active_by_site`, so `zvidlib::simd::set_override` reaches it and every vector path is checked bit-exact against the scalar reference.
- Add a `hevc_encode_<size>_fwd_transform_quant` group to `cargo bench --bench hevc_encode`, run once per instruction set `zvidlib::simd::available()` reports, transforming and quantizing the whole picture at all four transform sizes per iteration. The target's `report_absent_stages` note no longer lists forward transform or quantization as unmeasurable; encoder-side reconstruction and in-loop filtering remain the stages the PCM bootstrap writer does not have.
- Decode the full AV1 transform-type signaling (spec §5.11.47 `get_tx_set`, §5.11.48 `read_tx_type`) in both the intra and inter software decoders, so the inverse ADST and flipped-ADST kernels are reachable from a bitstream instead of only through the public `inverse_transform` API. `reduced_tx_set` is now decoded rather than required to be 1, and a transform block selects `TX_SET_INTRA_1`/`TX_SET_INTRA_2` (intra) or `TX_SET_INTER_1`/`TX_SET_INTER_2`/`TX_SET_INTER_3` (inter) from its size, with `TX_SET_DCTONLY` above `TX_32X32` as before; intra blocks also select the `ext_tx` CDF by their `YMode`, as the specification does. A stream signaling `ADST_DCT`, `DCT_ADST`, `ADST_ADST`, `FLIPADST_DCT`, `DCT_FLIPADST`, `FLIPADST_FLIPADST`, `ADST_FLIPADST`, or `FLIPADST_ADST` now reconstructs through the matching kernel. The half-identity `V_*`/`H_*` types the larger sets also contain have no kernel in this crate and remain an explicit `Unsupported` error rather than being silently substituted, as does any ADST above `TX_16X16` (there is no 32-point ADST here). Decoded output for the checked-in AV1 elementary streams is unchanged: they signal no `tx_type` symbol.
- Record that zvidlib ships no audio encoder, and stop describing that as an open question. `AudioEncoder` is a contract with no implementation in the crate -- its only implementors are the pass-through PCM doubles in `tests/indexed_mp4_output.rs` and `benches/audio_mux.rs` -- and the README, `src/codec.rs`, `benches/audio_mux.rs`, and `benches/README.md` each previously left it undecided whether the crate would grow a native AAC-LC encoder, delegate to AudioToolbox/Media Foundation, or leave the trait to platform and browser backends. It leaves it to those backends, deliberately. A pure-Rust AAC-LC encoder is a filter bank, a psychoacoustic model, quantization and rate control, where the thing that has to be defended is output quality rather than throughput, and a mediocre encoder shipped under this crate's name is harder for a caller to route around than no encoder at all; every target already has a good one (`WebCodecs` `AudioEncoder` in browsers, AudioToolbox on macOS, Media Foundation on Windows), and delegating to any single platform encoder is per-platform work that leaves the other platforms uncovered. `MediaOutput` already muxes an audio track given any `AudioEncoder`, so the audio write path is complete up to the codec, which is the piece callers are best positioned to choose. Adding an implementation later stays additive and breaks no caller. The rationale now lives on the trait itself, with matching notes in the README and both benchmark documents.
- Benchmark the pure-Rust HEVC decoder per hot stage, not only end to end. `cargo bench --bench codec -- hevc_` now reports six per-stage criterion groups - §8.5.3.3 inter prediction, §8.4.4.2 intra prediction, §8.7.2 deblocking, §8.7.3 SAO, §8.6 dequantization plus inverse transform, and §9.3.4 CABAC bin decoding - each run once per instruction set the host supports, under the same bit-exactness and per-dispatch-site override guards the existing per-ISA groups use. Before this, a HEVC SIMD change could only be observed at the whole-frame level (`hevc_decode`, which needs the `ZVIDLIB_BENCH_LARGE=1` opt-in and the bundled 1080p sample), so a regression in one kernel was visible but not attributable; the stage groups need neither the opt-in nor the sample and say which kernel moved. CABAC is measured despite having no vector path and not being expected to grow one: the arithmetic decoder is inherently serial, so the fraction of a decode it owns is the Amdahl ceiling on what vectorizing everything else can buy, and that ceiling is only readable next to the other stages in the same report. The synthetic content deliberately mixes textured and flat regions because the wide deblocking filter is gated on the §8.7.2.5.3 flatness check - a purely textured plane would time only the narrow path and quietly under-report the kernel. The stage inputs come from a new narrow public surface, `zvidlib::hevc_decoder_bench`, over the otherwise crate-private HEVC engine, which is what lets an external benchmark crate reach the individual stages at all; its `HevcStageInputs::new` does every allocation and all content generation, so only the kernel under test runs inside a timed loop, and each stage returns an eight-byte fold over its full output rather than the output itself, keeping a multi-megabyte allocation out of the measurement while still failing the bit-exactness guard if any sample diverged. The two unverified performance claims in `Cargo.toml`'s profile comments now cite these benchmarks instead of a one-off measurement.
- Give the pure-Rust HEVC encoder an encode-side reconstruction path, and add the benchmark group that was blocked on it. Until now the encoder predicted from the *source* picture it was handed (`previous_y`), which is only correct while coding is lossless, and `src/hevc/engine/encoder/` had no counterpart to the decoder's `recon.rs`, `deblock.rs` or `sao.rs` at all. The new `engine/encoder/recon.rs` reconstructs every coded block the way a decoder will - form the prediction (from the previous reconstruction at the mode search's motion vector, or the neutral intra reference), code the residual against it, add it back and clip per §8.6.6 - and then runs the §8.7.2 deblocking filter and §8.7.3 SAO over the whole reconstructed picture through the decoder's own kernels, including the §8.7.2.5.4 / §8.7.3.1 PCM suppression map. The encoder keeps that reconstruction as its reference picture, so the RDO search in `rdo.rs` now predicts from what the decoder will hold rather than from what the caller passed in; the two are still identical sample for sample, because the shipped writer codes PCM losslessly with both loop filters neutralized (`pcm_loop_filter_disabled_flag == 1`), and keeping them separate is what makes that stay correct when it stops being true. The SAO stage is a real encoder-side parameter search, not a passthrough: per CTB and per component it picks the §8.7.3.2 edge-offset class whose per-category mean error against the source buys the largest SSE reduction, clamps each offset to the signalable range with the §7.4.9.3 inferred signs, and leaves the CTB off when no class buys anything. `benches/hevc_encode.rs` gains the `..._reconstruct` group (through a new `zvidlib::hevc_encoder_bench::plan_reconstruct` / `reconstruct_encoded_picture` pair that keeps the far more expensive mode search out of the timed loop), running at both benchmarked resolutions once per `simd::available()` instruction set under `bench_across_isas`, and `report_absent_stages` no longer lists reconstruction or in-loop filtering as missing - only the forward transform and quantization, which really do not exist yet. Measured on a heavily contended Apple Silicon host (best of repeated interleaved runs, so treat these as a floor): 640x352 reconstruction 11.2 ms scalar against 9.6 ms NEON, and the 1080p arms did not separate outside the host's noise. The in-loop filter kernels are vectorized, but they are a minority of this group's cost - the per-sample reconstruction loop and the SAO parameter search that precedes the filter are both scalar and dominate it - which is the measurement, and it names the next encoder-side vectorization target.
- Establish what the HEVC engine's aarch64 NEON kernels are actually worth, and stop the §8.5.3.3.4 weighted combine from being slower than the code it replaces. The two `#[ignore]`d stage benchmarks (`hevc::engine::inter_pred`'s `simd_inter_pred_benchmark` and `hevc::engine::simd::in_loop`'s `bench_in_loop_filters`) each timed one pass per backend, which on any machine doing other work swings by more than 2x - enough to report a real speedup as a regression, and the source of the "8-tap luma is 0.94x" reading that prompted this. Both now interleave the backends and report the best of five rounds, and the inter-prediction benchmark gains a second pair of arms that time `filter_taps` and `combine_weighted` alone over an L1-resident buffer, with the per-block `Vec` allocation the §8.5.3.3.3 block walk performs kept out of the measurement - that allocation is identical work on every backend and compresses every block-level ratio towards parity. Measured that way on an Apple Silicon host: two-dimensional 8-tap luma 1.6-1.7x, two-dimensional 4-tap chroma 1.54x, SAO 2.4x, §8.7.2 deblocking 1.3x, and `hevc_decode/neon` 1.0813 s against `hevc_decode/scalar` 1.1504 s (both ~15.9 Mpx/s) for the `hevc_decode/<isa>` arms. The §8.5.3.3.4 combine was the one kernel genuinely behind - 0.91x of scalar in the block path and 0.91x on a bare buffer - so `combine_weighted` now dispatches to the scalar reference on aarch64 and its NEON kernel is gone. That kernel is one or two multiply-accumulates, a shift and a clamp per sample, with no reduction or shuffle a hand-written version can express that the auto-vectorizer cannot; under the crate's `lto = "fat"` / `codegen-units = 1` profile LLVM already vectorizes the scalar loop to four-lane NEON and schedules it better. Widening the kernel to eight and sixteen samples per iteration, and dropping its redundant `#[target_feature(enable = "neon")]`, were both tried and measured slower still. `filter_taps` keeps its NEON kernel: at the 4..16-sample row lengths the block walk actually issues it is 1.6-1.9x scalar, even though it is level with scalar over one long buffer, and the module now documents what each kernel measured. Every backend remains bit-exact with scalar, with the equality tests extended to the lengths that straddle each vector step. x86_64 is unchanged - AVX2 has real width to add over a four-lane auto-vectorization - and untimed on x86_64 hardware, which is tracked separately.
- Add `cargo bench --bench av1_decode`, a criterion suite for the pure-Rust AV1 software decoder that measures whole-frame decode and every hot stage once per instruction set the host supports, and replace the ad-hoc `tests/av1_simd_bench.rs` with it. That file was an `#[ignore]`d integration test that hand-rolled its own timing loops and printed a table: useful input generators, no stored baselines, and nothing a regression could be tracked against. Its generators are now `support::av1_structured_plane`, `support::av1_flat_blocks_plane` and `support::av1_wide_tx_grid` in `benches/support/`, and its measurements are criterion groups, so they record baselines and compare across runs like every other benchmark; the bit-exactness tests it sat beside (`tests/av1_simd_intra.rs`, `src/av1_simd/tests.rs`) are correctness checks and are untouched. The new target covers whole-frame decode through `native_av1_video_decoder_factory` plus the inverse transforms (`av1_inverse_dct_{4x4,8x8,16x16,32x32,64x64}`, `av1_inverse_adst_8x8`, `av1_inverse_flipadst_16x16`), the in-loop filters (`av1_deblock`, `av1_deblock_wide` for the wide 8/14-tap path, `av1_deblock_boundary` for boundary-dominated planes, `av1_cdef`, `av1_wiener`, `av1_self_guided`), inter prediction (`av1_mc_single`, `av1_mc_compound_average`, `av1_mc_blend_mask`), intra prediction (`av1_intra_paeth`, `av1_intra_smooth`, `av1_intra_directional`), arithmetic symbol decode (`av1_entropy_symbol`), and, when it landed, the encoder-side forward transforms (`av1_forward_dct_*`, `av1_forward_adst_*`) that the deleted file had also grown; those are encoder kernels and now live in their own target, `cargo bench --bench av1_encode` (`benches/av1_encode.rs`), with the same block counts, the same coefficient generator and the same per-ISA guards, so the deletion still loses no coverage and the decoder target reports only decoder work. A single `scalar` arm is only meaningful here because AV1's kernels are reached through three independent dispatch sites - `av1_simd`, `av1_mc` and `av1_intra_pred` - so every group runs through the crate-wide `zvidlib::simd::set_override`, and the shared harness asserts both that each site followed the override and that each arm's output is byte-identical to scalar before timing it. Whole-frame decode needs a stream larger than the 17x9 and 16x16 conformance vectors that are checked in, so `support::synthetic_av1_stream` encodes a deterministic 320x180 monochrome sequence with the crate's own AV1 encoder once per process, entirely outside the timed loop; an iteration is decoder work only. `av1_entropy_symbol` is deliberately a null result: the range decoder is serial and has no vector path, so it is the Amdahl ceiling on any whole-frame SIMD win and the number to read from it is its share of `av1_decode_frame`. There is no CDF-adaptation arm because both AV1 decoders in the crate require `disable_cdf_update = 1`, so `src/av1_cdf.rs`'s tables are read but never adapted. Measured with NEON on an Apple Silicon host: full-frame deblocking about 6x over its scalar arm, boundary-dominated deblocking about 5x, self-guided restoration about 3x, single-reference motion compensation about 2.7x, and the wide 8/14-tap deblocking path, CDEF, Wiener restoration, compound motion compensation and the inverse transforms roughly 1.4-2.5x, while intra paeth/smooth prediction come out near parity because LLVM already auto-vectorizes their scalar references under `lto = "fat"` - which is exactly why the harness confirms the override landed through `simd::active_by_site` rather than inferring it from the clock.
- Add an `audio_decode` criterion bench target (`cargo bench --bench audio_decode`) covering the AAC decode path and the exact-range reader layered on it, which the existing suite measured not at all. `NativeAacDecoder::decode` is timed over a fixed run of AAC-LC access units demuxed in setup rather than in the timed loop, in both channel layouts the backend accepts - the bundled `BigBuckBunny.mp4` stereo track and a new two-second mono fixture (`tests/fixtures/codec/aac_lc_mono_48k.m4a`), which together are the whole supported input space, since the backend rejects anything past AAC-LC stereo. `AacSampleReader::get_range` is split into the three groups its `BTreeMap` decoded-packet cache actually makes distinct, because averaging them hides the seek cost entirely: re-reading a resident range (the pure cache-hit path, no decode at all), walking forward through consecutive ranges, and random-access reads that each force a decoder reset plus a preroll re-decode. A fourth group reads across edit-list boundaries and gapless priming/padding trims so the timeline mapping in `AudioTrackTiming` is visible on its own; the mono fixture supplies the real `elst` and priming the bundled sample lacks, and a synthetic multi-edit timeline over the bundled packets supplies boundary crossings between media edits that are far apart in media time. Results are reported as decoded samples per second through criterion's throughput and, from a separate timed pass, as a realtime factor, which is the figure that decides whether playback keeps up (`support::AudioWork`/`report_audio_throughput`). Unlike the video groups these carry no `simd=` tag and no per-instruction-set arms: AAC decoding is delegated to `symphonia-codec-aac`, the crate's process-wide SIMD override does not reach it, and there are no audio SIMD kernels here, so both arms would be the same code reported twice. Measured on an Apple Silicon host (best of repeated runs, the host being shared): the stereo access-unit decode runs at roughly 960x realtime and the mono fixture at roughly 2500x, so raw AAC decode is nowhere near a playback bottleneck. A resident re-read is about 14000x realtime. The forward walk and the random-access seek path both cost about 100 microseconds per 1024-sample request, i.e. the sequential playback case currently costs the same per request as seeking: `ensure_decoded` clears the whole decoded-packet map whenever the requested packets are not all resident, so a request that advances past the previous one discards the cache and re-decodes with preroll instead of extending it. A request straddling an edit boundary costs about 150 microseconds, since it maps to two disjoint media ranges and each one re-decodes.
- Add `benches/audio_mux.rs` (`cargo bench --bench audio_mux`), covering the audio container path on both sides: a whole synchronized `MediaOutput` session (index checking, timeline interval validation, encoder dispatch, muxer writes, the gapless drain, and finalization), `Mp4Muxer` sample-table growth over a long audio-only track at two packet counts an order of magnitude apart, and the read side over the bundled sample's real 48 kHz stereo AAC track - `Mp4Demuxer::open`, `to_encoded_audio_samples`, and `audio_timing`'s priming/padding/edit-list reconstruction. Audio reports on its own scale rather than the pixel one: the new `support::AudioWork`/`report_audio_throughput` set `Throughput::Elements(samples)` and print the sample rate and covered duration, so a rate converts to a factor of realtime and mux, demux, and AAC decode numbers stay directly comparable. The groups run on the detected instruction set only - muxing is table building, not arithmetic over sample arrays, so there is nothing for a vector kernel to do and no scalar/SIMD arms to compare.
- Record, rather than paper over, that **there is no audio encoder in this crate to benchmark**: `AudioEncoder` (`src/codec.rs`) is a trait whose only implementor anywhere in the tree is `PcmFixtureEncoder` in `tests/indexed_mp4_output.rs`, a test double that packages PCM without compressing anything. The new bench target holds codec work at effectively zero through the same kind of bench-local pass-through double, which is exactly what makes its numbers isolate container work; whether the crate should grow a native AAC-LC encoder, delegate to a platform encoder, or leave the trait for platform and web backends to fill is a product decision tracked separately.
- Add a criterion benchmark target for the pure-Rust HEVC encoder (`cargo bench --bench hevc_encode`), measuring whole-frame encode and each pipeline stage separately, once per instruction set the host supports. Whole-frame groups encode a fixed-length synthetic RGBA8 sequence through the public `native_hevc_video_encoder_factory` and report frames/sec and megapixels/sec; nothing is decoded first, so no decoder cost is folded into an encoder number. Per-stage groups cover mode search / RDO with and without a reference picture, whole-picture access-unit writing (parameter sets, slice header, CABAC-coded CU syntax and PCM samples), the §9.3.5 arithmetic encoder and the raw `ue(v)`/`se(v)` bitwriter in isolation, and the RGBA8-to-YUV420 input conversion - so the mode-search cost, which dominates everything else by an order of magnitude, is not mistaken for bitstream-writing cost. Both resolutions the encoder can actually take are covered: 640x352 always and 1920x1088 behind `ZVIDLIB_BENCH_LARGE=1` (the PCM writer requires dimensions divisible by 16, so the nominal 640x360 and 1920x1080 are not encodable). Each group runs through the same `bench_across_isas` guards as the decode-side groups, asserting through `simd::active_by_site()` that the override reached every dispatch family and that every arm's bytes are identical to scalar's before timing it. Two results the suite is meant to record: the encoder's *only* SIMD dispatch family is `hevc_rdcost`, the SAD and SATD distortion metrics the mode search calls, so bitstream writing, CABAC and color conversion have no vector path and read flat across arms - that is the measurement, not a broken bench, and it says the next encoder-side vectorization targets are entropy coding and color conversion. And the encoder is still a lossless PCM bootstrap writer, so it has no forward transform, no quantization, and no encoder-side reconstruction or in-loop filtering to measure at all; the target prints that on every run so a missing group is never read as a stage that costs nothing. Measured on an Apple Silicon host, scalar to NEON: mode search 2.1-3.6x (intra) and 2.4-3.5x (inter) across the two resolutions, carrying whole-frame encode 2.1x (640x352, 2.5 -> 5.2 Mpx/s) and 2.6x (1920x1088, 2.0 -> 5.3 Mpx/s) with it, while whole-picture bitstream writing (19.5 -> 19.3 Mpx/s at 1920x1088), the CABAC engine (106 -> 102 million bins/sec) and the color conversion read flat, as expected for stages with no vector path. Mode search is also where the time goes: at 1920x1088 it is ~0.83s of a ~1.05s scalar frame, against ~0.11s for writing the whole access unit and ~0.01s for the color conversion. `zvidlib::hevc_encoder_bench` is the `#[doc(hidden)]`, explicitly unstable surface the per-stage groups reach the crate-private encoder through; see `benches/README.md`.
- Benchmark the platform hardware HEVC decoders (`cargo bench --bench hevc_hardware`) against the pure-Rust software decoder on the bundled 1920x1080 sample, so the cost of the fallback path is a measured number per platform rather than an assumption. The group runs on whichever fixed-function backend `native_hevc_video_decoder_factory` finds - NVDEC, Windows Media Foundation, or VideoToolbox - and reports frames per second and megapixels per second on the same scale as the software groups. Session setup is a separate benchmark from throughput rather than an average of the two: a backend pays a real one-time cost for a CUDA context and parser, an MFT plus its D3D11 device, or a VideoToolbox decompression session, and folding it into a throughput figure would both understate the throughput a playback pipeline actually sees and hide a latency a seek-heavy caller pays on every reset, so `session_setup_to_first_frame` times construction through the first delivered frame while `steady_state` starts its clock only once that frame is out (both through `Bencher::iter_custom`). Both the hardware and the software arm decode the same 32-frame window, since the sample's frames are not equally expensive and arms measured over different counts would not produce a ratio. Unlike the rest of the suite there are no scalar/SIMD arms and no `simd=on`/`simd=off` tag on the hardware group: these are opaque drivers that `zvidlib::simd`'s process-wide override does not reach, so those arms would differ only by noise. There is likewise no separate frame-readback arm, because no backend exposes one - `VideoDecoder` returns a host-side `VideoFrame`, the configuration only accepts `PixelFormat::Rgba8`, and each backend maps its surface and converts to RGBA inside `submit` - so the group reports the copy as inseparable from decode instead of reporting a reimplemented stand-in. With no hardware decoder at all the group prints why and returns rather than failing, the same policy as the `#[ignore]`d `tests/native_hevc_hardware.rs`, so `cargo bench` still runs on a dev box without one; the software comparison arm sits behind the existing `ZVIDLIB_BENCH_LARGE=1` opt-in like every other group that puts the 1080p sample through the software decoder. Measured on an Apple Silicon host (VideoToolbox): VideoToolbox sustains 167 Mpx/s (81 fps) against the software decoder's 15 Mpx/s (7.4 fps) over the same 32-frame window - a ratio of roughly 11x, and roughly an order of magnitude across repeat runs - and reaches its first frame in 17 ms per warm session (114 ms cold, including one-time framework initialization) against 249 ms warm for the software decoder. The hardware arm is stable run to run; the software arm is not, varying several-fold on a loaded host, so the ratio is worth reading as an order of magnitude rather than a figure to two significant digits.
- Add a single public, process-wide SIMD instruction-set override (`zvidlib::simd::set_override`/`active`/`available`/`active_by_site`) that reaches every codec kernel in the crate at once. Dispatch was spread across six independent mechanisms with six different, mostly inaccessible toggles: only the AV1 transform and in-loop filter kernels had a public switch (`av1_simd::set_active_isa`), AV1 motion compensation could only be pinned per `McContext`, AV1 intra prediction had no override at all, and the HEVC kernels' `FORCE_SCALAR` was test-only - so "run this workload with SIMD off" was unmeasurable for HEVC entirely and only partially expressible for AV1, which is what a `benches/` target (an external crate that sees none of the crate-internal hooks) needs to compare a scalar arm against a vector one. `set_override` now fans out to every site: the AV1 transforms and in-loop filters, AV1 motion compensation through the new `av1_mc::default_level` that `McContext::new` honors, AV1 intra prediction, and the HEVC engine's inter/intra prediction, in-loop filters, inverse transforms, and encoder-side distortion metrics. It is consulted ahead of each site's cached `OnceLock`/atomic probe rather than baked into it, so it applies after detection has already resolved and can be changed any number of times in one process, and an instruction set the host cannot execute clamps to `Scalar` instead of being silently ignored. `active_by_site` reports the instruction set each dispatch family resolved to, which is how a caller confirms the switch landed on a host where the scalar reference auto-vectorizes well enough that timings alone cannot distinguish "the override never reached this kernel" from "this kernel's vector path is not faster here". `av1_simd::set_active_isa` and `active_isa` keep working as the AV1-facing spelling and delegate to the new API, and `McContext::with_level` remains the explicit per-context escape hatch. Every backend is bit-exact with scalar, so the override only ever changes performance, never decoded or encoded output. The criterion suite gains a per-instruction-set group runner that names arms `<codec>/<isa>` (e.g. `av1_deblock/scalar` next to `av1_deblock/neon`), reports frames and megapixels per second, and asserts both that every dispatch site followed the override and that every arm's output is byte-identical to scalar before timing it - a speedup measured on a kernel that quietly diverged would look like progress. Measured on an Apple Silicon host: AV1 deblocking 4.9x and AV1 motion compensation 2.4x over their scalar arms, while the HEVC arms come out near parity there because LLVM auto-vectorizes the scalar reference well under `lto = "fat"`.
- Deblock chroma edges with the AV1 spec's 6-tap wide filter (§7.14.6.3 `filter6`) where §7.14.5 selects it, instead of always taking the narrow 4-tap filter. `deblock_frame` now derives a chroma transform-size grid from the luma `TxSizeGrid` it is already given and the frame's subsampling (`TxSizeGrid::for_chroma`), so a chroma edge whose transform blocks are at least 8 samples across perpendicular to it is smoothed with the spec's normative weights rather than left partly unsmoothed; chroma output for those edges now matches the reference decoder instead of approximating it, and callers that pass no transform-size metadata keep the previous narrow-only behavior on every plane. The scalar path and the SSE4.1/AVX2/NEON kernels share one weight table and stay bit-exact with each other on every instruction set the host supports, and the 6-tap output is additionally checked against spec-derived vectors rather than only against the crate's own scalar path. The vector kernels load only the taps a 6-tap chunk actually reads (`p2..q2`), rather than the 14-sample window the luma 8- and 14-tap filters need, so a chroma edge costs six row loads or gathered columns instead of fourteen; `cargo bench --bench codec av1_deblock_chroma` measures that path on its own.
- Signal AV1 transform sizes above 8x8, so the 16-, 32-, and 64-point inverse DCT kernels are reachable from a bitstream instead of only from `av1_intra::inverse_transform`, the unit tests and the SIMD benchmark. Both the intra and the inter decoder previously chose each coding block's transform with a `TX_MODE_LARGEST`-equivalent bounded to `{TX_4X4, TX_8X8}`; they now parse the frame header's `tx_mode_select` bit (spec §5.9.20 `read_tx_mode`, present only when the frame is not `CodedLossless`) and implement §5.11.16 `read_tx_size` over the square transforms the kernels cover, `TX_4X4` through `TX_64X64` - `Max_Tx_Size_Rect` for the coding block under `TX_MODE_LARGEST`, or a `tx_depth` symbol halving it once or twice under `TX_MODE_SELECT`. The coefficient path follows: `eob_pt` now selects the CDF class for the block's coefficient count rather than always coding an 8x8's, `coeff_base_eob`'s context thresholds scale with that count instead of being fixed at TX_4X4's 2 and 4, `Coeff_Base_Ctx_Offset` is applied as the size-independent closed form the spec's per-size tables all expand to (checked entry for entry against the TX_4X4 table), the `txb_skip` and `dc_sign` contexts and their trailing context update now span every 4x4 column and row a transform block covers rather than only its first, and a 64x64 transform codes coefficients in its upper-left 32x32 quadrant only - with the 32x32 scan order and contexts - zeroing the rest, per AV1's rule for transforms above 32x32. `tx_type` follows `get_tx_set`: `TX_32X32` and larger are `TX_SET_DCTONLY` and signal no `tx_type` symbol at all. Because this decoder's reconstruction buffer is MI-aligned rather than superblock-aligned, a signaled transform that would hang off the coded frame is rejected as unsupported instead of clipped. Decoded output for the checked-in AV1 elementary streams is unchanged - both are lossless, so they stay on the mandatory `TX_MODE_ONLY_4X4` path and read no new header bit - and new coverage decodes single-superblock streams that signal `TX_64X64`, `TX_32X32` and `TX_16X16` and checks each reconstructs through the matching kernel. Transform-type signaling beyond `DCT_DCT`/`IDTX` remains out of scope and is tracked separately.
- Add the AV1 encoder-side forward transform kernels and their SIMD paths, the counterpart to the inverse transform set: the 4-, 8-, 16-, and 32-point forward DCT and the 4-, 8-, and 16-point forward ADST, reachable through a new `zvidlib::forward_transform` that takes the same `Av1TxType` set as `inverse_transform` (including the flipped-ADST types, which reverse the *input* residual along the axis their inverse reverses the reconstruction along) and returns unquantized coefficients. The kernels are the transposes of the inverse ones rather than an independently chosen transform: the basis tables are generated from the same `cos(j*pi/64)` and `sin(j*pi/9)` constants the inverse butterflies multiply by, at the same 2^14 fixed-point scale and with the same one-`dct_round_shift`-per-output schedule, and each pass carries the scale needed to make a round trip cancel the inverse's own `transform_shift`. `inverse_transform(&forward_transform(r, n, t), n, t, 1, 1)` therefore reproduces `r` to within 4 of 255 at every size and type, and exactly for `IDTX`. The tables are asserted entry for entry against both the inverse kernels' impulse responses and a direct double-precision evaluation of the mathematical DCT-II/DST-VII/DST-IV. SSE4.1/AVX2 kernels run on `x86_64` and NEON on `aarch64`, bit-exact against the scalar path for every instruction set the host supports; a forward basis row has up to 32 terms rather than the butterflies' seven, so the split-around-bit-14 accumulator folds its low half every four terms to stay in a 32-bit lane, giving a documented input-magnitude bound of roughly 2^23 (4-point) through 2^21 (32-point) - four orders of magnitude above what an 8-bit residual can reach. Measured on a 1920x1080 luma frame with NEON on an Apple Silicon host: forward DCT 7.2x (4x4), 3.9x (8x8), 5.2x (16x16), and 1.6x (32x32), and forward ADST 7.4x (8x8) and 10.4x (flipped 16x16); `cargo bench --bench av1_encode` reports these, over the same block counts as the inverse sweep in `cargo bench --bench av1_decode`.
- Add the AV1 64-point inverse DCT, so `av1_intra::inverse_transform` now covers 64x64 transform blocks in both the scalar and the vectorized paths (SSE4.1/AVX2 on `x86_64`, NEON on `aarch64`), completing the non-lossless inverse transform set. Rather than introducing AV1's second, 12-bit `cospi_arr(cos_bit)` fixed-point lineage next to the crate's existing 14-bit VP9-lineage kernels, this extends the lineage already in place: the `COSPI_*_64` constants are exactly `round(cos(2k*pi/128) * 2^14)`, so the new `COSPI_128` table is that same table sampled twice as finely, checked entry for entry against both the old constants and the rounded cosine itself. One lineage, one `dct_round_shift`, and no migration for the 4-, 8-, 16-, and 32-point kernels. The kernel is the even/odd split of the DCT-III - a 32-point inverse DCT over the even-indexed coefficients plus a 32-point DCT-IV over the odd-indexed ones - with the DCT-IV itself factored recursively into a rotation stage over two half-size DCT-IVs, so every multiply stays a two-term dot product in the same shape as the existing butterflies. The scalar kernel is validated against a direct double-precision evaluation of the mathematical transform alongside the smaller sizes; the vector path is asserted bit-exact against it on every instruction set the host supports, carries a documented input-magnitude bound of 277309 exercised at exactly that bound, and every size is now checked to actually reach a vector kernel rather than passing a bit-exactness comparison vacuously. Measured on a 1920x1080 luma frame with NEON on an Apple Silicon host: 2.4x over the scalar path at 64x64.
- Deblock with the AV1 spec's exact wide-filter constants. The in-loop deblocking filter's wide 8-tap and 14-tap luma kernels (§7.14.6.3 `filter8` and §7.14.6.4 `filter14`) previously used a documented symmetric triangular-weighted average as a stand-in for the spec's weighted-sum constants; they now apply the normative per-output weight tables and the spec's `Round2` rounding shift, so wide-filtered luma edges match the reference decoder's output instead of only approximating it. The scalar path and the SSE4.1/AVX2/NEON kernels share one weight table and stay bit-exact with each other on every instruction set the host supports, and wide-filter output is additionally checked against spec-derived vectors rather than only against the crate's own scalar path. The vector kernels' rounding is now an arithmetic shift rather than a division, so `I32x::div_small_nonneg` and its floating-point exactness argument are gone. Chroma still always takes the narrow 4-tap filter; the spec's 6-tap wide chroma filter remains out of scope, as documented in `deblock_frame`.
- Recover the AV1 narrow-filter deblocking throughput that in-kernel boundary handling cost. The vector kernels now finish a whole vector of filtered samples with each instruction set's own saturating pack (`packus_epi32` + `packus_epi16` on SSE4.1/AVX2, `vqmovun_s32` + `vqmovn_u16` on NEON) written as a single machine word, instead of spilling 32-bit lanes to a stack scratch buffer and copying them out a byte at a time; that store serves deblocking, CDEF and Wiener restoration. The narrow vertical-edge deblocking filter additionally reads and writes its window as one unaligned 32-bit word per row rather than one byte per tap per row, separating the four taps with vector shifts, which removes both the gather staging buffer and the scatter that followed it. Frame borders, tile/superblock boundaries, partial rows and columns, and the wide 8- and 14-tap filters keep their existing coverage, and every backend stays bit-exact against the scalar reference. Measured on a 1920x1080 luma frame with NEON on an Apple Silicon host (`--release`, `tests/av1_simd_bench.rs`): full-frame deblocking 3.88 -> 2.84 ms, which is back under the 2.9 ms the interior-only kernels reached before boundary handling moved into the kernel.
- Add a criterion benchmark suite (`cargo bench`) with a shared, once-per-process fixture module over the bundled `examples/media/BigBuckBunny.mp4` HEVC sample and the checked-in AV1 elementary streams, a synthetic YUV420 frame-sequence builder for encoder inputs that does not require decoding first, and frames/sec plus megapixels/sec throughput reporting. Benchmarks are native-only, an explicit `[profile.bench]` keeps them on the shipped `lto = "fat"` / `codegen-units = 1` code generation, and the bundled 1080p sample is gated behind `ZVIDLIB_BENCH_LARGE=1` so the default run stays fast. A new additive, off-by-default `simd` cargo feature tags every criterion group name (`hevc_decode_1080p/simd=off` vs `.../simd=on`) so the two arms record separately; see `benches/README.md`.
- Extend the AV1 SIMD transform coverage from the 4- and 8-point inverse DCT to the whole non-lossless inverse transform set: the 16- and 32-point inverse DCT and the 4-, 8-, and 16-point inverse ADST, in every vertical/horizontal combination including the flipped-ADST output reversals (`ADST_DCT`, `DCT_ADST`, `ADST_ADST`, `FLIPADST_DCT`, `DCT_FLIPADST`, `FLIPADST_FLIPADST`, `ADST_FLIPADST`, and `FLIPADST_ADST`, which `Av1TxType` now names alongside the existing `DCT_DCT` and `IDTX`). `inverse_transform` accepts 16x16 and 32x32 blocks, SSE4.1/AVX2 kernels run on `x86_64` and NEON on `aarch64`, and every backend is asserted bit-exact against the scalar butterflies for each instruction set the host supports. The vector kernels also stopped being product-limited: a round-shifted dot product now splits each operand around bit 14 and accumulates the halves separately, so only the *result* of a butterfly stage has to fit a 32-bit lane. That raises the magnitude at which a coefficient block stays vectorized from 30000 to 2^25 (4-point) through 2^20 (32-point) - about a thousandfold - instead of dropping wide-dynamic-range blocks to scalar. Measured on a 1920x1080 luma frame with NEON on an Apple Silicon host: inverse DCT 2.7x (4x4), 2.2x (8x8), 2.0x (16x16), and 1.8x (32x32), and inverse ADST 2.1x (8x8) and 1.9x (flipped 16x16).
- Vectorize the AV1 transform butterflies and in-loop filter pixel kernels with runtime CPU feature detection: SSE4.1 and AVX2 on `x86_64`, NEON on `aarch64`, and the existing scalar code as the fallback everywhere else (including `wasm32`). The lossless 4x4 Walsh-Hadamard transform, the 4- and 8-point inverse DCT, deblocking's narrow 4-tap filter and its wide 8-tap and 14-tap filters, CDEF's direction search and filter, and both loop-restoration filters (Wiener and self-guided) now run through `zvidlib::av1_simd`, which is bit-exact with the scalar path rather than approximately equal. No filter position falls back to scalar for where it sits in the plane: the kernels reproduce the scalar path's edge replication for taps that leave the plane and write only the positions asked for, so frame borders, tile/superblock boundaries and the partial rows and columns at the right and bottom edges stay vectorized, as do runs that straddle transform blocks of different filter lengths. Coefficient blocks whose magnitudes could overflow a 32-bit lane still take the scalar transform path, and the equality with scalar output is asserted for every instruction set the host supports, with explicit frame-border, partial-row/column and wide-filter coverage. Measured on a 1920x1080 luma frame with NEON on an Apple Silicon host (`--release`): deblocking 5.4x, deblocking with frame-wide 32x32 transform blocks (so every edge takes the 14-tap filter, previously entirely scalar) 3.4x, deblocking of boundary-dominated 33x17 planes 3.9x, CDEF 1.4x, Wiener restoration 1.4x, self-guided restoration 2.7x, and inverse DCT 2.4x faster than the scalar path.
- Add an HEVC encoder-side RDO planner that evaluates coding-block partition candidates and reference-frame motion candidates through `hevc::engine::encoder::rdcost::sad` / `satd`, including scalar-vs-dispatched bitstream identity coverage for the current PCM writer and an ignored end-to-end RDO throughput benchmark.
- Add AV1 smooth (`SMOOTH`, `SMOOTH_V`, `SMOOTH_H`) and directional intra prediction helpers to the shared reconstruction layer, with smooth-weight tables, directional edge filtering/upsampling, runtime-dispatched entry points, and bit-exact reconstruction coverage across AV1 block sizes.
- Vectorize HEVC intra prediction (`hevc::engine::intra_pred`) with runtime-dispatched SIMD for reference-sample smoothing, planar rows, DC fills, and angular interpolation. SSE4.1/AVX2 kernels run on x86_64, NEON kernels run on aarch64, and every other target keeps the scalar fallback. The intra-prediction test matrix now compares each available backend against scalar output for all modes and 4x4/8x8/16x16/32x32 blocks.
- Speed up the pure-Rust HEVC decoder's inter prediction (`hevc::engine::inter_pred`) with SIMD: the §8.5.3.3.3.2 8-tap luma and §8.5.3.3.3.3 4-tap chroma fractional-sample interpolation filters and the §8.5.3.3.4 default and explicit weighted sample-prediction combines now run on SSE4.1/AVX2 kernels on x86_64 and NEON kernels on aarch64, selected once per process by runtime CPU feature detection and falling back to the existing scalar code on every other target (including wasm32). Decoded pixel output is unchanged and bit-exact against the scalar path on every backend; the bundled 1920x1080 sample decoded about 18% faster in `--release` on the profiled aarch64/NEON host (~22.3 -> ~26.4 fps), with the two-dimensional 8-tap luma filter itself about 2.4x faster.
- Vectorize the native HEVC decoder's §8.6.4 inverse transform butterflies (the 4x4/8x8/16x16/32x32 inverse DCT and the 4x4 DST) and §8.6.3 dequantization scaling loop with runtime-dispatched AVX2/SSE4.1 (x86_64) and NEON (aarch64) kernels, falling back to the scalar path on other targets, on hosts without those CPU features, and for extended-precision coefficient ranges. The inverse transform additionally skips zero inputs instead of accumulating them. Decoded output is bit-identical to the previous scalar implementation for every transform size, bit depth, and `qP`.
- Add SIMD-accelerated AV1 inter prediction primitives (`av1_mc`): the separable sub-pixel interpolation filters of spec §7.11.3.4 (the `Subpel_Filters` eight-tap regular/smooth/sharp sets, their narrow four-tap variants for blocks of four samples or fewer, and bilinear) plus compound prediction blending (average, distance-weighted, and the masked blend shared by wedge and difference-weighted compound, including difference-mask generation). SSE4.1 and AVX2 kernels on `x86_64`, NEON on `aarch64`, and a scalar fallback everywhere else (including `wasm32`) are selected by cached runtime CPU feature detection, and every vector backend is bit-exact with the scalar reference across block sizes, filters, sub-pel phases, and compound modes. `Av1InterDecoder` now motion-compensates whole coding blocks through these primitives instead of one sample at a time, with unchanged decoded output. The interpolation benchmark measured 3.2x (NEON, Apple M-series, `--release`) over the scalar kernels.
- Vectorize the HEVC in-loop filters, the two decode stages that touch every reconstructed sample of every picture. A new crate-internal kernel module adds SSE4.1 and AVX2 paths on `x86_64` and NEON on `aarch64`, selected by a cached runtime CPU feature probe with a scalar fallback everywhere else (including `wasm32`), plus contiguous four-sample gather/scatter for deblocking edge segments. SAO band- and edge-offset application runs at the widest available vector, while the §8.7.2 deblocking filter taps map a four-row edge segment onto four `i32` lanes. On a 1920x1080 reconstructed luma frame (Apple M-series, NEON) SAO measured ~2.6x and deblocking ~1.4x faster than the scalar path in `--release`, and ~3.0x / ~1.5x in the crate's `dev` profile. Decoded pixel output is unchanged: the vector kernels are asserted bit-exact against the spec-shaped scalar implementations across boundary strengths, QP values, bit depths, and every SAO type, band position and edge class.
- Install ALSA development headers in the Docs workflow so `cargo doc --features native` can build rustdoc on Ubuntu runners.
- Vectorize the AV1 intra prediction and reconstruction kernels shared by `Av1IntraFrame::reconstruct_block`, the AV1 intra decoder, and the AV1 inter decoder's intra blocks. The DC neighbor sum, the paeth predictor, and the residual-add-and-clamp inner loop now run through the new `av1_intra_pred` kernels, which dispatch to AVX2 or SSE4.1 on x86/x86_64 and NEON on aarch64 at run time and fall back to the portable scalar path everywhere else (including the `wasm32` web decode path). Output is bit-exact with the previous scalar code; block reconstruction measured 1.1x-9.6x faster across 8x8 to 64x64 blocks (paeth prediction alone 5x-50x) on an aarch64 host.
- Add SIMD-accelerated SAD and Hadamard SATD distortion metrics for HEVC encoder-side rate-distortion cost estimation (`hevc::engine::encoder::rdcost`), with SSE4.1 and AVX2 paths on x86_64, NEON on aarch64, and a portable scalar fallback selected by cached runtime CPU feature detection (including wasm32). Every vectorized path is bit-identical to the scalar reference across all HEVC candidate block shapes and stride combinations, so mode decisions and bitstream output are unchanged; a built-in throughput benchmark measured 2.8-3.7x (SAD) and 4.5-6.6x (SATD) over the scalar path on an aarch64/NEON host.
- Fix browser video playback (`VideoStream.get()` through the `WebCodecs` backend, as exercised by the `web_canvas` example) holding the bundled 1920x1080 sample under 1 fps in Chrome even with hardware HEVC decoding. The decode session used to reset and re-decode from the GOP's key frame on almost every call for content with reordered decoder output (HEVC hierarchical B-frames), and converted every frame the decoder emitted to RGBA rather than just the requested one. It now reuses the open session unless the requested frame has already been emitted since the last reset (matching the native `ExactFrameReader` policy), keeps decoded frames as live `VideoFrame` handles and converts only the frame a caller asks for, flow-controls submission against the decoder's queue depth, and closes every `VideoFrame` deterministically on eviction, reset, and session drop so Chrome no longer warns that a `VideoFrame` was garbage collected without being closed. The bundled 32-second 1080p clip measured 23.99 fps against its 24 fps source rate on a hardware-HEVC macOS host, up from 0.2-1.0 fps.
- Fix the `web_canvas` example's FPS overlay reporting the render-loop iteration rate (which a display refreshing faster than the source rate inflates above the clip's own frame rate) instead of the rate at which newly decoded video frames are actually displayed, matching the equivalent `native_gl` overlay fix.
- Draw an on-screen control legend in the `native_gl` example listing the play/pause, frame-stepping, five-second seek, and timeline-scrub controls above the timeline bar. The legend fades out a few seconds after startup so it does not cover the video, and `H` shows or hides it again. The example's 5x7 bitmap font now covers uppercase `A`-`Z`, `/`, `-`, `+`, and space in addition to the digits it already had, while the `FPS: n.n` overlay renders exactly as before.
- Add playback controls to the native GL and web canvas examples, including play/pause, five-second rewind/fast-forward, previous/next frame stepping, and a hover-scrubbable timeline bar; audio and video stay synchronized while seeking, and scrubbing keeps playing when playback was running.
- Update README building/testing wording to reflect the implemented AAC-LC native decode/output path and browser AAC packet/config playback support while keeping portable audio-device abstractions listed as planned.
- Lock the native GL and web canvas examples to each video's MP4 presentation timing, preventing accelerated decoders and high-refresh displays from running playback above the source frame rate; browser `VideoStream` now exposes `frameDuration(index)` for this pacing even when codec decode is unavailable.
- Play the bundled AAC-LC track through zvidlib-owned MP4 packet indexing and synchronized audio-clock playback in the native GL and web canvas examples, with native AAC decode/default-device output and browser AAC packet/config exports for WebCodecs `AudioDecoder`.
- Fix the `native_gl` example's FPS overlay reporting the window redraw rate (which could exceed 300 FPS) instead of the rate at which newly decoded video frames are actually displayed.
- Add accelerated native HEVC Main decoding across zvidlib's native platforms: NVIDIA NVDEC on supported 64-bit Windows/Linux systems, a D3D11-aware Media Foundation backend on Windows, and VideoToolbox on macOS. `native_hevc_video_decoder_factory` now reports `CodecImplementation::Hardware`, honors `HardwarePreference::{Prefer,Require}`, preserves exact presentation identities across reset and reordered output, and keeps the dependency-free software decoder as the `Avoid` and unavailable-hardware fallback. The `native_gl` example now prefers acceleration; the bundled 1920x1080 sample measured 86.91 FPS over 256 frames on the profiled RTX 4080 host versus its 24 FPS source rate.
- Speed up the native HEVC decoder (`native_hevc_video_decoder_factory`) by about 4.7x on the bundled 1080p sample (~2.7 -> ~12.7 fps in `--release` on the profiled Windows host): maintain prediction modes incrementally instead of rebuilding a full-picture grid for every inter coding unit, reuse separable interpolation results, skip empty transform rows and columns, copy in-bounds residual regions by row, avoid a redundant full-picture clone in SAO filtering and per-transform heap allocations, inline hot bitstream primitives, and enable whole-crate release optimization. Decoded pixel output is unchanged.
- Fix the `native_gl` example dropping to about 1 FPS against the 1920x1080 bundled sample by decoding on a dedicated background thread instead of inline in the render callback, so the window keeps redrawing smoothly at its own pace regardless of the (still not real-time at that resolution) software HEVC decoder's throughput. `VideoDecoder` now requires `Send` to support this.
- Replace the bundled `examples/media/BigBuckBunny.mp4` sample (320x180, 5s) with a 1920x1080, 32-second clip so the examples exercise the native HEVC decoder at a realistic resolution and duration; regenerated the checked-in conformance fixture (`tests/fixtures/codec/big_buck_bunny_hevc_rgba.sha256`) against the new clip.
- Update `README.md` and `ARCHITECTURE.md` to describe the native HEVC and AV1 decode/encode backends (`native_hevc_video_decoder_factory`, `native_hevc_video_encoder_factory`, `native_av1_video_decoder_factory`, `native_av1_video_encoder_factory`) that now exist, instead of listing native AV1 and HEVC encoding as still-planned work.
- Add non-lossless (`base_q_idx != 0`) AV1 inter-frame decoding to the production decoder registered via `native_av1_video_decoder_factory`: per-block `TX_4X4`/`TX_8X8` transform-size and `DCT_DCT`/`IDTX` transform-type signaling, spec §7.12 dequantization, real inverse DCT/identity transforms, `loop_filter_params` parsing, and end-to-end deblocking of the reconstructed frame using the decoded per-block transform sizes, bringing the production decode path in line with the non-lossless support already available in `decode_av1_lossless_intra_with_tx_sizes`.
- Thread real per-block transform-size metadata from `Av1InterDecoder`/`decode_av1_lossless_intra_with_tx_sizes` into a `TxSizeGrid` reachable via `Av1InterDecoder::last_frame_tx_sizes` and the new `decode_av1_lossless_intra_with_tx_sizes`, so the wide 8/14-tap deblocking filters have real reconstruction-stage metadata to consume once the filter pipeline is wired into the decode path.
- Fix the `native_gl` example stretching the decoded video to fill the whole window instead of preserving its aspect ratio, and set `opt-level = 2` for the crate's `dev` profile so the pure-Rust HEVC decoder used by the example sustains the sample video's real-time frame rate without requiring `cargo run --release`.
- Add a dependency-free native lossless monochrome AV1 Main-profile encoder with standardized OBU access units and `av1C`, exact configurable timescale/frame-duration metadata, strict format/rate/resource validation, and independent native-to-native and FFmpeg round-trip conformance coverage.
- Add non-lossless (`base_q_idx != 0`) AV1 intra-frame decoding to `decode_av1_lossless_intra`/the new `decode_av1_lossless_intra_with_tx_sizes`: per-block `TX_4X4`/`TX_8X8` transform-size and `DCT_DCT`/`IDTX` transform-type signaling, spec §7.12 dequantization, real inverse DCT/identity transforms, `loop_filter_params` parsing, and end-to-end deblocking of the reconstructed frame using the decoded per-block transform sizes.
- Fix `ExactFrameReader::get()` performing a full decoder reset and redecode from the nearest keyframe on almost every call when playing back content with reordered decoder output (e.g. HEVC hierarchical B-frames), instead of only when the requested frame had genuinely already been produced and evicted from the cache. This made the `native_gl` example (and any other sequential playback through `ExactFrameReader`) close to O(n^2) in decode work, rendering at a couple of frames per second even for small clips.
- Skip the CI Rust/WebAssembly check suite for pushes and pull requests that only change Markdown files.
- Register a dependency-free native AV1 `VideoDecoderFactory`/`VideoDecoder` (`native_av1_video_decoder_factory`) for the bounded Main-profile 8-bit lossless monochrome subset implemented by `Av1InterDecoder`, converting decoded frames to canonical RGBA8 output and passing exact sequential, reverse, and alternating-seek conformance against a standardized key/inter/compound/`show_existing_frame` vector, with a checked-in canonical RGBA frame digest for every presentation frame. Native builds gain native AV1 decoding; web builds continue to decode AV1 through the browser's `WebCodecs`.
- Fix AV1 film grain synthesis (`av1_filters`) using a direct linear LFSR mapping instead of the spec's 2048-entry `Gaussian_Sequence` lookup table, so generated luma grain now matches the reference decoder's `Generate grain process` (§7.18.3.3) sample-for-sample for a given seed and parameter set.
- Add the AV1 deblocking loop filter's wide 8-tap and 14-tap filters (spec §7.14), selected per edge from caller-supplied per-block transform-size metadata (`TxSizeGrid`), in addition to the existing narrow 4-tap filter; `deblock_frame` now takes an `Option<&TxSizeGrid>` (`None` preserves the previous narrow-only behavior).
- Add stateful, dependency-free AV1 lossless inter decoding with bounded reference retention, order-hint and error-resilient refresh handling, whole-pel motion-vector prediction, average compound prediction, validated `show_existing_frame` output, reset/replay determinism, and panic-free malformed-reference rejection.
- Add dependency-free, bounded reconstruction of standardized AV1 Main-profile 8-bit lossless monochrome intra frames to validated YUV420 planes, including static-CDF symbol and coefficient decoding, partition traversal, DC prediction, inverse WHT, explicit unsupported-syntax errors, decode-work limits, and a checked-in canonical vector.
- Add a dependency-free native HEVC Main encoder factory that validates bounded RGBA8 input, writes standardized `hvcC` configuration and length-prefixed PCM-IDR access units, and produces independent random-access samples.
- Add a dependency-free pure-Rust native HEVC Main decoder with bounded hvcC and bitstream validation, exact sequential/reverse/seek-heavy conformance against all 120 bundled frames, and real decoded-pixel rendering in the native OpenGL example.
- Add bounded, dependency-free AV1 `av1C`, low-overhead OBU, sequence-header, frame-header, tile-group, and metadata syntax parsing with stable malformed-input errors, explicit resource limits, and no premature native decoder registration.
- Add backend-independent HEVC/AV1 codec conformance infrastructure with canonical SHA-256 frame fingerprints, exact-frame decoder access-pattern checks, encoder round-trip quality validation, and a complete 120-frame expected-output vector for the bundled HEVC sample.
- Make the native GL example (`examples/native_gl/`) draw to a real cross-platform `winit`/`glutin` window instead of writing uploaded frames out as PPM files, with looping playback (matching the web example) and an on-screen FPS counter in the top-left corner.
- Fix the `web_canvas` example's canvas being a fixed 1280x720 size instead of stretching to fill its container (including on windows wider than the video's intrinsic 1280x720 resolution), and add an on-screen FPS counter in the top-left corner.
- Fix the browser `WebCodecs` video decoder (`WebVideoDecodeSession::get()`) getting stuck on the first ~12 frames of content with sparse key frames (e.g. the bundled `examples/media/BigBuckBunny.mp4` sample, a single key frame followed by ~120 delta frames): it now keeps a decode session open across `get()` calls instead of resetting and flushing on every call, removing the artificial 12-frame batch cap so `get()` is bounded only by `Limits::max_decode_samples_per_seek`.
- Add `examples/web_canvas/package.json` with a `pnpm dev` script that builds the WebAssembly package straight into `examples/web_canvas/pkg` and starts a Vite dev server, replacing the previous manual `wasm-pack build` + `cp -r` + `python -m http.server` steps.
- Add a real compressed video decoder backend for the browser (`web`) build, backed by the browser's native `WebCodecs` `VideoDecoder`, so `VideoStream.get()` decodes actual HEVC/AV1 MP4 samples into RGBA frames instead of always rejecting with `UNSUPPORTED`; the `web_canvas` example now renders real decoded frames when the browser supports the sample's codec.
- Add an `examples/` directory with runnable native GL and browser WebGL canvas examples driven against a Big Buck Bunny MP4 sample checked into the repo at `examples/media/BigBuckBunny.mp4` (shared with the web canvas example via a symlink), so no manual download is required.
- Fix the seekable MP4 muxer emitting an `stsc` entry for tracks finished without any samples, which referenced a chunk that did not exist.
- Document the required non-seekable `ByteSink` contract and add tests verifying a sink that overrides `is_seekable()` rejects `seek()` with `ErrorKind::Unsupported` and that ordinary MP4 creation rejects such a sink before writing any bytes.
- Publish API documentation to GitHub Pages and update the README to describe the current pre-1.0 status instead of "in development".
- Add exact AAC sample-range reads with gapless/edit mapping and audio-clock-driven native/Web Audio playback synchronization with cancelable seek preroll.
- Add bounded incremental MP4 probing and read-only ordinary/fragmented sample indexes with decode and presentation timing, byte ranges, dependencies, edits, and codec configuration.
- Add the browser WebAssembly package with BigInt-safe timeline values, stable JavaScript errors, cancelable Blob and stream input, owned typed-array media values, stream and playback handles, and Blob output.
- Add normalized video codec factories and a bounded exact-frame decoder path with presentation-order reordering, cancellation, and a portable uncompressed conformance backend.
- Add strict synchronized indexed video/audio writing with portable encoder contracts, bounded sink backpressure, gapless finalization, and deterministic seekable MP4 muxing.
- Add explicit CPU, native OpenGL, and browser WebGL frame transfer contracts with inspectable copy modes, conversion stages, context validation, strict fallback policies, and caller-safe resource ownership.
- Add the first portable implementation with checked timeline arithmetic, synchronized audio intervals, validated media buffers, capability and error types, asynchronous memory I/O, and native/WASM tests.
- Document complete planned native GL and browser WebGL workflows for synchronized video/audio reading and writing, including WebAssembly packaging and use.
- Initialize the project with its native and WebAssembly architecture, public API design, and Rust build scaffolding.

- State what the HEVC writer's slice-level SAO acceptance rule is actually deciding, and measure how well it can decide it. #287 read the rule as not monotone in the grid it judges: `keeps_sao` charges a candidate grid at `calibrated_sao_lambda_q8(fine, coarse, qp, sao_bits)`, a multiplier that is itself a function of the rate being judged, and because the picture's own curve is convex a smaller grid is charged a higher price per bit - so at noise 64x48 QP 12 a full grid gaining 75 for 104 bits was declined at a multiplier of 190 while the subset grid gaining 54 for 72 bits was accepted. It is not non-monotone, and stating the rule in the units it decides in is what shows that. The decision is not `D + lambda * R` against a price at all: it is a comparison of two rate-distortion points at the same rate - the squared error SAO removed, against the squared error the same bits would remove spent on a finer quantizer, read off this picture's own curve - and the new `sao_threshold_sse` is that quantity, in the picture SSE units the gain is already measured in. In that form the rule is monotone by construction and now asserted to be, by `the_slice_level_threshold_is_monotone_in_the_grid_it_judges`, over every probe shape the calibration accepts and across both clamps of the trust band. The two decisions #287 read as contradictory are consistent: the extra 32 bits raised the threshold by 23 and bought 21, so the extra components paid against the per-CTB search's constant multiplier but not against the curve, which is a different instrument measuring a different trade. What a superset grid has to beat is the curve's marginal distortion at the rate being judged and not its average out to that rate, and the multiplier is that average, which is why dividing an increasing concave threshold by the rate produced a falling price and read as a defect. `keeps_sao` decides on the threshold directly rather than routing through `round(reachable * 256 / sao_bits)` and back, so the Q8 per-bit round-trip - the one thing in the old form that genuinely was not monotone, its rounding direction flipping with the rate - is gone.

  How precisely it decides is the other half, and it is now measured rather than assumed. The rule compares one quantity it measures exactly against one it extrapolates from a two-point probe, and only the second can be wrong. `measure_sao_acceptance_precision` quantifies it against the same ladder `sao_curve_offsets` interpolates - this writer coded at every QP from 0 to 51 - by holding one rung out and predicting it from its neighbors, which is the model doing its own job with a known answer, and an easier job than the shipped one on both counts, a chord over two quantizer steps read one step from its anchor where the writer's is over one step read a fraction of one. It is wrong by tens of percent of the distortion it predicts: worst 50.5% on noise 128x96, 196% on noise 64x48 where a quantizer step is only tens of bits wide, 0.006 dB to 0.34 dB in the currency the invariant is stated in. `SAO_ACCEPTANCE_RESOLUTION_NUM` records that at 60%, and `the_acceptance_model_cannot_resolve_the_margins_it_decides_on` holds it from both sides so a model that quietly became sharp would fail rather than pass. What the number settles is that no tolerance around the comparison helps, which was the obvious repair and is the wrong one: the model's resolution at noise 128x96 QP 32 is 0.13 dB, forty times the 0.003 dB `every_accepted_sao_point_sits_on_the_writers_own_curve` measures that slice below the curve, and also larger than the 0.100 dB win the same rule buys at noise 64x48 QP 12 - measured, by trying it, and a margin wide enough to refuse the failure refuses the win. Every operating point this writer has, win and failure alike, sits inside the acceptance model's own resolution.

  So the fixed 2.5x band-syntax charge in `SaoLambda::band_q8` stays, and now for a measured reason rather than for want of a replacement. The QP 12-51 sweep was re-taken on both test pictures at both sizes at 1.4x and 1.1x, the two ends of what the probe measures a marginal bit at, against the repaired rule and against the one before it: all four runs agree to the byte, the same noise 128x96 QP 32 slice landing 2079 bytes and -0.003 dB off its own curve, so the floor of the [1.5x, 4x) window is not something the rule's restatement moves. At 1.5x the invariant holds and the QPs carrying band components go from 13 to 27, which is the whole of what lowering the charge would buy; it is refused, because a constant sitting on the exact boundary where the invariant is next measured to break is fitted to that boundary rather than derived from anything. What the charge stands in for is the resolution above - the invariant measures a gap the acceptance rule cannot see, so what closes it has to be a price on the search rather than a tolerance on the rule. No SAO decision, reconstructed picture or bitstream changes: the whole sweep is byte-identical at the shipped charge.

- The HEVC decoder's §8.7.3 sample-adaptive-offset filter now reaches its vector kernels, which it never did. Issue #189's breakdown put `sao` at 14.7% of decode proper on the `neon` arm and marked it vectorized, and issue #310 asked why its two arms sat at 0.99x while the isolated `hevc_sao` group measured 1.57x. The answer was not a slow kernel or a diluted stage: no in-decode SAO sample reached a kernel at all. §8.7.3.2's classification has to deny a neighbor read crossing a slice or tile boundary with filtering across it disabled, and the branch-free row path that calls `sao_edge_row` / `sao_band_row` was taken only when the caller passed no boundary grids whatsoever — which a decoder cannot do, since whether a stream is single-slice and single-tile is not known before it is parsed. The same held for the §8.7.3.1 PCM / transquant-bypass suppression map, present for a whole picture as soon as one coding unit anywhere in it qualifies. Both tests are now asked about the coding tree block instead: a CTB whose eight neighbors are all mutually filterable has no sample the per-sample test could deny, band offset reads no neighbor at all, and a CTB that fails either test still takes the scalar path, which stays the normative reference. Measured on 48 frames of the bundled 1920x1080 sample on Apple Silicon, `--release`, minimum of six interleaved rounds per arm with the two builds run alternately: the stage falls from 3.10 to 0.90 ms/frame on the `neon` arm (3.4x) and 3.07 to 1.23 on `scalar` (2.5x), taking a whole frame from 23.46 to 21.95 ms on `neon` and 32.54 to 30.45 on `scalar` — 6.4% on both. The arithmetic is the same `i32` operations in the same order, so decoded output is unchanged bit-for-bit; `tests/codec_conformance.rs` passes on its committed per-frame SHA-256 digests without regeneration. The stage is also three attribution rows rather than one now (`sao_filter`, `sao_snapshot`, `sao_setup`), and the `hevc_sao` benchmark runs the per-CTB parameter mix a real decode signals — 86.7% of luma and 94.4% of chroma CTBs take no SAO at all — instead of a grid that filtered every CTB of every component; `benches/README.md` records both.
