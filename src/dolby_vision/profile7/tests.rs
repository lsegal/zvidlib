//! Issue #1026: the profile 7 splitter's and decoder's error and fallback
//! paths, with synthetic samples, hand-written SPS units and stand-in layer
//! decoders.

use zvidlib_hevc_syntax::encoder::bitwriter::BitWriter;
use zvidlib_hevc_syntax::encoder::nal::nal_unit;

use super::*;
use crate::Plane;
use crate::dolby_vision::{CompositionOutcome, FallbackReason};

const VPS: [u8; 3] = [NAL_VPS << 1, 1, 0x0c];
const PPS: [u8; 3] = [NAL_PPS << 1, 1, 0xc1];
/// A TRAIL_R slice NAL unit header and one payload byte.
const SLICE: [u8; 3] = [1 << 1, 1, 0xaa];

fn length_prefixed(units: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for unit in units {
        out.extend_from_slice(&(unit.len() as u32).to_be_bytes());
        out.extend_from_slice(unit);
    }
    out
}

/// `unit` wrapped in a type 63 carrier.
fn carried(unit: &[u8]) -> Vec<u8> {
    let mut out = vec![HEVC_EL_NAL_TYPE << 1, 1];
    out.extend_from_slice(unit);
    out
}

fn sample(index: u64, units: &[&[u8]]) -> EncodedVideoSample {
    EncodedVideoSample {
        presentation_index: FrameIndex(index),
        random_access: index == 0,
        data: length_prefixed(units),
    }
}

fn error_of<T: std::fmt::Debug>(result: Result<T>) -> (ErrorKind, String) {
    let error = result.unwrap_err();
    (error.kind(), error.message().to_owned())
}

fn malformed_message(message: &str) -> (ErrorKind, String) {
    (
        ErrorKind::MalformedMedia,
        format!("Dolby Vision profile 7: {message}"),
    )
}

#[test]
fn malformed_samples_are_refused() {
    assert_eq!(
        error_of(split_profile7_sample(&[], 3)),
        (
            ErrorKind::InvalidInput,
            "NAL length prefixes are 1, 2 or 4 bytes".to_owned()
        )
    );
    assert_eq!(
        error_of(split_profile7_sample(&[0, 0, 0], 4)),
        malformed_message("a NAL length prefix is truncated")
    );
    assert_eq!(
        error_of(split_profile7_sample(&[0, 0, 0, 4, 0x02, 0x01], 4)),
        malformed_message("a NAL unit overruns its sample")
    );
    assert_eq!(
        error_of(split_profile7_sample(&[1, 0x02], 1)),
        malformed_message("a NAL unit overruns its sample")
    );
    let empty_carrier = length_prefixed(&[&carried(&[0x02])]);
    assert_eq!(
        error_of(split_profile7_sample(&empty_carrier, 4)),
        malformed_message("an enhancement-layer carrier NAL unit is empty")
    );
}

#[test]
fn two_byte_length_prefixes_are_kept_on_the_base_layer() {
    let sample = [0, 3, SLICE[0], SLICE[1], SLICE[2]];
    let unit = split_profile7_sample(&sample, 2).unwrap();
    assert_eq!(unit.base_layer, sample);
    assert!(unit.enhancement_layer.is_empty());
    assert_eq!(unit.rpu, None);
}

/// A coded Main 10 SPS NAL unit with the given chroma format, size and
/// conformance window (left, right, top, bottom).
fn sps(chroma_format_idc: u32, width: u32, height: u32, window: [u32; 4]) -> Vec<u8> {
    let mut w = BitWriter::new();
    // sps_video_parameter_set_id, sps_max_sub_layers_minus1,
    // sps_temporal_id_nesting_flag.
    w.put_bits(0, 4);
    w.put_bits(0, 3);
    w.put_bit(1);
    // profile_tier_level: space, tier, Main 10, compatibility flags, the
    // source and constraint flags, level 3.1.
    w.put_bits(0, 2);
    w.put_bit(0);
    w.put_bits(2, 5);
    w.put_bits(0x2000_0000, 32);
    w.put_bits(0, 4);
    w.put_bits(0, 32);
    w.put_bits(0, 12);
    w.put_bits(93, 8);
    w.ue(0);
    w.ue(chroma_format_idc);
    if chroma_format_idc == 3 {
        w.put_bit(0);
    }
    w.ue(width);
    w.ue(height);
    w.put_bit(1);
    for offset in window {
        w.ue(offset);
    }
    // Bit depths, log2_max_pic_order_cnt_lsb_minus4, one sub-layer
    // ordering entry.
    w.ue(2);
    w.ue(2);
    w.ue(4);
    w.put_bit(1);
    w.ue(0);
    w.ue(0);
    w.ue(0);
    // 8x8 to 16x16 coding blocks, 4x4 to 16x16 transform blocks, no
    // transform hierarchy.
    w.ue(0);
    w.ue(1);
    w.ue(0);
    w.ue(2);
    w.ue(0);
    w.ue(0);
    // No scaling lists, AMP, SAO, PCM, reference picture sets, long-term
    // pictures, temporal MVP, strong intra smoothing, VUI or extensions.
    w.put_bits(0, 3);
    w.put_bit(0);
    w.ue(0);
    w.put_bits(0, 5);
    w.rbsp_trailing_bits();
    nal_unit(NAL_SPS, 0, 0, &w.finish())
}

fn configuration_for(parameter_sets: &[&[u8]]) -> Result<VideoDecoderConfig> {
    let units: Vec<Vec<u8>> = parameter_sets.iter().map(|unit| unit.to_vec()).collect();
    el_configuration(&units, &Limits::default())
}

#[test]
fn enhancement_layer_configurations_follow_the_sps() {
    // 4:2:2 crops two luma columns per horizontal offset and one row per
    // vertical offset; 4:4:4 crops one of each.
    for (chroma, window, expected) in [
        (2, [1, 1, 2, 2], (60, 28)),
        (3, [1, 0, 0, 3], (63, 29)),
    ] {
        let sps = sps(chroma, 64, 32, window);
        let configuration = configuration_for(&[&VPS, &sps, &PPS]).unwrap();
        assert_eq!(
            (
                configuration.coded_dimensions.width,
                configuration.coded_dimensions.height
            ),
            expected
        );
        assert_eq!(configuration.profile, CodecProfile::HevcMain10);
        assert_eq!(&configuration.configuration[4..8], b"hvcC");
        // chromaFormat follows the SPS.
        assert_eq!(
            configuration.configuration[8 + 16],
            0xfc | chroma as u8
        );
    }
}

#[test]
fn incomplete_or_invalid_enhancement_layer_parameter_sets_are_malformed() {
    let good = sps(1, 64, 32, [0; 4]);
    assert_eq!(
        error_of(configuration_for(&[&VPS, &PPS])),
        malformed_message("the enhancement layer has no SPS")
    );
    assert_eq!(
        error_of(configuration_for(&[&VPS, &good])),
        malformed_message("the enhancement layer has no VPS or PPS")
    );
    assert_eq!(
        error_of(configuration_for(&[&good, &PPS])),
        malformed_message("the enhancement layer has no VPS or PPS")
    );

    // nuh_temporal_id_plus1 is zero.
    let (kind, message) = error_of(configuration_for(&[&VPS, &[NAL_SPS << 1, 0], &PPS]));
    assert_eq!(kind, ErrorKind::MalformedMedia);
    assert!(message.starts_with("Dolby Vision profile 7: enhancement-layer SPS: "));
    // The RBSP ends inside profile_tier_level.
    let (kind, message) = error_of(configuration_for(&[&VPS, &[NAL_SPS << 1, 1, 0x01], &PPS]));
    assert_eq!(kind, ErrorKind::MalformedMedia);
    assert!(message.starts_with("Dolby Vision profile 7: enhancement-layer SPS: "));

    for window in [[4, 5, 0, 0], [0, 0, 8, 9]] {
        let sps = sps(1, 16, 16, window);
        assert_eq!(
            error_of(configuration_for(&[&VPS, &sps, &PPS])),
            malformed_message("the enhancement-layer conformance window is invalid")
        );
    }
}

/// A stand-in layer decoder returning one copy of `frame` per sample, at
/// once or, with `delay`, only when drained.
struct StandIn {
    frame: VideoFrame,
    delay: bool,
    pending: Vec<FrameIndex>,
}

impl VideoDecoder for StandIn {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        self.pending.push(sample.presentation_index);
        if self.delay {
            return Ok(Vec::new());
        }
        self.drain(cancellation)
    }

    fn drain(&mut self, _cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        let frame = &self.frame;
        Ok(self
            .pending
            .drain(..)
            .map(|presentation_index| DecodedVideoFrame {
                presentation_index,
                frame: frame.clone(),
            })
            .collect())
    }

    fn reset(&mut self) -> Result<()> {
        self.pending.clear();
        Ok(())
    }
}

const WIDTH: u32 = 4;
const HEIGHT: u32 = 2;

fn dimensions(width: u32) -> VideoDimensions {
    VideoDimensions::new(width, HEIGHT, &Limits::default()).unwrap()
}

/// A zeroed `WIDTH`x`HEIGHT` picture with one plane per (stride, rows).
fn picture(pixel_format: PixelFormat, planes: &[(usize, usize)]) -> VideoFrame {
    let planes = planes
        .iter()
        .map(|&(stride, rows)| Plane {
            data: vec![0; stride * rows],
            stride,
        })
        .collect();
    VideoFrame::new(
        dimensions(WIDTH),
        pixel_format,
        ColorRange::Limited,
        planes,
        &Limits::default(),
    )
    .unwrap()
}

fn yuv() -> VideoFrame {
    picture(PixelFormat::Yuv420p10, &[(8, 2), (4, 1), (4, 1)])
}

fn stand_in(frame: VideoFrame, delay: bool) -> StandIn {
    StandIn {
        frame,
        delay,
        pending: Vec::new(),
    }
}

fn decoder(base: StandIn, enhancement: Option<StandIn>, in_band: bool) -> Profile7Decoder {
    Profile7Decoder {
        base: Box::new(base),
        enhancement: enhancement.map(|layer| Box::new(layer) as Box<dyn VideoDecoder>),
        in_band,
        base_layer_dimensions: dimensions(WIDTH),
        el_parameter_sets: Vec::new(),
        composer: Profile7Composer::new(),
        limits: Limits::default(),
        rpus: BTreeMap::new(),
        expects_el: BTreeSet::new(),
        base_frames: Vec::new(),
        el_frames: BTreeMap::new(),
    }
}

fn outcomes(frames: &[ComposedVideoFrame]) -> Vec<(FrameIndex, CompositionOutcome)> {
    frames
        .iter()
        .map(|frame| (frame.presentation_index, frame.composition.outcome.clone()))
        .collect()
}

#[test]
fn a_picture_waits_for_its_enhancement_layer_until_drained() {
    let cancel = CancellationToken::new();
    let mut decoder = decoder(stand_in(yuv(), false), Some(stand_in(yuv(), true)), false);
    let out = decoder
        .submit(&sample(0, &[&SLICE]), Some(&sample(0, &[&SLICE])), &cancel)
        .unwrap();
    assert!(out.is_empty());
    assert_eq!(decoder.base_frames.len(), 1);

    let out = decoder.drain(&cancel).unwrap();
    assert_eq!(
        outcomes(&out),
        [(
            FrameIndex(0),
            CompositionOutcome::BaseLayerOnly(FallbackReason::MissingRpu)
        )]
    );
    assert!(decoder.expects_el.is_empty());
}

#[test]
fn reset_forgets_pictures_in_flight() {
    let cancel = CancellationToken::new();
    let mut decoder = decoder(stand_in(yuv(), false), Some(stand_in(yuv(), true)), false);
    let out = decoder
        .submit(&sample(3, &[&SLICE]), Some(&sample(3, &[&SLICE])), &cancel)
        .unwrap();
    assert!(out.is_empty());

    decoder.reset().unwrap();
    assert!(decoder.base_frames.is_empty());
    assert!(decoder.expects_el.is_empty());
    assert!(decoder.el_frames.is_empty());
    assert!(decoder.rpus.is_empty());
    assert!(decoder.drain(&cancel).unwrap().is_empty());
}

#[test]
fn a_base_layer_picture_of_another_size_is_malformed() {
    let cancel = CancellationToken::new();
    let mut decoder = decoder(stand_in(yuv(), false), None, true);
    decoder.base_layer_dimensions = dimensions(WIDTH * 2);
    assert_eq!(
        error_of(decoder.submit(&sample(0, &[&SLICE]), None, &cancel)),
        malformed_message("a base-layer picture changed size")
    );
}

#[test]
fn composition_errors_are_returned() {
    let cancel = CancellationToken::new();
    let rgba = picture(PixelFormat::Rgba8, &[(16, 2)]);
    let mut decoder = decoder(stand_in(rgba, false), None, true);
    let (kind, _) = error_of(decoder.submit(&sample(0, &[&SLICE]), None, &cancel));
    assert_eq!(kind, ErrorKind::InvalidInput);
}

#[test]
fn in_band_units_without_a_decoder_for_them_are_dropped() {
    let cancel = CancellationToken::new();
    let carrier = carried(&SLICE);
    // A single-track decoder that has seen no parameter sets, and a
    // dual-track decoder, which takes its enhancement layer from the
    // second track only.
    for (enhancement, in_band) in [(None, true), (Some(stand_in(yuv(), false)), false)] {
        let mut decoder = decoder(stand_in(yuv(), false), enhancement, in_band);
        let out = decoder
            .submit(&sample(0, &[&SLICE, &carrier]), None, &cancel)
            .unwrap();
        assert_eq!(
            outcomes(&out),
            [(
                FrameIndex(0),
                CompositionOutcome::BaseLayerOnly(FallbackReason::MissingRpu)
            )]
        );
        assert!(decoder.el_frames.is_empty());
    }
}
