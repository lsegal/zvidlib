//! Issue #981: Dolby Vision profile 7 composition in pure Rust. A base layer
//! and a half-size enhancement layer are coded losslessly by zvidlib's HEVC
//! encoder and carried with an RPU in single-track (type 63 units) and
//! dual-track form. Each composed picture must match a reference computed
//! in floating point from the source pictures to within one 12-bit code
//! value, the rounding of the VDR output.

#![cfg(not(target_arch = "wasm32"))]

use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use zvidlib::dolby_vision::{
    BitDepths, Coefficient, CompositionOutcome, Enhancement, FallbackReason, MappingComponent,
    MappingPiece, NlqParams, Profile7Decoder, RawBits, Rpu, RpuHeader, RpuMapping, SequenceInfo,
    UnsignedCoefficient, split_profile7_sample,
};
use zvidlib::{
    CancellationToken, Codec, CodecProfile, ColorDescription, ColorRange, CpuFrameSource,
    EncodedVideoSample, FrameIndex, FrameSource, HardwarePreference, Limits, Orientation,
    PixelFormat, Plane, VideoDecoderConfig, VideoDimensions, VideoEncoderConfig,
    VideoEncoderFactory, VideoFrame, native_hevc_video_encoder_factory,
};

const BL: (u32, u32) = (64, 32);
const EL: (u32, u32) = (32, 16);
const FRAMES: usize = 2;
const DENOM: u32 = 23;
/// The largest difference allowed from the floating-point reference, in
/// 12-bit code values.
const TOLERANCE: i32 = 1;

fn block_on<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

type Planes = [Vec<u16>; 3];

/// A 10-bit picture with a gradient, an edge and texture, different per
/// `seed`.
fn source(width: u32, height: u32, seed: usize) -> Planes {
    let sample = |x: usize, y: usize, center: f64, phase: f64| -> u16 {
        let (x, y) = (x as f64 + phase, y as f64 + seed as f64 * 3.0);
        let smooth = center + 150.0 * ((x / 7.0).sin() + (y / 5.0).cos());
        let edge = if (x as usize + y as usize) % 20 < 10 {
            40.0
        } else {
            -40.0
        };
        (smooth + edge + ((x as usize * 3 + y as usize) % 4) as f64)
            .round()
            .clamp(64.0, 940.0) as u16
    };
    let (w, h) = (width as usize, height as usize);
    let plane = |w: usize, h: usize, step: usize, center: f64, phase: f64| {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| sample(x * step, y * step, center, phase))
            .collect()
    };
    [
        plane(w, h, 1, 500.0, 0.0),
        plane(w / 2, h / 2, 2, 512.0, 11.0),
        plane(w / 2, h / 2, 2, 512.0, 23.0),
    ]
}

fn frame(width: u32, height: u32, planes: &Planes) -> VideoFrame {
    let limits = Limits::default();
    let plane = |samples: &[u16], w: u32| Plane {
        data: samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stride: w as usize * 2,
    };
    VideoFrame::new(
        VideoDimensions::new(width, height, &limits).unwrap(),
        PixelFormat::Yuv420p10,
        ColorRange::Limited,
        vec![
            plane(&planes[0], width),
            plane(&planes[1], width / 2),
            plane(&planes[2], width / 2),
        ],
        &limits,
    )
    .unwrap()
}

fn read(plane: &Plane, x: usize, y: usize) -> u16 {
    let at = y * plane.stride + 2 * x;
    u16::from_le_bytes([plane.data[at], plane.data[at + 1]])
}

/// One losslessly coded layer: its `hvcC` box and its samples.
struct Layer {
    hvcc: Vec<u8>,
    samples: Vec<Vec<u8>>,
}

fn encode(width: u32, height: u32, pictures: &[Planes]) -> Layer {
    let limits = Limits::default();
    let configuration = VideoEncoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain10,
        coded_dimensions: VideoDimensions::new(width, height, &limits).unwrap(),
        input_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        timescale: 24,
        frame_duration: 1,
        // Empty: lossless PCM, so decoding returns the source exactly.
        configuration: Vec::new(),
        color_description: Some(ColorDescription::HDR10),
    };
    let mut encoder = native_hevc_video_encoder_factory()
        .create(&configuration, &limits)
        .unwrap();
    let mut samples = Vec::new();
    for (index, planes) in pictures.iter().enumerate() {
        let picture = frame(width, height, planes);
        samples.extend(
            block_on(encoder.encode(
                FrameIndex(index as u64),
                FrameSource::Cpu(CpuFrameSource {
                    frame: &picture,
                    orientation: Orientation::TopLeft,
                }),
            ))
            .unwrap(),
        );
    }
    samples.extend(block_on(encoder.finish()).unwrap());
    assert_eq!(samples.len(), pictures.len());
    Layer {
        hvcc: encoder.config().decoder_config.clone(),
        samples: samples.into_iter().map(|s| s.data).collect(),
    }
}

/// The VPS, SPS and PPS an `hvcC` box carries, each as coded.
fn parameter_sets(hvcc: &[u8]) -> Vec<Vec<u8>> {
    let body = &hvcc[8..];
    let mut at = 23;
    let mut units = Vec::new();
    for _ in 0..body[22] {
        let count = u16::from_be_bytes([body[at + 1], body[at + 2]]);
        at += 3;
        for _ in 0..count {
            let length = usize::from(u16::from_be_bytes([body[at], body[at + 1]]));
            units.push(body[at + 2..at + 2 + length].to_vec());
            at += 2 + length;
        }
    }
    units
}

fn length_prefixed(units: &[Vec<u8>]) -> Vec<u8> {
    units
        .iter()
        .flat_map(|unit| {
            (unit.len() as u32)
                .to_be_bytes()
                .into_iter()
                .chain(unit.iter().copied())
        })
        .collect()
}

fn split(sample: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    let mut rest = sample;
    while !rest.is_empty() {
        let length = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        units.push(rest[4..4 + length].to_vec());
        rest = &rest[4 + length..];
    }
    units
}

/// `unit` wrapped in a type 63 NAL unit.
fn wrap(unit: &[u8]) -> Vec<u8> {
    let mut wrapped = vec![63 << 1, 1];
    wrapped.extend_from_slice(unit);
    wrapped
}

fn fixed(value: f64) -> Coefficient {
    let int = value.floor();
    Coefficient {
        int: int as i32,
        frac: ((value - int) * f64::from(1u32 << DENOM)).round() as u32,
    }
}

fn unsigned(value: f64) -> UnsignedCoefficient {
    let int = value.floor();
    UnsignedCoefficient {
        int: int as u32,
        frac: ((value - int) * f64::from(1u32 << DENOM)).round() as u32,
    }
}

fn polynomial(coefficients: &[f64]) -> MappingPiece {
    MappingPiece::Polynomial {
        coefficients: coefficients.iter().map(|c| fixed(*c)).collect(),
    }
}

/// Luma: a two-piece polynomial split at code 500. Cb: an order-2 MMR.
/// Cr: linear. All three with a full residual.
const LUMA: [[f64; 3]; 2] = [[0.02, 0.9, 0.1], [-0.05, 1.2, -0.1]];
const MMR_CONSTANT: f64 = 0.05;
const MMR: [[f64; 7]; 2] = [
    [0.1, 0.8, 0.0, 0.2, 0.0, 0.0, 0.0],
    [0.0, 0.05, 0.02, 0.0, 0.0, 0.0, 0.0],
];
const CR: [f64; 2] = [0.03, 0.95];
const NLQ: (u32, f64, f64, f64) = (512, 0.75, 1.0 / 512.0, 0.2);

fn test_rpu() -> Rpu {
    let curve = |inner: &[u32], pieces: Vec<MappingPiece>| {
        let mut pivots = vec![0];
        pivots.extend_from_slice(inner);
        pivots.push(1023);
        MappingComponent {
            pivot_deltas: pivots
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(vec![0], |mut deltas, d| {
                    deltas.push(d);
                    deltas
                }),
            pieces,
        }
    };
    let (offset, slope, threshold, max) = NLQ;
    let nlq = NlqParams {
        nlq_offset: offset,
        vdr_in_max: unsigned(max),
        linear_deadzone_slope: unsigned(slope),
        linear_deadzone_threshold: unsigned(threshold),
    };
    Rpu {
        header: RpuHeader {
            rpu_type: 2,
            rpu_format: 18,
            vdr_rpu_profile: 1,
            vdr_rpu_level: 0,
            sequence_info: Some(SequenceInfo {
                chroma_resampling_explicit_filter_flag: false,
                coefficient_data_type: 0,
                coefficient_log2_denom: DENOM,
                vdr_rpu_normalized_idc: 1,
                bl_video_full_range_flag: false,
                bit_depths: Some(BitDepths {
                    bl_bit_depth_minus8: 2,
                    el_bit_depth_minus8: 2,
                    vdr_bit_depth_minus8: 4,
                    spatial_resampling_filter_flag: false,
                    reserved_zero_3bits: 0,
                    el_spatial_resampling_filter_flag: false,
                    disable_residual_flag: false,
                }),
            }),
            vdr_dm_metadata_present: false,
            prev_vdr_rpu_id: None,
        },
        mapping: Some(RpuMapping {
            vdr_rpu_id: 0,
            mapping_color_space: 0,
            mapping_chroma_format_idc: 0,
            components: [
                curve(&[500], LUMA.iter().map(|c| polynomial(c)).collect()),
                curve(
                    &[],
                    vec![MappingPiece::Mmr {
                        order_minus1: 1,
                        constant: fixed(MMR_CONSTANT),
                        coefficients: MMR.iter().map(|row| row.map(fixed)).collect(),
                    }],
                ),
                curve(&[], vec![polynomial(&CR)]),
            ],
            nlq_method_idc: Some(0),
            num_x_partitions_minus1: 0,
            num_y_partitions_minus1: 0,
            nlq: Some([nlq; 3]),
        }),
        dm: None,
        trailing_bits: RawBits {
            bytes: Vec::new(),
            bit_len: 0,
        },
    }
}

/// The composed picture of `bl` and `el`, computed directly in floating
/// point, as 12-bit planes.
fn reference(bl: &Planes, el: &Planes) -> Planes {
    let (w, h) = (BL.0 as usize, BL.1 as usize);
    let n = |v: u16| f64::from(v) / 1023.0;
    let residual = |e: u16| {
        let (offset, slope, threshold, max) = NLQ;
        let d = f64::from(e) - f64::from(offset);
        if d == 0.0 {
            0.0
        } else {
            (threshold + slope * d.abs() / 1023.0).min(max).copysign(d)
        }
    };
    let out = |v: f64| (v.clamp(0.0, 1.0) * 4095.0).round() as u16;
    let poly = |c: &[f64], x: f64| {
        c.iter()
            .enumerate()
            .map(|(i, c)| c * x.powi(i as i32))
            .sum::<f64>()
    };
    let el_at = |plane: usize, x: usize, y: usize, width: usize| el[plane][(y / 2) * width + x / 2];

    let mut planes: Planes = [Vec::new(), Vec::new(), Vec::new()];
    for y in 0..h {
        for x in 0..w {
            let v = bl[0][y * w + x];
            let piece = if v >= 500 { 1 } else { 0 };
            let mapped = poly(&LUMA[piece], n(v)).clamp(0.0, 1.0);
            planes[0].push(out(mapped + residual(el_at(0, x, y, EL.0 as usize))));
        }
    }
    let (cw, ch) = (w / 2, h / 2);
    for y in 0..ch {
        for x in 0..cw {
            let luma = (n(bl[0][2 * y * w + 2 * x])
                + n(bl[0][2 * y * w + 2 * x + 1])
                + n(bl[0][(2 * y + 1) * w + 2 * x])
                + n(bl[0][(2 * y + 1) * w + 2 * x + 1]))
                / 4.0;
            let (u, v) = (n(bl[1][y * cw + x]), n(bl[2][y * cw + x]));
            let terms = [luma, u, v, luma * u, luma * v, u * v, luma * u * v];
            let cb = MMR_CONSTANT
                + MMR
                    .iter()
                    .enumerate()
                    .map(|(k, row)| {
                        row.iter()
                            .zip(terms)
                            .map(|(c, t)| c * t.powi(k as i32 + 1))
                            .sum::<f64>()
                    })
                    .sum::<f64>();
            let cr = poly(&CR, v);
            let ecw = (EL.0 / 2) as usize;
            planes[1].push(out(cb.clamp(0.0, 1.0) + residual(el_at(1, x, y, ecw))));
            planes[2].push(out(cr.clamp(0.0, 1.0) + residual(el_at(2, x, y, ecw))));
        }
    }
    planes
}

fn assert_matches_reference(frame: &VideoFrame, expected: &Planes) {
    assert_eq!(frame.pixel_format, PixelFormat::Yuv420p12);
    let (w, h) = (BL.0 as usize, BL.1 as usize);
    let mut worst = 0;
    for (plane, (pw, ph)) in [(w, h), (w / 2, h / 2), (w / 2, h / 2)]
        .into_iter()
        .enumerate()
    {
        for y in 0..ph {
            for x in 0..pw {
                let got = i32::from(read(&frame.planes[plane], x, y));
                let want = i32::from(expected[plane][y * pw + x]);
                worst = worst.max((got - want).abs());
            }
        }
    }
    assert!(worst <= TOLERANCE, "largest difference {worst} code values");
}

struct Stream {
    bl_pictures: Vec<Planes>,
    el_pictures: Vec<Planes>,
    bl: Layer,
    el: Layer,
    rpu_nal: Vec<u8>,
}

fn stream() -> Stream {
    let bl_pictures: Vec<Planes> = (0..FRAMES).map(|i| source(BL.0, BL.1, i)).collect();
    let el_pictures: Vec<Planes> = (0..FRAMES).map(|i| source(EL.0, EL.1, i + 7)).collect();
    Stream {
        bl: encode(BL.0, BL.1, &bl_pictures),
        el: encode(EL.0, EL.1, &el_pictures),
        bl_pictures,
        el_pictures,
        rpu_nal: test_rpu().to_hevc_nal().unwrap(),
    }
}

fn config(width: u32, height: u32, hvcc: &[u8]) -> VideoDecoderConfig {
    VideoDecoderConfig {
        codec: Codec::Hevc,
        profile: CodecProfile::HevcMain10,
        coded_dimensions: VideoDimensions::new(width, height, &Limits::default()).unwrap(),
        output_format: PixelFormat::Yuv420p10,
        color_range: ColorRange::Limited,
        hardware: HardwarePreference::Avoid,
        configuration: hvcc.to_vec(),
    }
}

/// The single-track samples: each base-layer sample followed by the RPU
/// and the enhancement layer's units (its parameter sets first, on the
/// first sample) wrapped in type 63 units.
fn single_track(stream: &Stream, with_el: bool) -> Vec<EncodedVideoSample> {
    let el_parameter_sets = parameter_sets(&stream.el.hvcc);
    (0..FRAMES)
        .map(|i| {
            let mut units = split(&stream.bl.samples[i]);
            units.push(stream.rpu_nal.clone());
            if with_el {
                if i == 0 {
                    units.extend(el_parameter_sets.iter().map(|unit| wrap(unit)));
                }
                units.extend(split(&stream.el.samples[i]).iter().map(|unit| wrap(unit)));
            }
            EncodedVideoSample {
                presentation_index: FrameIndex(i as u64),
                random_access: i == 0,
                data: length_prefixed(&units),
            }
        })
        .collect()
}

fn decode(
    decoder: &mut Profile7Decoder,
    base: &[EncodedVideoSample],
    enhancement: Option<&[EncodedVideoSample]>,
) -> Vec<zvidlib::dolby_vision::ComposedVideoFrame> {
    let cancel = CancellationToken::new();
    let mut out = Vec::new();
    for (i, sample) in base.iter().enumerate() {
        out.extend(
            decoder
                .submit(sample, enhancement.map(|el| &el[i]), &cancel)
                .unwrap(),
        );
    }
    out.extend(decoder.drain(&cancel).unwrap());
    assert_eq!(out.len(), FRAMES);
    out
}

#[test]
fn single_track_profile7_composes_to_the_reference() {
    let stream = stream();
    let samples = single_track(&stream, true);

    let unit = split_profile7_sample(&samples[0].data, 4).unwrap();
    let rpu = unit.rpu.expect("the sample carries its RPU");
    assert_eq!(
        (rpu.header, rpu.mapping),
        (test_rpu().header, test_rpu().mapping)
    );
    assert_eq!(
        unit.enhancement_layer.len(),
        3 + split(&stream.el.samples[0]).len()
    );
    assert_eq!(unit.base_layer, stream.bl.samples[0]);

    let mut decoder = Profile7Decoder::new(
        &config(BL.0, BL.1, &stream.bl.hvcc),
        None,
        &Limits::default(),
    )
    .unwrap();
    for (i, composed) in decode(&mut decoder, &samples, None).into_iter().enumerate() {
        assert_eq!(composed.presentation_index, FrameIndex(i as u64));
        let composition = composed.composition;
        assert_eq!(
            composition.outcome,
            CompositionOutcome::Composed(Enhancement::Full)
        );
        assert_eq!(composition.color, ColorDescription::HDR10);
        assert_matches_reference(
            &composition.frame,
            &reference(&stream.bl_pictures[i], &stream.el_pictures[i]),
        );
    }
}

#[test]
fn dual_track_profile7_composes_to_the_reference() {
    let stream = stream();
    let base: Vec<_> = (0..FRAMES)
        .map(|i| EncodedVideoSample {
            presentation_index: FrameIndex(i as u64),
            random_access: i == 0,
            data: stream.bl.samples[i].clone(),
        })
        .collect();
    // The RPU travels in the enhancement-layer track.
    let enhancement: Vec<_> = (0..FRAMES)
        .map(|i| {
            let mut units = split(&stream.el.samples[i]);
            units.push(stream.rpu_nal.clone());
            EncodedVideoSample {
                presentation_index: FrameIndex(i as u64),
                random_access: i == 0,
                data: length_prefixed(&units),
            }
        })
        .collect();
    let mut decoder = Profile7Decoder::new(
        &config(BL.0, BL.1, &stream.bl.hvcc),
        Some(&config(EL.0, EL.1, &stream.el.hvcc)),
        &Limits::default(),
    )
    .unwrap();
    for (i, composed) in decode(&mut decoder, &base, Some(&enhancement))
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            composed.composition.outcome,
            CompositionOutcome::Composed(Enhancement::Full)
        );
        assert_matches_reference(
            &composed.composition.frame,
            &reference(&stream.bl_pictures[i], &stream.el_pictures[i]),
        );
    }
}

#[test]
fn a_stream_without_its_enhancement_layer_falls_back_to_the_base_layer() {
    let stream = stream();
    let samples = single_track(&stream, false);
    let mut decoder = Profile7Decoder::new(
        &config(BL.0, BL.1, &stream.bl.hvcc),
        None,
        &Limits::default(),
    )
    .unwrap();
    for (i, composed) in decode(&mut decoder, &samples, None).into_iter().enumerate() {
        let composition = composed.composition;
        assert_eq!(
            composition.outcome,
            CompositionOutcome::BaseLayerOnly(FallbackReason::MissingEnhancementLayer)
        );
        assert_eq!(composition.color, ColorDescription::HDR10);
        // The base layer comes back as decoded, the lossless source, tagged
        // with its HDR10 color (#979).
        assert_eq!(
            composition.frame,
            frame(BL.0, BL.1, &stream.bl_pictures[i])
                .with_color_description(Some(ColorDescription::HDR10))
        );
    }
}

#[test]
fn an_unusable_enhancement_layer_configuration_is_refused() {
    let stream = stream();
    // A Main-profile track is decoded as Main 10, but this one has no
    // `hvcC` record to decode it with.
    let mut enhancement = config(EL.0, EL.1, &[]);
    enhancement.profile = CodecProfile::HevcMain;
    let error = Profile7Decoder::new(
        &config(BL.0, BL.1, &stream.bl.hvcc),
        Some(&enhancement),
        &Limits::default(),
    )
    .err()
    .expect("the enhancement layer has no configuration record");
    assert_eq!(error.kind(), zvidlib::ErrorKind::InvalidConfiguration);
}
