//! Native HEVC/H.265 decoding with platform acceleration and a dependency-free software fallback.
//!
//! The software decoder is portable and also builds for `wasm32`, where it is the browser's
//! fallback when WebCodecs cannot decode a track (issue #504); the platform backends stay
//! native-only.

// internal — exposed for the criterion benchmark suite; not part of the stable API
#[cfg(not(target_arch = "wasm32"))]
pub mod decode_bench;
// internal — exposed for the stage-attribution example; not part of the stable API
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub use engine::inter_pred::narrow_interp;
// internal — exposed for the stage-attribution example; not part of the stable API
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub use engine::profile as decode_profile;
// internal — the HEVC engine, shared with the encoder crate; not part of the stable API
#[doc(hidden)]
pub use zvidlib_hevc::engine;

#[allow(unused_imports)]
use zvidlib_color::color_convert::{self, StudioMatrix};
#[allow(unused_imports)]
use zvidlib_core::*;
// The platform backends the factory selects between.
#[cfg(all(
    feature = "hardware",
    any(windows, target_os = "linux"),
    target_pointer_width = "64"
))]
use zvidlib_hardware::nvdec;
// internal — the hardware backends' readback seam, re-exported for the
// benchmark suite; not part of the stable API
#[cfg(all(feature = "hardware", not(target_arch = "wasm32")))]
#[allow(unused_imports)]
#[doc(hidden)]
pub use zvidlib_hardware::readback;
#[cfg(all(feature = "hardware", target_os = "macos"))]
use zvidlib_hardware::videotoolbox;
#[cfg(all(feature = "hardware", windows))]
use zvidlib_hardware::windows_mf;
// The containers and conformance harness the tests read their fixtures with.
#[cfg(test)]
#[allow(unused_imports)]
use zvidlib_container::*;

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::{
    CancellationToken, Codec, CodecImplementation, CodecProfile, CodecSupport, ColorRange,
    DecodedVideoFrame, EncodedVideoSample, Error, ErrorKind, FrameIndex, HardwarePreference,
    Limits, PixelFormat, Plane, Result, VideoDecoder, VideoDecoderConfig, VideoDecoderFactory,
    VideoFrame,
};
use engine::hvcc::{HvccRecord, parse_hvcc, split_length_prefixed};
use engine::output::OutputQueue;
use engine::picture::{Picture, Plane as HevcPlane, sub_wh_c};
use engine::sequence::{SequenceDecoder, SequenceError};
use engine::sps::SeqParameterSet;

/// Returns the native HEVC Main, Main 10 and Format Range Extensions decoder backend.
///
/// For 8-bit 4:2:0 Main, `Prefer` and `Require` select NVIDIA NVDEC on supported 64-bit
/// Windows/Linux hosts, D3D11-aware Media Foundation on Windows, or VideoToolbox on macOS.
/// `Prefer` falls back to the dependency-free software decoder when acceleration is unavailable;
/// `Avoid` always selects software. Tracks with more than 8 bits per sample, and Range Extensions
/// tracks (`CodecProfile::HevcRext`: 4:0:0, 4:2:2 and 4:4:4 chroma, and up to 12 bits per sample),
/// are always decoded in software, since none of the accelerated backends is wired for them, so
/// `Require` reports them unavailable.
///
/// Frames are `Rgba8` by default. A 10-bit 4:2:0 track can instead request
/// `PixelFormat::Yuv420p10` output, which returns the decoded Y, U and V samples unchanged in
/// FFmpeg's `yuv420p10le` layout; other bit depths and chroma formats refuse that format.
pub fn native_hevc_video_decoder_factory() -> impl VideoDecoderFactory {
    HevcDecoderFactory
}

#[derive(Clone, Copy, Debug)]
struct HevcDecoderFactory;

impl VideoDecoderFactory for HevcDecoderFactory {
    fn capability(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        if let unsupported @ (CodecSupport::UnsupportedCodec
        | CodecSupport::UnsupportedProfile
        | CodecSupport::InvalidConfiguration { .. }) =
            self.capability_without_hardware(configuration)
        {
            return unsupported;
        }
        let parsed = match ParsedConfiguration::parse(configuration, &Limits::default()) {
            Ok(parsed) => parsed,
            Err(error) => return invalid_configuration(error.message()),
        };
        if configuration.hardware != HardwarePreference::Avoid
            && !parsed.software_only
            && hardware_available(configuration)
        {
            return CodecSupport::Supported {
                implementation: CodecImplementation::Hardware,
            };
        }
        if configuration.hardware == HardwarePreference::Require {
            return CodecSupport::HardwareUnavailable;
        }
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    }

    fn create(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoDecoder>> {
        self.capability_without_hardware(configuration)
            .into_result(&DECODER_SUPPORT_MESSAGES)?;
        let parsed = ParsedConfiguration::parse(configuration, limits)?;
        if configuration.hardware == HardwarePreference::Require && parsed.software_only {
            // Every accelerated backend below is 8-bit 4:2:0 Main only, and would only notice a
            // 10-bit or Range Extensions sequence once decoding had started.
            return Err(Error::new(
                ErrorKind::Unsupported,
                "hardware HEVC decoding is unavailable (no accelerated backend decodes more than 8 bits per sample or chroma other than 4:2:0)",
            ));
        }
        if configuration.hardware != HardwarePreference::Avoid && !parsed.software_only {
            #[cfg_attr(
                any(target_arch = "wasm32", not(feature = "hardware")),
                allow(unused_mut)
            )]
            let mut hardware_errors = Vec::<String>::new();
            #[cfg(all(
                feature = "hardware",
                any(windows, target_os = "linux"),
                target_pointer_width = "64"
            ))]
            match nvdec::create(configuration, limits, &parsed.record) {
                Ok(decoder) => return Ok(decoder),
                Err(error) => hardware_errors.push(format!("NVDEC: {}", error.message())),
            }
            #[cfg(all(feature = "hardware", windows))]
            match windows_mf::create(configuration, limits, &parsed.record) {
                Ok(decoder) => return Ok(decoder),
                Err(error) => {
                    hardware_errors.push(format!("Media Foundation: {}", error.message()));
                }
            }
            #[cfg(all(feature = "hardware", target_os = "macos"))]
            match videotoolbox::create(configuration, limits, &parsed.record) {
                Ok(decoder) => return Ok(decoder),
                Err(error) => {
                    hardware_errors.push(format!("VideoToolbox: {}", error.message()));
                }
            }
            if configuration.hardware == HardwarePreference::Require {
                let detail = if hardware_errors.is_empty() {
                    "no accelerated backend exists for this target".to_owned()
                } else {
                    hardware_errors.join("; ")
                };
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    format!("hardware HEVC decoding is unavailable ({detail})"),
                ));
            }
        }
        Ok(Box::new(HevcDecoder::new(
            configuration.clone(),
            *limits,
            parsed,
        )?))
    }
}

impl HevcDecoderFactory {
    fn capability_without_hardware(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        if configuration.codec != Codec::Hevc {
            return CodecSupport::UnsupportedCodec;
        }
        if !matches!(
            configuration.profile,
            CodecProfile::HevcMain | CodecProfile::HevcMain10 | CodecProfile::HevcRext
        ) {
            return CodecSupport::UnsupportedProfile;
        }
        if !matches!(
            configuration.output_format,
            PixelFormat::Rgba8 | PixelFormat::Yuv420p10
        ) {
            return invalid_configuration(
                "native HEVC decoding outputs Rgba8, or Yuv420p10 for 10-bit 4:2:0 streams",
            );
        }
        // `Yuv420p10` returns the samples unchanged, so only the RGBA conversion depends on the
        // range.
        if configuration.output_format == PixelFormat::Rgba8
            && configuration.color_range != ColorRange::Limited
        {
            return invalid_configuration("native HEVC RGBA output requires limited-range input");
        }
        CodecSupport::Supported {
            implementation: CodecImplementation::Software,
        }
    }
}

fn hardware_available(_configuration: &VideoDecoderConfig) -> bool {
    // The probes for the backends this target builds, in preference order.
    let backends: &[fn(VideoDimensions) -> bool] = &[
        #[cfg(all(
            feature = "hardware",
            any(windows, target_os = "linux"),
            target_pointer_width = "64"
        ))]
        nvdec::is_available,
        #[cfg(all(feature = "hardware", windows))]
        windows_mf::is_available,
        #[cfg(all(feature = "hardware", target_os = "macos"))]
        videotoolbox::is_available,
    ];
    backends
        .iter()
        .any(|is_available| is_available(_configuration.coded_dimensions))
}

fn invalid_configuration(reason: impl Into<String>) -> CodecSupport {
    CodecSupport::InvalidConfiguration {
        reason: reason.into(),
    }
}

#[derive(Debug)]
struct ParsedConfiguration {
    record: HvccRecord,
    /// Whether the track needs more than the accelerated backends' 8-bit 4:2:0: more than 8 bits
    /// per sample in either component, or any other chroma format. Only the software decoder
    /// handles those.
    software_only: bool,
}

impl ParsedConfiguration {
    fn parse(configuration: &VideoDecoderConfig, limits: &Limits) -> Result<Self> {
        if configuration.configuration.len() as u64 > limits.max_allocation_bytes {
            return Err(limit("HEVC configuration exceeds the allocation limit"));
        }
        let payload = zvidlib_core::avc_config::configuration_record_payload(
            &configuration.configuration,
            "hvcC",
            "HEVC",
        )?;
        let record = parse_hvcc(payload)
            .map_err(|error| malformed(format!("invalid hvcC configuration: {error}")))?;
        let max_bit_depth_minus8 = max_bit_depth_minus8(configuration.profile);
        let profile_idc_allowed = match configuration.profile {
            // A Main 10 decoder also decodes Main.
            CodecProfile::HevcMain10 => matches!(record.general_profile_idc, 1 | 2),
            // The Range Extensions profiles' decoders also decode Main and Main 10 (§A.3.5).
            CodecProfile::HevcRext => matches!(record.general_profile_idc, 1 | 2 | 4),
            _ => record.general_profile_idc == 1,
        };
        if !profile_idc_allowed
            || record.bit_depth_luma_minus8 > max_bit_depth_minus8
            || record.bit_depth_chroma_minus8 > max_bit_depth_minus8
            || !chroma_format_allowed(configuration.profile, record.chroma_format_idc)
        {
            return Err(Error::new(
                ErrorKind::Unsupported,
                match configuration.profile {
                    CodecProfile::HevcMain10 => {
                        "native HEVC decoder requires an 8- to 10-bit 4:2:0 Main or Main 10 hvcC configuration"
                    }
                    CodecProfile::HevcRext => {
                        "native HEVC decoder requires an 8- to 12-bit Main, Main 10 or Range Extensions hvcC configuration"
                    }
                    _ => {
                        "native HEVC decoder requires an 8-bit 4:2:0 Main-profile hvcC configuration"
                    }
                },
            ));
        }
        let sps_unit = record
            .nal_units
            .iter()
            .find(|unit| unit.header.nal_unit_type == 33)
            .ok_or_else(|| malformed("hvcC configuration does not contain an SPS"))?;
        let sps = SeqParameterSet::parse(&sps_unit.rbsp)
            .map_err(|error| malformed(format!("invalid HEVC SPS: {error}")))?;
        validate_sps(&sps, configuration, limits)?;
        let software_only = !is_main_8bit_420(
            record.bit_depth_luma_minus8,
            record.bit_depth_chroma_minus8,
            record.chroma_format_idc,
        ) || !is_main_8bit_420(
            sps.bit_depth_luma_minus8,
            sps.bit_depth_chroma_minus8,
            sps.chroma_format_idc,
        );
        if configuration.output_format == PixelFormat::Yuv420p10
            && (sps.bit_depth_luma_minus8 != 2
                || sps.bit_depth_chroma_minus8 != 2
                || sps.chroma_format_idc != 1)
        {
            // Issue #756: the format carries 10-bit samples unchanged; widening 8- or 9-bit
            // samples, or narrowing 12-bit ones, would misrepresent them, and it has no layout for
            // any chroma format but 4:2:0 (#887).
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Yuv420p10 output requires a 10-bit 4:2:0 HEVC stream",
            ));
        }
        Ok(Self {
            record,
            software_only,
        })
    }
}

/// The [`CodecSupport`] errors [`VideoDecoderFactory::create`] reports. The
/// capability check `create` runs never asks about hardware, so
/// `hardware_unavailable` is only a fallback.
const DECODER_SUPPORT_MESSAGES: CodecSupportMessages = CodecSupportMessages {
    unsupported_codec: "native HEVC decoder requires HEVC",
    unsupported_profile: "native HEVC decoder supports the Main, Main 10 and Range Extensions profiles",
    hardware_unavailable: "native HEVC decoder does not support this configuration",
};

/// The deepest samples `profile` allows, as `bit_depth_*_minus8`: 8 bits for Main, 10 for
/// Main 10, and 12 for the Range Extensions profiles zvidlib decodes (Main 12, Main 4:2:2 12,
/// Main 4:4:4 12 and Monochrome 12; the 16-bit ones are out of scope).
fn max_bit_depth_minus8(profile: CodecProfile) -> u8 {
    match profile {
        CodecProfile::HevcMain10 => 2,
        CodecProfile::HevcRext => 4,
        _ => 0,
    }
}

/// Whether a configuration describes 8-bit 4:2:0 video, the only layout the platform decoders
/// take; anything else stays on the software decoder.
fn is_main_8bit_420(luma_minus8: u8, chroma_minus8: u8, chroma_format_idc: u8) -> bool {
    luma_minus8 == 0 && chroma_minus8 == 0 && chroma_format_idc == 1
}

/// Whether `profile` allows `chroma_format_idc`: 4:2:0 for Main and Main 10, and monochrome,
/// 4:2:0, 4:2:2 or 4:4:4 for the Range Extensions profiles (#887).
fn chroma_format_allowed(profile: CodecProfile, chroma_format_idc: u8) -> bool {
    match profile {
        CodecProfile::HevcRext => chroma_format_idc <= 3,
        _ => chroma_format_idc == 1,
    }
}

fn validate_sps(
    sps: &SeqParameterSet,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<()> {
    let max_bit_depth_minus8 = max_bit_depth_minus8(configuration.profile);
    // `separate_color_plane_flag` codes 4:4:4 as three monochrome pictures, which no profile
    // zvidlib decodes allows.
    if !chroma_format_allowed(configuration.profile, sps.chroma_format_idc)
        || sps.separate_color_plane_flag
        || sps.bit_depth_luma_minus8 > max_bit_depth_minus8
        || sps.bit_depth_chroma_minus8 > max_bit_depth_minus8
    {
        return Err(Error::new(
            ErrorKind::Unsupported,
            match configuration.profile {
                CodecProfile::HevcMain10 => {
                    "native HEVC decoder requires SPS 8- to 10-bit 4:2:0 syntax"
                }
                CodecProfile::HevcRext => {
                    "native HEVC decoder requires SPS 8- to 12-bit syntax without separate color planes"
                }
                _ => "native HEVC decoder requires SPS Main-profile 8-bit 4:2:0 syntax",
            },
        ));
    }
    if sps.pic_width_in_luma_samples > limits.max_width
        || sps.pic_height_in_luma_samples > limits.max_height
    {
        return Err(limit("HEVC SPS coded dimensions exceed configured limits"));
    }
    let (sub_width, sub_height) = sub_wh_c(sps.chroma_format_idc);
    let cropped_width = usize::try_from(sps.pic_width_in_luma_samples)
        .ok()
        .and_then(|width| {
            let crop = usize::try_from(
                sps.conformance_window.left_offset + sps.conformance_window.right_offset,
            )
            .ok()?
            .checked_mul(sub_width)?;
            width.checked_sub(crop)
        })
        .ok_or_else(|| malformed("HEVC SPS horizontal conformance window is invalid"))?;
    let cropped_height = usize::try_from(sps.pic_height_in_luma_samples)
        .ok()
        .and_then(|height| {
            let crop = usize::try_from(
                sps.conformance_window.top_offset + sps.conformance_window.bottom_offset,
            )
            .ok()?
            .checked_mul(sub_height)?;
            height.checked_sub(crop)
        })
        .ok_or_else(|| malformed("HEVC SPS vertical conformance window is invalid"))?;
    if cropped_width != configuration.coded_dimensions.width as usize
        || cropped_height != configuration.coded_dimensions.height as usize
    {
        return Err(malformed(
            "HEVC SPS display dimensions do not match decoder configuration",
        ));
    }
    let pixels = u64::from(sps.pic_width_in_luma_samples)
        .checked_mul(u64::from(sps.pic_height_in_luma_samples))
        .ok_or_else(|| limit("HEVC picture dimensions overflow"))?;
    // Each sample is an `i32`: four bytes of luma per pixel, plus the two chroma planes'
    // share of it.
    let bytes_per_pixel = match sps.chroma_format_idc {
        0 => 4,
        1 => 6,
        2 => 8,
        _ => 12,
    };
    let picture_bytes = pixels
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| limit("HEVC picture allocation overflows"))?;
    let output_bytes = u64::from(configuration.coded_dimensions.width)
        .checked_mul(u64::from(configuration.coded_dimensions.height))
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| limit("HEVC RGBA output allocation overflows"))?;
    let ordering = sps.sub_layer_ordering_info[usize::from(sps.max_sub_layers_minus1)];
    let retained_pictures = u64::from(ordering.max_dec_pic_buffering_minus1)
        .checked_add(2)
        .ok_or_else(|| limit("HEVC decoded-picture-buffer size overflows"))?;
    let decoder_bytes = picture_bytes
        .checked_mul(retained_pictures)
        .and_then(|value| value.checked_add(output_bytes))
        .ok_or_else(|| limit("HEVC decoder allocation budget overflows"))?;
    if decoder_bytes > limits.max_allocation_bytes {
        return Err(limit(
            "HEVC decoded-picture buffer exceeds the allocation limit",
        ));
    }
    Ok(())
}

#[derive(Debug)]
struct HevcDecoder {
    configuration: VideoDecoderConfig,
    limits: Limits,
    configuration_nals: Vec<engine::nal::NalUnit>,
    nal_length_size: usize,
    sequence: SequenceDecoder,
    /// The §C.5.2 output process: bumping, `pic_output_flag`, and
    /// `no_output_of_prior_pics_flag` (issue #926).
    output: OutputQueue,
    presentation_indexes: BinaryHeap<Reverse<FrameIndex>>,
    /// Whether a caller wants the pictures being decoded, or is only walking past them.
    output_wanted: bool,
}

impl HevcDecoder {
    fn new(
        configuration: VideoDecoderConfig,
        limits: Limits,
        parsed: ParsedConfiguration,
    ) -> Result<Self> {
        let configuration_nals = parsed.record.nal_units;
        let nal_length_size = parsed.record.length_size;
        let mut decoder = Self {
            configuration,
            limits,
            configuration_nals,
            nal_length_size,
            sequence: SequenceDecoder::new(),
            output: OutputQueue::new(),
            presentation_indexes: BinaryHeap::new(),
            output_wanted: true,
        };
        decoder.reinitialize()?;
        Ok(decoder)
    }

    fn reinitialize(&mut self) -> Result<()> {
        self.sequence = SequenceDecoder::new();
        for unit in self.configuration_nals.clone() {
            self.sequence.push_nal_unit(unit).map_err(sequence_error)?;
        }
        self.output.clear();
        self.presentation_indexes.clear();
        Ok(())
    }

    fn collect(&mut self, flush: bool) -> Result<Vec<DecodedVideoFrame>> {
        let pictures = self.collect_pictures_with_matrix(flush)?;
        if !self.output_wanted {
            // The pictures are still taken from the output queue above, which is what keeps the
            // decoder's own bookkeeping straight; only their conversion is skipped.
            return Ok(Vec::new());
        }
        let mut output = Vec::with_capacity(pictures.len());
        for (presentation_index, picture, matrix) in pictures {
            output.push(DecodedVideoFrame {
                presentation_index,
                frame: match self.configuration.output_format {
                    PixelFormat::Yuv420p10 => {
                        picture_to_yuv420p10(&picture, &self.configuration, &self.limits)?
                    }
                    _ => picture_to_rgba(&picture, matrix, &self.configuration, &self.limits)?,
                },
            });
        }
        Ok(output)
    }

    /// The output pictures ready at this point, in presentation order, before
    /// color conversion.
    ///
    /// Issue #220: this is the decoder's own product. [`collect`] converts each
    /// one to RGBA, which is the round trip an application pays but is not
    /// decoding, and `hevc_decoder_bench` times the two intervals separately so
    /// a whole-frame SIMD ratio is not diluted by a stage no HEVC kernel
    /// touches.
    ///
    /// [`collect`]: Self::collect
    fn collect_pictures(&mut self, flush: bool) -> Result<Vec<(FrameIndex, Picture)>> {
        Ok(self
            .collect_pictures_with_matrix(flush)?
            .into_iter()
            .map(|(index, picture, _)| (index, picture))
            .collect())
    }

    /// [`collect_pictures`], with the matrix each picture's `Rgba8` conversion
    /// uses: its SPS VUI `matrix_coeffs`, or BT.601 when none is signaled
    /// (issue #1021).
    ///
    /// [`collect_pictures`]: Self::collect_pictures
    fn collect_pictures_with_matrix(
        &mut self,
        flush: bool,
    ) -> Result<Vec<(FrameIndex, Picture, StudioMatrix)>> {
        self.output.extend(self.sequence.take_decoded());
        if flush {
            self.output.flush();
        }
        let mut output = Vec::new();
        for decoded in self.output.take_ready() {
            let presentation_index = self
                .presentation_indexes
                .pop()
                .ok_or_else(|| {
                    malformed("HEVC decoder produced a picture without a submitted identity")
                })?
                .0;
            let matrix = decoded
                .matrix_coeffs
                .map_or(StudioMatrix::BT601, StudioMatrix::from_matrix_coefficients);
            output.push((presentation_index, decoded.picture, matrix));
        }
        Ok(output)
    }

    /// Parses one access unit into the sequence decoder, without collecting
    /// anything it made ready.
    ///
    /// The push and the collect are separate so [`VideoDecoder::submit`] and
    /// the benchmark surface's picture-only path share exactly the same
    /// bitstream handling and differ only in what they do with the result.
    fn push_sample(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<()> {
        check_canceled(cancellation)?;
        if sample.data.len() as u64 > self.limits.max_allocation_bytes {
            return Err(limit("HEVC access unit exceeds the allocation limit"));
        }
        let units = split_length_prefixed(&sample.data, self.nal_length_size)
            .map_err(|error| malformed(format!("invalid HEVC access unit: {error}")))?;
        self.presentation_indexes
            .push(Reverse(sample.presentation_index));
        let skipped_before = self.sequence.skipped_pictures();
        let result = catch_unwind(AssertUnwindSafe(|| {
            for unit in units {
                self.sequence.push_nal_unit(unit)?;
            }
            Ok::<(), SequenceError>(())
        }));
        match result {
            Ok(Ok(())) => {
                // A leading picture the decoder discarded because decoding
                // started at its IRAP will never be output, so its identity
                // must not be handed to the next picture that is.
                if self.sequence.skipped_pictures() != skipped_before {
                    self.presentation_indexes
                        .retain(|Reverse(index)| *index != sample.presentation_index);
                }
                Ok(())
            }
            Ok(Err(error)) => Err(sequence_error(error)),
            Err(_) => Err(malformed(
                "HEVC bitstream triggered an invalid decoder state",
            )),
        }
    }

    /// Decodes one access unit and stops at the decoded pictures.
    ///
    /// The picture-only half of the issue #220 split, used by
    /// [`crate::hevc_decoder_bench`].
    #[cfg(not(target_arch = "wasm32"))]
    fn submit_pictures(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<Picture>> {
        self.push_sample(sample, cancellation)?;
        Ok(self
            .collect_pictures(false)?
            .into_iter()
            .map(|(_, picture)| picture)
            .collect())
    }
}

impl VideoDecoder for HevcDecoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        self.push_sample(sample, cancellation)?;
        self.collect(false)
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        check_canceled(cancellation)?;
        match catch_unwind(AssertUnwindSafe(|| self.sequence.flush())) {
            Ok(Ok(())) => self.collect(true),
            Ok(Err(error)) => Err(sequence_error(error)),
            Err(_) => Err(malformed(
                "HEVC bitstream triggered an invalid decoder state while draining",
            )),
        }
    }

    fn reset(&mut self) -> Result<()> {
        self.reinitialize()
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        self.output_wanted = wanted;
    }
}

/// Issue #756: returns a 10-bit picture's samples unchanged as a `Yuv420p10` frame, each sample
/// a little-endian 16-bit word in tightly packed rows, cropped to the display dimensions the same
/// way [`picture_to_rgba`] crops.
fn picture_to_yuv420p10(
    picture: &Picture,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    if picture.chroma_array_type() != 1
        || picture.bit_depth_luma() != 10
        || picture.bit_depth_chroma() != 10
    {
        return Err(malformed(
            "Yuv420p10 output requires 10-bit 4:2:0 HEVC pictures, but this picture is not",
        ));
    }
    let width = configuration.coded_dimensions.width as usize;
    let height = configuration.coded_dimensions.height as usize;
    let chroma_width = width.div_ceil(2);
    let chroma_height = height.div_ceil(2);
    let (source_chroma_width, source_chroma_height) = picture.plane_dims(HevcPlane::Cb);
    if picture.width_luma() < width
        || picture.height_luma() < height
        || source_chroma_width < chroma_width
        || source_chroma_height < chroma_height
    {
        return Err(malformed(
            "decoded HEVC picture is smaller than its display dimensions",
        ));
    }
    let length = (width * height)
        .checked_add(chroma_width * chroma_height * 2)
        .and_then(|samples| samples.checked_mul(2))
        .ok_or_else(|| limit("HEVC Yuv420p10 allocation overflows"))?;
    if length as u64 > limits.max_allocation_bytes {
        return Err(limit("HEVC Yuv420p10 output exceeds the allocation limit"));
    }
    let plane = |samples: &[u16], source_width: usize, width: usize, height: usize| {
        let mut data = Vec::with_capacity(width * height * 2);
        for row in samples.chunks_exact(source_width).take(height) {
            for &sample in &row[..width] {
                data.extend_from_slice(&sample.to_le_bytes());
            }
        }
        Plane {
            data,
            stride: width * 2,
        }
    };
    VideoFrame::new(
        configuration.coded_dimensions,
        PixelFormat::Yuv420p10,
        configuration.color_range,
        vec![
            plane(
                picture.plane(HevcPlane::Luma),
                picture.width_luma(),
                width,
                height,
            ),
            plane(
                picture.plane(HevcPlane::Cb),
                source_chroma_width,
                chroma_width,
                chroma_height,
            ),
            plane(
                picture.plane(HevcPlane::Cr),
                source_chroma_width,
                chroma_width,
                chroma_height,
            ),
        ],
        limits,
    )
}

/// Issue #189 stage attribution: color conversion is not decoding, but it is
/// on the path every whole-frame measurement takes, so it is reported as its
/// own stage rather than left in the unattributed remainder.
fn picture_to_rgba(
    picture: &Picture,
    matrix: StudioMatrix,
    configuration: &VideoDecoderConfig,
    limits: &Limits,
) -> Result<VideoFrame> {
    let _profile = engine::profile::scope(engine::profile::Stage::ColorConvert);
    let max_bit_depth = 8 + max_bit_depth_minus8(configuration.profile);
    let chroma_array_type = picture.chroma_array_type();
    if !chroma_format_allowed(configuration.profile, chroma_array_type)
        || !(8..=max_bit_depth).contains(&picture.bit_depth_luma())
        || (chroma_array_type != 0 && !(8..=max_bit_depth).contains(&picture.bit_depth_chroma()))
    {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "decoded HEVC picture is not in a chroma format and bit depth its profile allows",
        ));
    }
    let width = configuration.coded_dimensions.width as usize;
    let height = configuration.coded_dimensions.height as usize;
    if picture.width_luma() < width || picture.height_luma() < height {
        return Err(malformed(
            "decoded HEVC picture is smaller than its display dimensions",
        ));
    }
    let stride = width
        .checked_mul(4)
        .ok_or_else(|| limit("HEVC RGBA stride overflows"))?;
    let length = stride
        .checked_mul(height)
        .ok_or_else(|| limit("HEVC RGBA allocation overflows"))?;
    if length as u64 > limits.max_allocation_bytes {
        return Err(limit("HEVC RGBA output exceeds the allocation limit"));
    }
    let luma = picture.plane(HevcPlane::Luma);
    let cb = picture.plane(HevcPlane::Cb);
    let cr = picture.plane(HevcPlane::Cr);
    let chroma_width = picture.plane_dims(HevcPlane::Cb).0;
    let mut rgba = vec![0_u8; length];
    if chroma_array_type == 1 && picture.bit_depth_luma() == 8 && picture.bit_depth_chroma() == 8 {
        color_convert::convert_yuv420_to_rgba(
            matrix,
            luma,
            picture.width_luma(),
            cb,
            cr,
            chroma_width,
            width,
            height,
            &mut rgba,
            stride,
        );
    } else {
        // Main 10 (#508) and the Range Extensions chroma formats and bit depths (#887).
        let (sub_width, sub_height) = sub_wh_c(chroma_array_type);
        let chroma = (chroma_array_type != 0).then_some(color_convert::ChromaPlanes {
            cb,
            cr,
            stride: chroma_width,
            bit_depth: picture.bit_depth_chroma(),
            subsampled_x: sub_width == 2,
            subsampled_y: sub_height == 2,
        });
        color_convert::convert_high_bit_depth_yuv_to_rgba(
            matrix,
            luma,
            picture.width_luma(),
            picture.bit_depth_luma(),
            chroma,
            width,
            height,
            &mut rgba,
            stride,
        );
    }
    VideoFrame::new(
        configuration.coded_dimensions,
        PixelFormat::Rgba8,
        configuration.color_range,
        vec![Plane { data: rgba, stride }],
        limits,
    )
}

fn check_canceled(cancellation: &CancellationToken) -> Result<()> {
    if cancellation.is_canceled() {
        Err(Error::new(ErrorKind::Canceled, "codec operation canceled"))
    } else {
        Ok(())
    }
}

fn sequence_error(error: SequenceError) -> Error {
    match error {
        SequenceError::Unsupported(message) => Error::new(ErrorKind::Unsupported, message),
        other => malformed(format!("invalid HEVC bitstream: {other}")),
    }
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

fn limit(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::ResourceLimit, message)
}

/// The SIMD dispatch sites in this crate, each with the instruction set it
/// resolves to right now. `zvidlib::simd::active_by_site` reports every crate's
/// sites together and documents what each one covers.
#[doc(hidden)]
#[must_use]
pub fn simd_sites() -> Vec<(&'static str, SimdIsa)> {
    // The HEVC kernels have no vector backend on `wasm32`, so they are not
    // reported there.
    #[cfg(target_arch = "wasm32")]
    return Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    vec![
        (
            "hevc_prediction_filters",
            engine::simd::detected_isa().as_simd_isa(),
        ),
        (
            "hevc_transforms",
            engine::transform_simd::detected().as_simd_isa(),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_configuration_without_panicking() {
        let limits = Limits::default();
        let configuration = VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: crate::VideoDimensions::new(16, 16, &limits).unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: vec![1, 2, 3],
        };
        let support = native_hevc_video_decoder_factory().capability(&configuration);
        assert!(matches!(support, CodecSupport::InvalidConfiguration { .. }));
    }

    fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
        use std::task::{Context, Poll, Waker};
        let mut future = std::pin::pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
        }
    }

    /// An MP4 fixture's decoder configuration, for `Rgba8` output, and its decode-order samples.
    fn mp4_fixture(
        bytes: &[u8],
        profile: CodecProfile,
        hardware: HardwarePreference,
    ) -> (VideoDecoderConfig, Vec<EncodedVideoSample>) {
        use crate::Mp4DemuxerOptions;
        use crate::io::MemorySource;
        use crate::mp4_demux::Mp4Demuxer;

        let limits = Limits::default();
        let source = MemorySource::new(bytes.to_vec());
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = &movie.tracks[0];
        let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
        let configuration = VideoDecoderConfig {
            codec: Codec::Hevc,
            profile,
            coded_dimensions: track.dimensions.unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware,
            configuration: track.decoder_config.clone(),
        };
        (configuration, samples)
    }

    /// The 12-frame HEVC Main 10 fixture's decoder configuration and decode-order samples.
    fn main10_fixture(
        profile: CodecProfile,
        hardware: HardwarePreference,
    ) -> (VideoDecoderConfig, Vec<EncodedVideoSample>) {
        mp4_fixture(
            include_bytes!("../tests/fixtures/bbb_hevc_main10_128x72.mp4"),
            profile,
            hardware,
        )
    }

    /// The `f64` limited-range conversion of one picture sample with the matrix `Kr`/`Kb`
    /// gives, rounded to 8 bits.
    fn reference_rgb(picture: &Picture, (kr, kb): (f64, f64), x: usize, y: usize) -> [u8; 3] {
        let scale =
            |sample: u16, bit_depth: u8| f64::from(sample) / f64::from(1_u32 << (bit_depth - 8));
        let (chroma_width, _) = picture.plane_dims(HevcPlane::Cb);
        let chroma_at = (y / 2) * chroma_width + x / 2;
        let depth_c = picture.bit_depth_chroma();
        let luma = (scale(
            picture.plane(HevcPlane::Luma)[y * picture.width_luma() + x],
            picture.bit_depth_luma(),
        ) - 16.0)
            / 219.0;
        let pb = (scale(picture.plane(HevcPlane::Cb)[chroma_at], depth_c) - 128.0) / 224.0;
        let pr = (scale(picture.plane(HevcPlane::Cr)[chroma_at], depth_c) - 128.0) / 224.0;
        let red = luma + 2.0 * (1.0 - kr) * pr;
        let blue = luma + 2.0 * (1.0 - kb) * pb;
        let green = (luma - kr * red - kb * blue) / (1.0 - kr - kb);
        [red, green, blue].map(|value| (value * 255.0).round().clamp(0.0, 255.0) as u8)
    }

    /// Issue #1021: `Rgba8` output converts with the matrix the SPS VUI signals. An 8-bit
    /// BT.709 stream (the SIMD kernel) and a 10-bit BT.2020 NCL one (the high-bit-depth kernel)
    /// each decode, through `VideoDecoder`, to within three 8-bit steps of the `f64` conversion
    /// of their own decoded samples with that matrix, the fixed-point kernel's floor error; the
    /// BT.601 conversion every picture used to get is further off than that.
    ///
    /// The fixtures are three frames of FFmpeg's `testsrc2` at 64x48, encoded by libx265 with
    /// `-x265-params colormatrix=bt709:colorprim=bt709:transfer=bt709` (yuv420p) and
    /// `colormatrix=bt2020nc:colorprim=bt2020:transfer=smpte2084` (yuv420p10le).
    #[test]
    fn rgba_output_converts_with_the_signaled_matrix() {
        use zvidlib_color::MatrixCoefficients;

        let limits = Limits::default();
        let cancellation = CancellationToken::new();
        for (bytes, profile, code, matrix) in [
            (
                &include_bytes!("../tests/fixtures/testsrc2_hevc_bt709_64x48.mp4")[..],
                CodecProfile::HevcMain,
                1,
                MatrixCoefficients::Bt709,
            ),
            (
                &include_bytes!("../tests/fixtures/testsrc2_hevc_main10_bt2020_64x48.mp4")[..],
                CodecProfile::HevcMain10,
                9,
                MatrixCoefficients::Bt2020Ncl,
            ),
        ] {
            let (configuration, samples) = mp4_fixture(bytes, profile, HardwarePreference::Avoid);
            let new_decoder = || {
                let parsed = ParsedConfiguration::parse(&configuration, &limits).unwrap();
                HevcDecoder::new(configuration.clone(), limits, parsed).unwrap()
            };

            let mut decoder = new_decoder();
            let mut frames = Vec::new();
            for sample in &samples {
                frames.extend(decoder.submit(sample, &cancellation).unwrap());
            }
            frames.extend(decoder.drain(&cancellation).unwrap());
            frames.sort_by_key(|frame| frame.presentation_index);

            let mut decoder = new_decoder();
            let mut pictures = Vec::new();
            for sample in &samples {
                decoder.push_sample(sample, &cancellation).unwrap();
                pictures.extend(decoder.collect_pictures_with_matrix(false).unwrap());
            }
            decoder.sequence.flush().unwrap();
            pictures.extend(decoder.collect_pictures_with_matrix(true).unwrap());
            pictures.sort_by_key(|(index, ..)| *index);

            assert_eq!(frames.len(), samples.len());
            assert_eq!(pictures.len(), frames.len());
            let (width, height) = (
                configuration.coded_dimensions.width as usize,
                configuration.coded_dimensions.height as usize,
            );
            let (mut worst, mut worst_bt601) = (0, 0);
            for (frame, (_, picture, studio)) in frames.iter().zip(&pictures) {
                assert_eq!(*studio, StudioMatrix::from_matrix_coefficients(code));
                assert_eq!(frame.frame.pixel_format, PixelFormat::Rgba8);
                let plane = &frame.frame.planes[0];
                for y in 0..height {
                    for x in 0..width {
                        let got = &plane.data[y * plane.stride + x * 4..][..3];
                        let expected = reference_rgb(picture, matrix.kr_kb(), x, y);
                        let bt601 = reference_rgb(picture, MatrixCoefficients::Bt601.kr_kb(), x, y);
                        for channel in 0..3 {
                            worst = worst.max(got[channel].abs_diff(expected[channel]));
                            worst_bt601 = worst_bt601.max(got[channel].abs_diff(bt601[channel]));
                        }
                    }
                }
            }
            assert!(worst <= 3, "{matrix:?}: {worst} steps from the reference");
            assert!(
                worst_bt601 > 3,
                "{matrix:?}: the fixture has to tell its matrix from BT.601"
            );
        }
    }

    /// Issue #508: the 10-bit samples themselves are FFmpeg's `yuv420p10le` decode of the same
    /// fixture exactly, and their RGBA conversion is the fixture's, which applies the documented
    /// matrix to that FFmpeg decode.
    #[test]
    fn main10_pictures_match_an_independent_reference_decode() {
        let digests = |fixture: &str| {
            fixture
                .lines()
                .map(|line| line.split_once(' ').unwrap().1.to_owned())
                .collect::<Vec<_>>()
        };
        let expected = digests(include_str!(
            "../tests/fixtures/bbb_hevc_main10_128x72_yuv420p10le.sha256"
        ));
        let expected_rgba = digests(include_str!(
            "../tests/fixtures/bbb_hevc_main10_128x72_rgba.sha256"
        ));
        let limits = Limits::default();
        let (configuration, samples) =
            main10_fixture(CodecProfile::HevcMain10, HardwarePreference::Avoid);
        let parsed = ParsedConfiguration::parse(&configuration, &limits).unwrap();
        assert!(parsed.software_only);
        let mut decoder = HevcDecoder::new(configuration.clone(), limits, parsed).unwrap();
        let cancellation = CancellationToken::new();
        let mut pictures = Vec::new();
        for sample in &samples {
            decoder.push_sample(sample, &cancellation).unwrap();
            pictures.extend(decoder.collect_pictures(false).unwrap());
        }
        decoder.sequence.flush().unwrap();
        pictures.extend(decoder.collect_pictures(true).unwrap());
        pictures.sort_by_key(|(index, _)| *index);

        assert_eq!(pictures.len(), expected.len());
        for (((index, picture), expected), expected_rgba) in
            pictures.iter().zip(&expected).zip(&expected_rgba)
        {
            assert_eq!(picture.bit_depth_luma(), 10);
            assert_eq!(picture.bit_depth_chroma(), 10);
            let digest = crate::conformance::FrameDigest(crate::conformance::sha256(
                &picture.to_planar_le16(),
            ));
            assert_eq!(&digest.to_hex(), expected, "frame {}", index.0);
            let rgba =
                picture_to_rgba(picture, StudioMatrix::BT601, &configuration, &limits).unwrap();
            let digest = crate::conformance::FrameDigest::from_frame(&rgba).unwrap();
            assert_eq!(&digest.to_hex(), expected_rgba, "frame {} RGBA", index.0);
        }
    }

    /// Issue #887: the samples of every Range Extensions fixture (4:2:2 10-bit, 4:4:4 8- and
    /// 12-bit, monochrome) are FFmpeg's decode of it exactly, frame for frame in presentation
    /// order, before any color conversion.
    #[test]
    fn range_extensions_pictures_match_an_independent_reference_decode() {
        use crate::Mp4DemuxerOptions;
        use crate::io::MemorySource;
        use crate::mp4_demux::Mp4Demuxer;

        let fixtures: [(&[u8], &str, u8, u8); 4] = [
            (
                include_bytes!("../tests/fixtures/bbb_hevc_main422_10_128x72.mp4"),
                include_str!("../tests/fixtures/bbb_hevc_main422_10_128x72_yuv422p10le.sha256"),
                2,
                10,
            ),
            (
                include_bytes!("../tests/fixtures/bbb_hevc_main444_128x72.mp4"),
                include_str!("../tests/fixtures/bbb_hevc_main444_128x72_yuv444p.sha256"),
                3,
                8,
            ),
            (
                include_bytes!("../tests/fixtures/bbb_hevc_main444_12_128x72.mp4"),
                include_str!("../tests/fixtures/bbb_hevc_main444_12_128x72_yuv444p12le.sha256"),
                3,
                12,
            ),
            (
                include_bytes!("../tests/fixtures/bbb_hevc_monochrome_128x72.mp4"),
                include_str!("../tests/fixtures/bbb_hevc_monochrome_128x72_gray.sha256"),
                0,
                8,
            ),
        ];
        let limits = Limits::default();
        let cancellation = CancellationToken::new();
        for (mp4, expected, chroma_array_type, bit_depth) in fixtures {
            let expected = expected
                .lines()
                .map(|line| line.split_once(' ').unwrap().1.to_owned())
                .collect::<Vec<_>>();
            let source = MemorySource::new(mp4.to_vec());
            let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
            let track = &movie.tracks[0];
            let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
            let configuration = VideoDecoderConfig {
                codec: Codec::Hevc,
                profile: CodecProfile::HevcRext,
                coded_dimensions: track.dimensions.unwrap(),
                output_format: PixelFormat::Rgba8,
                color_range: ColorRange::Limited,
                hardware: HardwarePreference::Avoid,
                configuration: track.decoder_config.clone(),
            };
            let parsed = ParsedConfiguration::parse(&configuration, &limits).unwrap();
            assert!(parsed.software_only);
            let mut decoder = HevcDecoder::new(configuration, limits, parsed).unwrap();
            let mut pictures = Vec::new();
            for sample in &samples {
                decoder.push_sample(sample, &cancellation).unwrap();
                pictures.extend(decoder.collect_pictures(false).unwrap());
            }
            decoder.sequence.flush().unwrap();
            pictures.extend(decoder.collect_pictures(true).unwrap());
            pictures.sort_by_key(|(index, _)| *index);

            assert_eq!(pictures.len(), expected.len());
            for ((index, picture), expected) in pictures.iter().zip(&expected) {
                assert_eq!(picture.chroma_array_type(), chroma_array_type);
                assert_eq!(picture.bit_depth_luma(), bit_depth);
                let samples = picture
                    .to_planar_u8()
                    .unwrap_or_else(|| picture.to_planar_le16());
                let digest = crate::conformance::FrameDigest(crate::conformance::sha256(&samples));
                assert_eq!(
                    &digest.to_hex(),
                    expected,
                    "chroma {chroma_array_type}, {bit_depth}-bit, frame {}",
                    index.0
                );
            }
        }
    }

    #[test]
    fn main10_is_decoded_in_software_whatever_the_hardware_preference() {
        let factory = native_hevc_video_decoder_factory();
        for hardware in [HardwarePreference::Avoid, HardwarePreference::Prefer] {
            let (configuration, _) = main10_fixture(CodecProfile::HevcMain10, hardware);
            assert_eq!(
                factory.capability(&configuration),
                CodecSupport::Supported {
                    implementation: CodecImplementation::Software
                },
                "{hardware:?}"
            );
        }
        let (configuration, _) =
            main10_fixture(CodecProfile::HevcMain10, HardwarePreference::Require);
        assert_eq!(
            factory.capability(&configuration),
            CodecSupport::HardwareUnavailable
        );
        let error = factory
            .create(&configuration, &Limits::default())
            .err()
            .expect("no accelerated backend decodes Main 10");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    #[test]
    fn a_main_profile_configuration_still_refuses_a_10_bit_track() {
        let (configuration, _) = main10_fixture(CodecProfile::HevcMain, HardwarePreference::Avoid);
        let factory = native_hevc_video_decoder_factory();
        assert!(matches!(
            factory.capability(&configuration),
            CodecSupport::InvalidConfiguration { .. }
        ));
        let error = factory
            .create(&configuration, &Limits::default())
            .err()
            .expect("HEVC Main is 8-bit");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }

    /// Issue #756: `Yuv420p10` output is offered for 10-bit Main 10 tracks, always in software,
    /// whatever their signaled range, and refused for 8-bit tracks before decoding starts.
    #[test]
    fn yuv420p10_output_is_offered_only_for_10_bit_tracks() {
        use crate::Mp4DemuxerOptions;
        use crate::io::MemorySource;
        use crate::mp4_demux::Mp4Demuxer;

        let factory = native_hevc_video_decoder_factory();
        let limits = Limits::default();
        for (hardware, range) in [
            (HardwarePreference::Avoid, ColorRange::Limited),
            (HardwarePreference::Prefer, ColorRange::Full),
        ] {
            let (mut configuration, _) = main10_fixture(CodecProfile::HevcMain10, hardware);
            configuration.output_format = PixelFormat::Yuv420p10;
            configuration.color_range = range;
            assert_eq!(
                factory.capability(&configuration),
                CodecSupport::Supported {
                    implementation: CodecImplementation::Software
                },
                "{hardware:?} {range:?}"
            );
            assert!(factory.create(&configuration, &limits).is_ok());
        }
        let (mut configuration, _) =
            main10_fixture(CodecProfile::HevcMain10, HardwarePreference::Require);
        configuration.output_format = PixelFormat::Yuv420p10;
        assert_eq!(
            factory.capability(&configuration),
            CodecSupport::HardwareUnavailable
        );

        // An 8-bit Main track, even under a Main 10 configuration.
        let source = MemorySource::new(
            include_bytes!("../tests/fixtures/bbb_hevc_512x288_gop32.mp4").to_vec(),
        );
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = &movie.tracks[0];
        for profile in [CodecProfile::HevcMain, CodecProfile::HevcMain10] {
            let configuration = VideoDecoderConfig {
                codec: Codec::Hevc,
                profile,
                coded_dimensions: track.dimensions.unwrap(),
                output_format: PixelFormat::Yuv420p10,
                color_range: ColorRange::Limited,
                hardware: HardwarePreference::Avoid,
                configuration: track.decoder_config.clone(),
            };
            assert!(
                matches!(
                    factory.capability(&configuration),
                    CodecSupport::InvalidConfiguration { .. }
                ),
                "{profile:?}"
            );
            let error = factory
                .create(&configuration, &limits)
                .err()
                .expect("8-bit HEVC has no Yuv420p10 output");
            assert_eq!(error.kind(), ErrorKind::InvalidInput, "{profile:?}");
        }
    }

    /// Issue #756: the samples are copied unchanged and cropped to the display dimensions, and a
    /// picture that is not 10-bit is refused rather than widened.
    #[test]
    fn yuv420p10_output_crops_and_keeps_every_sample() {
        let limits = Limits::default();
        let configuration = VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain10,
            coded_dimensions: VideoDimensions::new(6, 2, &limits).unwrap(),
            output_format: PixelFormat::Yuv420p10,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        };
        let mut picture = Picture::new(8, 4, 1, 10, 10);
        for (plane, offset) in [
            (HevcPlane::Luma, 0),
            (HevcPlane::Cb, 500),
            (HevcPlane::Cr, 1000),
        ] {
            let (samples, _) = picture.plane_mut(plane);
            for (index, sample) in samples.iter_mut().enumerate() {
                *sample = (offset + index as u16).min(1023);
            }
        }
        let frame = picture_to_yuv420p10(&picture, &configuration, &limits).unwrap();
        assert_eq!(frame.pixel_format, PixelFormat::Yuv420p10);
        let words = |plane: &Plane| {
            plane
                .data
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            frame.planes.iter().map(|p| p.stride).collect::<Vec<_>>(),
            [12, 6, 6]
        );
        assert_eq!(
            words(&frame.planes[0]),
            [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
        );
        assert_eq!(words(&frame.planes[1]), [500, 501, 502]);
        assert_eq!(words(&frame.planes[2]), [1000, 1001, 1002]);

        let error = picture_to_yuv420p10(&Picture::new(8, 4, 1, 8, 8), &configuration, &limits)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MalformedMedia);
    }

    #[test]
    fn canonical_conversion_uses_decoder_integer_rounding() {
        use color_convert::{clip_u8, multiply_high};

        assert_eq!(multiply_high(-8, -3_209), 0);
        assert_eq!(clip_u8(multiply_high(0, 9_539)), 0);
    }

    /// Issue #506: the 32-frame-cadence fixture is an open-GOP stream. Each CRA picture after
    /// the first is followed in decode order by RASL pictures presented before it, and those
    /// reference pictures from before the CRA. Every frame from 29 onwards used to fail from a
    /// fresh reader: 29 to 31 because the reader started at the CRA that leads them, and later
    /// frames because a decode started at a CRA tried to reconstruct its RASL pictures. Every
    /// frame must now match FFmpeg's decode walked in order, in reverse and alternating, and
    /// the frames around CRA boundaries must match it from a fresh reader.
    #[test]
    fn open_gop_leading_pictures_decode_from_every_starting_point() {
        use crate::io::MemorySource;
        use crate::{
            ExactFrameReader, FrameDigest, FrameIndex, Mp4DemuxerOptions,
            VideoDecoderConformanceVector, VideoDimensions, verify_video_decoder_conformance,
        };

        let expected = include_str!("../tests/fixtures/bbb_hevc_512x288_gop32_rgba.sha256")
            .lines()
            .map(|line| FrameDigest::from_hex(line.split_once(' ').unwrap().1).unwrap())
            .collect::<Vec<_>>();
        let limits = Limits::default();
        let source = MemorySource::new(
            include_bytes!("../tests/fixtures/bbb_hevc_512x288_gop32.mp4").to_vec(),
        );
        let vector = block_on(VideoDecoderConformanceVector::from_mp4(
            "open-GOP HEVC Main fixture",
            &source,
            Mp4DemuxerOptions::default(),
            1,
            VideoDecoderConfig {
                codec: Codec::Hevc,
                profile: CodecProfile::HevcMain,
                coded_dimensions: VideoDimensions::new(512, 288, &limits).unwrap(),
                output_format: PixelFormat::Rgba8,
                color_range: ColorRange::Limited,
                hardware: HardwarePreference::Avoid,
                configuration: Vec::new(),
            },
            &expected,
        ))
        .unwrap();
        assert_eq!(vector.samples.len(), 768);
        // The fixture's shape, which is what makes it a regression test: the CRA at frame 32
        // is followed in decode order by the RASL pictures 30, 29 and 31.
        let order = vector.samples[29..33]
            .iter()
            .map(|sample| (sample.presentation_index.0, sample.random_access))
            .collect::<Vec<_>>();
        assert_eq!(order, [(32, true), (30, false), (29, false), (31, false)]);

        let factory = native_hevc_video_decoder_factory();
        let report = verify_video_decoder_conformance(&factory, &vector, limits).unwrap();
        assert_eq!(report.frames_verified, 3 * 768);

        // A fresh reader for every frame of the first two CRA boundaries, and for the leading
        // and trailing pictures of later ones.
        let cancellation = CancellationToken::new();
        for index in (20..=72).chain([413, 415, 416, 767]) {
            let expected = &expected[index];
            let mut reader = ExactFrameReader::new(
                &factory,
                vector.configuration.clone(),
                vector.samples.clone(),
                limits,
            )
            .unwrap();
            let frame = reader
                .get(FrameIndex(index as u64), &cancellation)
                .unwrap_or_else(|error| panic!("frame {index} from a fresh reader: {error}"));
            assert_eq!(
                FrameDigest::from_frame(&frame).unwrap(),
                *expected,
                "frame {index} from a fresh reader"
            );
            // A frame at or after a CRA is reached from that CRA, skipping its RASL pictures,
            // not by walking the whole track from frame 0.
            if index == 40 {
                assert!(
                    reader.statistics().samples_submitted <= 16,
                    "frame 40 is decoded from the CRA at frame 32: {:?}",
                    reader.statistics()
                );
            }
        }
    }

    /// Issue #932: the decoded picture buffer only keeps pictures still used for reference. It
    /// used to keep every picture of a coded video sequence, so a single-GOP track grew it by one
    /// picture per frame: 500 1080p frames of SAODBLK_B_MainConcept_4 reached about 3 GB.
    #[test]
    fn decoded_picture_buffer_stays_bounded_over_a_long_gop() {
        use crate::Mp4DemuxerOptions;
        use crate::io::MemorySource;
        use crate::mp4_demux::Mp4Demuxer;

        let limits = Limits::default();
        let source = MemorySource::new(
            include_bytes!("../tests/fixtures/bbb_hevc_512x288_gop768.mp4").to_vec(),
        );
        let movie = block_on(Mp4Demuxer::open(&source, Mp4DemuxerOptions::default())).unwrap();
        let track = &movie.tracks[0];
        let samples = block_on(track.to_encoded_video_samples(&source, &limits)).unwrap();
        // The fixture's shape, which is what makes it a regression test: one random-access
        // point, so every one of its 768 pictures belongs to the same coded video sequence.
        assert_eq!(samples.len(), 768);
        assert_eq!(
            samples.iter().filter(|sample| sample.random_access).count(),
            1
        );

        let configuration = VideoDecoderConfig {
            codec: Codec::Hevc,
            profile: CodecProfile::HevcMain,
            coded_dimensions: track.dimensions.unwrap(),
            output_format: PixelFormat::Rgba8,
            color_range: ColorRange::Limited,
            hardware: HardwarePreference::Avoid,
            configuration: track.decoder_config.clone(),
        };
        let parsed = ParsedConfiguration::parse(&configuration, &limits).unwrap();
        let mut decoder = HevcDecoder::new(configuration, limits, parsed).unwrap();
        // §C.4: the DPB never needs more than sps_max_dec_pic_buffering_minus1 + 1 pictures.
        let max_dec_pic_buffering = decoder
            .configuration_nals
            .iter()
            .filter(|unit| unit.header.nal_unit_type == 33)
            .map(|unit| {
                let sps = SeqParameterSet::parse(&unit.rbsp).unwrap();
                let info = sps.sub_layer_ordering_info[usize::from(sps.max_sub_layers_minus1)];
                info.max_dec_pic_buffering_minus1 as usize + 1
            })
            .max()
            .unwrap();
        let cancellation = CancellationToken::new();
        let mut largest = 0;
        let mut decoded = 0;
        for sample in &samples {
            decoder.push_sample(sample, &cancellation).unwrap();
            decoded += decoder.collect_pictures(false).unwrap().len();
            largest = largest.max(decoder.sequence.dpb_len());
        }
        decoder.sequence.flush().unwrap();
        decoded += decoder.collect_pictures(true).unwrap().len();
        largest = largest.max(decoder.sequence.dpb_len());

        assert_eq!(decoded, 768);
        assert!(
            largest <= max_dec_pic_buffering,
            "the DPB held {largest} pictures, more than the SPS's {max_dec_pic_buffering}"
        );
    }
}
