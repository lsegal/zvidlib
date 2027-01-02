//! The HEVC decoder factory [`crate::native_hevc_video_decoder_factory`]
//! returns: the native HEVC decoder, with Dolby Vision profile 5 frames
//! reconstructed from their RPUs.

use std::collections::BTreeMap;

use super::hevc_sample_rpu;
use super::reshape::{Profile5Reshaper, Profile5Reshaping, is_profile5_rpu};
use crate::codec::{
    CancellationToken, CodecSupport, DecodedVideoFrame, EncodedVideoSample, VideoDecoder,
    VideoDecoderConfig, VideoDecoderFactory,
};
use crate::media::PixelFormat;
use crate::timeline::FrameIndex;
use crate::{Limits, Result};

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
///
/// A Dolby Vision profile 5 stream, one whose samples carry profile 5 RPUs (see
/// [`crate::dolby_vision::is_profile5_rpu`]), is reconstructed from its IPTPQc2 base layer by
/// default: each frame is reshaped by its RPU and converted to PQ BT.2020, so `Yuv420p10` frames
/// are HDR10 Y'CbCr and `Rgba8` frames are PQ-coded BT.2020 R'G'B', instead of the base layer's
/// green and purple cast. See [`crate::dolby_vision::Profile5Reshaping::apply`].
pub fn native_hevc_video_decoder_factory() -> impl VideoDecoderFactory {
    DolbyVisionHevcDecoderFactory
}

#[derive(Clone, Copy, Debug)]
struct DolbyVisionHevcDecoderFactory;

impl VideoDecoderFactory for DolbyVisionHevcDecoderFactory {
    fn capability(&self, configuration: &VideoDecoderConfig) -> CodecSupport {
        zvidlib_hevc_decoder::native_hevc_video_decoder_factory().capability(configuration)
    }

    fn create(
        &self,
        configuration: &VideoDecoderConfig,
        limits: &Limits,
    ) -> Result<Box<dyn VideoDecoder>> {
        let inner = zvidlib_hevc_decoder::native_hevc_video_decoder_factory()
            .create(configuration, limits)?;
        let nal_length_size = nal_length_size(&configuration.configuration)?;
        Ok(Box::new(DolbyVisionHevcDecoder {
            inner,
            configuration: configuration.clone(),
            limits: *limits,
            nal_length_size,
            profile5: None,
            fresh: true,
            reshaper: Profile5Reshaper::new(),
            pending: BTreeMap::new(),
            last: None,
        }))
    }
}

/// `lengthSizeMinusOne` + 1 from an `hvcC` record the native decoder has accepted.
///
/// The native decoder reads the record the same way and refuses one shorter than its 23-byte
/// header, so reading it again cannot fail and byte 21 is always there.
fn nal_length_size(configuration: &[u8]) -> Result<usize> {
    let payload =
        zvidlib_core::avc_config::configuration_record_payload(configuration, "hvcC", "HEVC")?;
    Ok(payload.get(21).map_or(4, |byte| usize::from(byte & 3) + 1))
}

struct DolbyVisionHevcDecoder {
    inner: Box<dyn VideoDecoder>,
    configuration: VideoDecoderConfig,
    limits: Limits,
    nal_length_size: usize,
    /// Whether the stream is profile 5, decided by its first sample:
    /// `None` until then.
    profile5: Option<bool>,
    /// Whether nothing has been submitted to `inner` since it was created,
    /// so it can still be replaced by one with another output format.
    fresh: bool,
    reshaper: Profile5Reshaper,
    /// The reshaping of each submitted frame not yet output, by
    /// presentation index.
    pending: BTreeMap<FrameIndex, Profile5Reshaping>,
    /// The last reshaping resolved, which a frame without an RPU reuses.
    last: Option<Profile5Reshaping>,
}

impl DolbyVisionHevcDecoder {
    /// Decides from the stream's first sample whether it is profile 5, and
    /// if so has `inner` output the `Yuv420p10` base layer reconstruction
    /// reads.
    fn detect(&mut self, rpu: Option<&super::Rpu>) -> Result<()> {
        if self.profile5.is_some() || !self.fresh {
            self.profile5.get_or_insert(false);
            return Ok(());
        }
        let profile5 = rpu.is_some_and(is_profile5_rpu);
        if profile5 && self.configuration.output_format != PixelFormat::Yuv420p10 {
            let mut base_layer = self.configuration.clone();
            base_layer.output_format = PixelFormat::Yuv420p10;
            match zvidlib_hevc_decoder::native_hevc_video_decoder_factory()
                .create(&base_layer, &self.limits)
            {
                Ok(inner) => self.inner = inner,
                // A stream the native decoder cannot give 10-bit 4:2:0 samples of is not one
                // reconstruction could read either.
                Err(_) => {
                    self.profile5 = Some(false);
                    return Ok(());
                }
            }
        }
        self.profile5 = Some(profile5);
        Ok(())
    }

    fn finish(&mut self, frames: Vec<DecodedVideoFrame>) -> Result<Vec<DecodedVideoFrame>> {
        if self.profile5 != Some(true) {
            return Ok(frames);
        }
        let mut output = Vec::with_capacity(frames.len());
        for decoded in frames {
            let index = decoded.presentation_index;
            // Frames come out in presentation order, so every pending entry before this one
            // belongs to a frame the decoder skipped producing.
            let later = self.pending.split_off(&index);
            self.pending = later;
            let reshaping = self.pending.remove(&index).or_else(|| self.last.clone());
            let frame = match reshaping {
                Some(reshaping) => {
                    let mut frame = reshaping.apply(
                        &decoded.frame,
                        self.configuration.output_format,
                        self.configuration.color_range,
                        &self.limits,
                    )?;
                    // As the native decoder does, every frame carries the configured range,
                    // `Rgba8` ones included.
                    frame.color_range = self.configuration.color_range;
                    frame
                }
                None => decoded.frame,
            };
            output.push(DecodedVideoFrame {
                presentation_index: index,
                frame,
            });
        }
        Ok(output)
    }
}

impl VideoDecoder for DolbyVisionHevcDecoder {
    fn submit(
        &mut self,
        sample: &EncodedVideoSample,
        cancellation: &CancellationToken,
    ) -> Result<Vec<DecodedVideoFrame>> {
        // An RPU this cannot parse leaves the frame as the base layer: the picture still decodes.
        let rpu = hevc_sample_rpu(&sample.data, self.nal_length_size)
            .ok()
            .flatten();
        self.detect(rpu.as_ref())?;
        if self.profile5 == Some(true) {
            if let Some(rpu) = &rpu {
                if let Ok(reshaping) = self.reshaper.resolve(rpu) {
                    self.last = Some(reshaping);
                }
            }
            if let Some(reshaping) = &self.last {
                self.pending
                    .insert(sample.presentation_index, reshaping.clone());
            }
        }
        self.fresh = false;
        let frames = self.inner.submit(sample, cancellation)?;
        self.finish(frames)
    }

    fn drain(&mut self, cancellation: &CancellationToken) -> Result<Vec<DecodedVideoFrame>> {
        let frames = self.inner.drain(cancellation)?;
        let frames = self.finish(frames)?;
        self.pending.clear();
        Ok(frames)
    }

    fn reset(&mut self) -> Result<()> {
        self.inner.reset()?;
        self.pending.clear();
        Ok(())
    }

    fn set_output_wanted(&mut self, wanted: bool) {
        self.inner.set_output_wanted(wanted);
    }
}
