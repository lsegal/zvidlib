//! Symphonia AAC-LC backend for [`super::he_aac::Decoder`], on the targets
//! whose operating system has no AAC decoder of its own: everything but macOS
//! and Windows, the browser build included.

use symphonia_codec_aac::AacDecoder as SymphoniaAacDecoder;
use symphonia_core::audio::{Channels, SampleBuffer};
use symphonia_core::codecs::{CODEC_TYPE_AAC, CodecParameters, Decoder as _, DecoderOptions};
use symphonia_core::formats::Packet;

use crate::{AacTrackConfig, Error, ErrorKind, Result};

pub(super) struct Decoder {
    decoder: SymphoniaAacDecoder,
    sample_rate: u32,
    channels: usize,
}

impl Decoder {
    pub(super) fn new(config: &AacTrackConfig) -> Result<Self> {
        let channels = match config.channels {
            1 => Channels::FRONT_LEFT,
            2 => Channels::FRONT_LEFT | Channels::FRONT_RIGHT,
            _ => {
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "the native AAC channel layout is unsupported",
                ));
            }
        };
        let mut parameters = CodecParameters::new();
        parameters
            .for_codec(CODEC_TYPE_AAC)
            .with_sample_rate(config.sample_rate)
            .with_channels(channels)
            .with_extra_data(config.audio_specific_config.clone().into_boxed_slice());
        let decoder = SymphoniaAacDecoder::try_new(&parameters, &DecoderOptions::default())
            .map_err(|error| {
                Error::new(
                    ErrorKind::Unsupported,
                    format!("native AAC configuration is unavailable: {error}"),
                )
            })?;
        Ok(Self {
            decoder,
            sample_rate: config.sample_rate,
            channels: usize::from(config.channels),
        })
    }

    /// Decodes one access unit starting at media sample `position`, appending
    /// its interleaved PCM to `out`.
    pub(super) fn decode(&mut self, data: &[u8], position: u64, out: &mut Vec<f32>) -> Result<()> {
        // Symphonia's AAC decoder reads only the payload: every access unit
        // decodes to one 1024-frame AAC-LC frame whatever duration it is given.
        let packet = Packet::new_from_slice(0, position, 1024, data);
        let decoded = self.decoder.decode(&packet).map_err(|error| {
            Error::new(
                ErrorKind::Codec,
                format!("malformed AAC access unit: {error}"),
            )
        })?;
        if decoded.spec().rate != self.sample_rate
            || decoded.spec().channels.count() != self.channels
        {
            return Err(Error::new(
                ErrorKind::Codec,
                "AAC decoder output format changed unexpectedly",
            ));
        }
        let mut interleaved = SampleBuffer::<f32>::new(decoded.frames() as u64, *decoded.spec());
        interleaved.copy_interleaved_ref(decoded);
        out.extend_from_slice(interleaved.samples());
        Ok(())
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.decoder.reset();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// AAC-LC mono at 44.1 kHz: object type 2, frequency index 4, channel
    /// configuration 1.
    const MONO_44K: [u8; 2] = [0x12, 0x08];

    /// AAC-LC stereo at 44.1 kHz: channel configuration 2.
    const STEREO_44K: [u8; 2] = [0x12, 0x10];

    /// A silent mono access unit: one single channel element with no scale
    /// factor bands, then the end element.
    const SILENT_SCE: [u8; 4] = [0x00, 0x00, 0x00, 0x07];

    /// A silent stereo access unit: one channel pair element without a common
    /// window whose two channels have no scale factor bands, then the end
    /// element.
    const SILENT_CPE: [u8; 7] = [0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0E];

    fn config(sample_rate: u32, channels: u16, audio_specific_config: &[u8]) -> AacTrackConfig {
        AacTrackConfig {
            audio_object_type: 2,
            sample_rate,
            channels,
            audio_specific_config: audio_specific_config.to_vec(),
        }
    }

    fn error_of<T>(result: Result<T>) -> Error {
        result.err().expect("expected an error")
    }

    #[test]
    fn decodes_silent_mono_and_stereo_access_units() {
        for (channels, asc, unit) in [
            (1, &MONO_44K[..], &SILENT_SCE[..]),
            (2, &STEREO_44K[..], &SILENT_CPE[..]),
        ] {
            let mut decoder = Decoder::new(&config(44_100, channels, asc)).unwrap();
            let mut out = Vec::new();
            decoder.decode(unit, 0, &mut out).unwrap();
            assert_eq!(out.len(), 1024 * usize::from(channels));
            assert!(out.iter().all(|&sample| sample == 0.0));
            decoder.reset().unwrap();
            decoder.decode(unit, 1024, &mut out).unwrap();
            assert_eq!(out.len(), 2048 * usize::from(channels));
        }
    }

    #[test]
    fn rejects_channel_layouts_beyond_stereo() {
        for channels in [0, 3, 6] {
            let error = error_of(Decoder::new(&config(44_100, channels, &MONO_44K)));
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{channels}: {error}");
            assert!(error.to_string().contains("channel layout"), "{error}");
        }
    }

    #[test]
    fn rejects_malformed_audio_specific_configs() {
        for asc in [
            // Shorter than an AudioSpecificConfig can be.
            &[0x12][..],
            // HE-AAC (object type 5), which Symphonia does not decode.
            &[0x2A, 0x08][..],
            // AAC Main (object type 1).
            &[0x0A, 0x08][..],
            // A 960-sample frame length.
            &[0x12, 0x0C][..],
        ] {
            let error = error_of(Decoder::new(&config(44_100, 1, asc)));
            assert_eq!(error.kind(), ErrorKind::Unsupported, "{asc:02x?}: {error}");
            assert!(
                error
                    .to_string()
                    .contains("native AAC configuration is unavailable"),
                "{error}"
            );
        }
    }

    #[test]
    fn rejects_corrupt_access_units() {
        let mut decoder = Decoder::new(&config(44_100, 1, &MONO_44K)).unwrap();
        for unit in [
            // A data stream element longer than the access unit.
            &[0x80, 0x7F, 0x80][..],
            // A single channel element cut off inside its header.
            &[0x00, 0x00][..],
            // A coupling channel element, which Symphonia does not decode.
            &[0x40, 0x00, 0x00, 0x00][..],
            // A program config element, which Symphonia does not decode.
            &[0xA0, 0x00, 0x00, 0x00][..],
        ] {
            let mut out = Vec::new();
            let error = error_of(decoder.decode(unit, 0, &mut out));
            assert_eq!(error.kind(), ErrorKind::Codec, "{unit:02x?}: {error}");
            assert!(
                error.to_string().contains("malformed AAC access unit"),
                "{error}"
            );
            assert!(out.is_empty());
        }
    }

    #[test]
    fn rejects_output_that_disagrees_with_the_track() {
        // The AudioSpecificConfig, which Symphonia decodes by, says 44.1 kHz
        // mono; the track says otherwise.
        for (sample_rate, channels) in [(48_000, 1), (44_100, 2)] {
            let mut decoder = Decoder::new(&config(sample_rate, channels, &MONO_44K)).unwrap();
            let mut out = Vec::new();
            let error = error_of(decoder.decode(&SILENT_SCE, 0, &mut out));
            assert_eq!(error.kind(), ErrorKind::Codec, "{error}");
            assert!(
                error.to_string().contains("changed unexpectedly"),
                "{error}"
            );
            assert!(out.is_empty());
        }
    }
}
