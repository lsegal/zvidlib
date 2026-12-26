//! A multistream Opus decoder for any stream counts and channel mapping, and
//! for mapping family 3's demixing matrix.
//!
//! [`opus_pure::OpusMSDecoder`] only builds the standard mapping family 1
//! layouts, so the ambisonic families (2 and 3, RFC 8486) and the discrete
//! family (255) decode here instead: each stream through its own
//! [`opus_pure::OpusDecoder`], as libopus's multistream and projection
//! decoders do, with the streams' channels then routed to the output by the
//! header's channel mapping table or mixed by its demixing matrix.

use crate::{Error, ErrorKind, OpusHead, Result};

/// How decoded stream channels become output channels.
enum Output {
    /// For each output channel, the decoded channel that feeds it, or 255 for
    /// silence.
    Mapping(Vec<u8>),
    /// The demixing matrix, column by column, already scaled from Q15.
    Matrix(Vec<f32>),
}

pub(crate) struct MappedDecoder {
    /// One decoder per stream: the coupled stereo streams first, then mono.
    streams: Vec<opus_pure::OpusDecoder>,
    coupled: usize,
    channels: usize,
    output: Output,
    /// Every stream channel of one packet, interleaved: coupled pairs left
    /// then right, then the mono streams.
    decoded: Vec<f32>,
    /// One stream's interleaved output.
    stream: Vec<f32>,
    /// A self-delimited stream rewritten as a standalone packet.
    packet: Vec<u8>,
}

impl MappedDecoder {
    pub(crate) fn new(head: &OpusHead, rate: i32, max_frames: usize) -> Result<Self> {
        let channels = usize::from(head.channels);
        let streams = usize::from(head.stream_count);
        let coupled = usize::from(head.coupled_count);
        let decoded_channels = streams + coupled;
        if streams == 0 || coupled > streams || decoded_channels > 255 {
            return Err(malformed("Opus channel mapping has invalid stream counts"));
        }
        let output = if head.channel_mapping_family == 3 {
            if head.demixing_matrix.len() != channels * decoded_channels {
                return Err(malformed(
                    "Opus demixing matrix does not match the channel and stream counts",
                ));
            }
            Output::Matrix(
                head.demixing_matrix
                    .iter()
                    .map(|&coefficient| f32::from(coefficient) / 32_768.0)
                    .collect(),
            )
        } else {
            if head.channel_mapping.len() != channels
                || head
                    .channel_mapping
                    .iter()
                    .any(|&index| index != 255 && usize::from(index) >= decoded_channels)
            {
                return Err(malformed(
                    "Opus channel mapping names a channel no stream decodes",
                ));
            }
            Output::Mapping(head.channel_mapping.clone())
        };
        let streams = (0..streams)
            .map(|stream| {
                opus_pure::OpusDecoder::new(rate, if stream < coupled { 2 } else { 1 })
                    .map_err(|error| Error::new(ErrorKind::Codec, format!("Opus: {error}")))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            streams,
            coupled,
            channels,
            output,
            decoded: vec![0.0; max_frames * decoded_channels],
            stream: vec![0.0; max_frames * 2],
            packet: Vec::new(),
        })
    }

    /// Decodes one multistream packet into `output`, interleaved, returning
    /// the frames decoded.
    pub(crate) fn decode(
        &mut self,
        mut data: &[u8],
        max_frames: usize,
        output: &mut [f32],
    ) -> Result<usize> {
        let decoded_channels = self.streams.len() + self.coupled;
        let count = self.streams.len();
        let mut frames = None;
        for (index, decoder) in self.streams.iter_mut().enumerate() {
            // Every stream but the last is self-delimited (RFC 6716 appendix
            // B); the single-stream decoder takes only standalone packets.
            let packet = if index + 1 == count {
                data
            } else {
                let used = undelimit(data, &mut self.packet)?;
                data = &data[used..];
                &self.packet
            };
            let decoded = decoder
                .decode(packet, max_frames, &mut self.stream)
                .map_err(|error| codec(format!("malformed Opus packet: {error}")))?;
            if *frames.get_or_insert(decoded) != decoded {
                return Err(codec(
                    "malformed Opus packet: its streams last different lengths",
                ));
            }
            let (first, width) = if index < self.coupled {
                (2 * index, 2)
            } else {
                (self.coupled + index, 1)
            };
            for frame in 0..decoded {
                let at = frame * decoded_channels + first;
                self.decoded[at..at + width]
                    .copy_from_slice(&self.stream[frame * width..(frame + 1) * width]);
            }
        }
        let frames = frames.unwrap_or(0);
        let channels = self.channels;
        let decoded = &self.decoded[..frames * decoded_channels];
        let output = &mut output[..frames * channels];
        match &self.output {
            Output::Mapping(mapping) => {
                for (out, input) in output
                    .chunks_exact_mut(channels)
                    .zip(decoded.chunks_exact(decoded_channels))
                {
                    for (value, &index) in out.iter_mut().zip(mapping) {
                        *value = input.get(usize::from(index)).copied().unwrap_or(0.0);
                    }
                }
            }
            Output::Matrix(matrix) => {
                for (out, input) in output
                    .chunks_exact_mut(channels)
                    .zip(decoded.chunks_exact(decoded_channels))
                {
                    out.fill(0.0);
                    for (column, &sample) in matrix.chunks_exact(channels).zip(input) {
                        for (value, &coefficient) in out.iter_mut().zip(column) {
                            *value += coefficient * sample;
                        }
                    }
                }
            }
        }
        Ok(frames)
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        for decoder in &mut self.streams {
            decoder
                .reset_state()
                .map_err(|error| Error::new(ErrorKind::Codec, format!("Opus: {error}")))?;
        }
        Ok(())
    }
}

/// Rewrites the self-delimited Opus packet at the start of `data` (RFC 6716
/// appendix B) as a standalone packet in `out`, returning how many bytes of
/// `data` it took up.
///
/// Self-delimiting framing adds one length to the standard framing: the only
/// frame's for code 0, the shared frame length for codes 1 and 3 CBR, and the
/// last frame's for codes 2 and 3 VBR. Dropping that length, and any code 3
/// padding, leaves the standard packet.
fn undelimit(data: &[u8], out: &mut Vec<u8>) -> Result<usize> {
    let mut reader = Reader { data, at: 0 };
    let toc = reader.byte()?;
    out.clear();
    out.push(toc);
    let end = match toc & 0x03 {
        0 => {
            let length = reader.size()?;
            reader.at + length
        }
        1 => {
            let length = reader.size()?;
            reader.at + 2 * length
        }
        2 => {
            let first = reader.size()?;
            let second = reader.size()?;
            push_size(out, first);
            reader.at + first + second
        }
        _ => {
            let header = reader.byte()?;
            let count = usize::from(header & 0x3F);
            if count == 0 {
                return Err(invalid_packet("code 3 packet declares zero frames"));
            }
            let mut padding = 0;
            if header & 0x40 != 0 {
                loop {
                    let byte = reader.byte()?;
                    padding += if byte == 255 { 254 } else { usize::from(byte) };
                    if byte != 255 {
                        break;
                    }
                }
            }
            // The rewritten packet has no padding.
            out.push(header & !0x40);
            let total = if header & 0x80 != 0 {
                let mut total = 0;
                for _ in 1..count {
                    let length = reader.size()?;
                    push_size(out, length);
                    total += length;
                }
                total + reader.size()?
            } else {
                count * reader.size()?
            };
            let start = reader.at;
            let frames = data
                .get(start..start + total)
                .ok_or_else(|| invalid_packet("self-delimited packet is truncated"))?;
            out.extend_from_slice(frames);
            let used = start + total + padding;
            if used > data.len() {
                return Err(invalid_packet("self-delimited packet is truncated"));
            }
            return Ok(used);
        }
    };
    let frames = data
        .get(reader.at..end)
        .ok_or_else(|| invalid_packet("self-delimited packet is truncated"))?;
    out.extend_from_slice(frames);
    Ok(end)
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn byte(&mut self) -> Result<u8> {
        let byte = *self
            .data
            .get(self.at)
            .ok_or_else(|| invalid_packet("self-delimited packet is truncated"))?;
        self.at += 1;
        Ok(byte)
    }

    /// A frame length: one byte below 252, or two bytes.
    fn size(&mut self) -> Result<usize> {
        let first = usize::from(self.byte()?);
        if first < 252 {
            return Ok(first);
        }
        Ok(first + 4 * usize::from(self.byte()?))
    }
}

/// Writes a frame length as [`Reader::size`] reads it.
fn push_size(out: &mut Vec<u8>, length: usize) {
    if length < 252 {
        out.push(length as u8);
    } else {
        let first = 252 + (length & 3);
        out.push(first as u8);
        out.push(((length - first) / 4) as u8);
    }
}

fn invalid_packet(what: &str) -> Error {
    codec(format!("malformed Opus packet: {what}"))
}

fn codec(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Codec, message)
}

fn malformed(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::MalformedMedia, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewrite(data: &[u8]) -> (Vec<u8>, usize) {
        let mut out = Vec::new();
        let used = undelimit(data, &mut out).unwrap();
        (out, used)
    }

    #[test]
    fn code_0_drops_the_frame_length() {
        // A trailing byte belongs to the next stream.
        assert_eq!(rewrite(&[0x00, 2, 7, 8, 9]), (vec![0x00, 7, 8], 4));
    }

    #[test]
    fn code_1_drops_the_shared_length() {
        assert_eq!(rewrite(&[0x01, 1, 7, 8, 9]), (vec![0x01, 7, 8], 4));
    }

    #[test]
    fn code_2_keeps_the_first_length_and_drops_the_second() {
        assert_eq!(
            rewrite(&[0x02, 1, 2, 7, 8, 9, 0xAA]),
            (vec![0x02, 1, 7, 8, 9], 6)
        );
    }

    #[test]
    fn two_byte_lengths_round_trip() {
        let mut data = vec![0x02, 252, 0, 1];
        data.extend(std::iter::repeat_n(5, 253));
        let (out, used) = rewrite(&data);
        assert_eq!(used, data.len());
        assert_eq!(&out[..3], &[0x02, 252, 0]);
        assert_eq!(out.len(), 3 + 253);

        let mut long = Vec::new();
        push_size(&mut long, 1_275);
        let mut reader = Reader { data: &long, at: 0 };
        assert_eq!(reader.size().unwrap(), 1_275);
    }

    #[test]
    fn code_3_vbr_keeps_all_but_the_last_length_and_drops_padding() {
        // Three frames of 1, 2 and 1 bytes, with 2 bytes of padding.
        let data = [0x03, 0xC3, 2, 1, 2, 1, 7, 8, 9, 6, 0, 0, 0xAA];
        assert_eq!(rewrite(&data), (vec![0x03, 0x83, 1, 2, 7, 8, 9, 6], 12));
    }

    #[test]
    fn code_3_cbr_drops_the_shared_length() {
        let data = [0x03, 0x02, 2, 7, 8, 9, 6, 0xAA];
        assert_eq!(rewrite(&data), (vec![0x03, 0x02, 7, 8, 9, 6], 7));
    }

    #[test]
    fn truncated_packets_are_codec_errors() {
        for data in [
            &[][..],
            &[0x00],
            &[0x00, 3, 1],
            &[0x03],
            &[0x03, 0x00, 1],
            &[0x03, 0x41, 3, 1, 7],
        ] {
            let error = undelimit(data, &mut Vec::new()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Codec, "{data:?}");
        }
    }
}
