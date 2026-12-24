//! Every software decoder, configured from a fixture's track and fed its
//! packets as they are and after a fixed-seed mutation pass over both the
//! packets and the configuration record.
//!
//! A decoder's picture and sample buffers follow from the dimensions,
//! channels and sample rate its `Limits` allow, not from its input's size,
//! so these rows decode under limits of 1024x1024: the bound then holds a
//! decoder to those limits for in-band headers a mutation inflates, and to
//! `A + K * input_len` for everything else, such as tile, slice, reference
//! and partition counts.

use crate::mutate::{Rng, mutate};
use crate::{Case, Meter, block_on};
use std::path::PathBuf;
use zvidlib::io::MemorySource;
use zvidlib::{
    AudioDecoder, CancellationToken, Codec, CodecProfile, ColorRange, EncodedAudioSample,
    EncodedVideoSample, HardwarePreference, Limits, PixelFormat, Result, Track, TrackKind,
    VideoDecoderConfig, VideoDecoderFactory, VorbisConfig, container::open_media,
};

#[path = "../../crates/zvidlib-vorbis-encoder/tests/support/ogg.rs"]
mod ogg;

/// Mutations per stream.
const ITERATIONS: usize = 200;
/// Packets each mutation decodes, from the start of the stream.
const PACKETS: usize = 12;
const SEED: u64 = 0xdec0_0949;

fn limits() -> Limits {
    Limits {
        max_width: 1024,
        max_height: 1024,
        ..Limits::default()
    }
}

fn fixture(path: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{path:?}: {error}"))
}

fn first_track(bytes: &[u8], kind: TrackKind) -> (Track, MemorySource) {
    let source = MemorySource::new(bytes.to_vec());
    let media = block_on(open_media(&source, &Limits::default())).expect("a fixture opens");
    let track = media
        .first_track(kind)
        .expect("a track of the kind")
        .clone();
    (track, source)
}

fn video_factory(codec: Codec) -> Box<dyn VideoDecoderFactory> {
    match codec {
        Codec::H264 => Box::new(zvidlib::native_h264_video_decoder_factory()),
        Codec::Hevc => Box::new(zvidlib::native_hevc_video_decoder_factory()),
        Codec::Av1 => Box::new(zvidlib::native_av1_video_decoder_factory()),
        Codec::Vp8 => Box::new(zvidlib::native_vp8_video_decoder_factory()),
        Codec::Vp9 => Box::new(zvidlib::native_vp9_video_decoder_factory()),
        other => panic!("{other:?} has no video decoder"),
    }
}

/// The crate's software decoder for an audio track, as playback picks it.
fn audio_decoder(track: &Track, limits: Limits) -> Result<Box<dyn AudioDecoder>> {
    Ok(match track.codec {
        Codec::Opus => Box::new(zvidlib::NativeOpusDecoder::new(
            &track.opus_config()?,
            limits,
        )?),
        Codec::Vorbis => Box::new(zvidlib::NativeVorbisDecoder::new(
            &track.vorbis_config()?,
            limits,
        )?),
        Codec::Flac => Box::new(zvidlib::NativeFlacDecoder::new(
            &track.flac_config()?,
            limits,
        )?),
        Codec::Alac => Box::new(zvidlib::NativeAlacDecoder::for_track(track, limits)?),
        Codec::Mp3 => Box::new(zvidlib::NativeMp3Decoder::for_track(track, limits)?),
        Codec::Pcm => Box::new(zvidlib::NativePcmDecoder::new(
            &track.pcm_config()?,
            limits,
        )?),
        Codec::Aac => Box::new(zvidlib::NativeAacDecoder::new(
            &track.aac_config()?,
            limits,
        )?),
        Codec::Ac3 | Codec::Eac3 => Box::new(zvidlib::NativeAc3Decoder::for_track(track, limits)?),
        other => panic!("{other:?} has no audio decoder"),
    })
}

/// Opens an audio decoder on a configuration record.
type OpenAudio<'a> = dyn Fn(&[u8]) -> Result<Box<dyn AudioDecoder>> + 'a;

/// A stream a decoder is opened on: its configuration record and packets.
#[derive(Clone)]
struct Stream<P> {
    config: Vec<u8>,
    packets: Vec<P>,
}

trait Packet: Clone {
    fn data(&mut self) -> &mut Vec<u8>;
}

impl Packet for EncodedVideoSample {
    fn data(&mut self) -> &mut Vec<u8> {
        &mut self.data
    }
}

impl Packet for EncodedAudioSample {
    fn data(&mut self) -> &mut Vec<u8> {
        &mut self.data
    }
}

impl<P: Packet> Stream<P> {
    fn input_len(&mut self) -> usize {
        self.config.len()
            + self
                .packets
                .iter_mut()
                .map(|packet| packet.data().len())
                .sum::<usize>()
    }

    /// The first [`PACKETS`] packets, with one to three of them, or the
    /// configuration record, mutated.
    fn mutated(&self, rng: &mut Rng) -> Self {
        let mut stream = Self {
            config: self.config.clone(),
            packets: self.packets.iter().take(PACKETS).cloned().collect(),
        };
        if rng.below(4) == 0 && !stream.config.is_empty() {
            stream.config = mutate(rng, &stream.config, &[]);
        } else if !stream.packets.is_empty() {
            for _ in 0..1 + rng.below(3) {
                let pick = rng.below(stream.packets.len());
                let data = stream.packets[pick].data();
                *data = mutate(rng, data, &[]);
            }
        }
        stream
    }
}

/// Opens a decoder on `stream` and feeds it every packet, ignoring the
/// errors a corrupt packet earns; only the bound matters here.
fn decode_video(template: &VideoDecoderConfig, stream: &Stream<EncodedVideoSample>) {
    let mut config = template.clone();
    config.configuration = stream.config.clone();
    let cancellation = CancellationToken::new();
    let Ok(mut decoder) = video_factory(config.codec).create(&config, &limits()) else {
        return;
    };
    for packet in &stream.packets {
        let _ = decoder.submit(packet, &cancellation);
    }
    let _ = decoder.drain(&cancellation);
}

fn decode_audio(
    open: &OpenAudio<'_>,
    stream: &Stream<EncodedAudioSample>,
) {
    let cancellation = CancellationToken::new();
    let Ok(mut decoder) = open(&stream.config) else {
        return;
    };
    for packet in &stream.packets {
        let _ = decoder.decode(packet, &cancellation);
    }
}

fn video(name: &'static str, path: &'static str, profile: CodecProfile) -> Case {
    let label = format!("decode/{name}");
    Case::new(label.clone(), &[], move |meter: &mut Meter| {
        let bytes = fixture(path);
        let (track, source) = first_track(&bytes, TrackKind::Video);
        let packets = block_on(track.to_encoded_video_samples(&source, &Limits::default()))
            .expect("the fixture's samples");
        let template = VideoDecoderConfig {
            codec: track.codec,
            profile,
            coded_dimensions: track.dimensions.expect("video dimensions"),
            output_format: PixelFormat::Rgba8,
            color_range: track.color_range.unwrap_or(ColorRange::Limited),
            hardware: HardwarePreference::Avoid,
            configuration: Vec::new(),
        };
        let mut stream = Stream {
            config: track.decoder_config.clone(),
            packets,
        };
        let len = stream.input_len();
        meter.measure(&format!("{label}: as is"), len, || {
            decode_video(&template, &stream)
        });
        let mut rng = Rng::new(SEED ^ fnv(name));
        for iteration in 0..ITERATIONS {
            let mut mutant = stream.mutated(&mut rng);
            let len = mutant.input_len();
            crate::alloc::set_iteration(iteration);
            meter.measure(
                &format!("{label}: mutation {iteration} (seed {SEED:#x})"),
                len,
                || decode_video(&template, &mutant),
            );
        }
    })
}

fn audio_stream(
    label: &str,
    meter: &mut Meter,
    stream: Stream<EncodedAudioSample>,
    open: &OpenAudio<'_>,
) {
    let mut stream = stream;
    let len = stream.input_len();
    meter.measure(&format!("{label}: as is"), len, || {
        decode_audio(open, &stream)
    });
    let mut rng = Rng::new(SEED ^ fnv(label));
    for iteration in 0..ITERATIONS {
        let mut mutant = stream.mutated(&mut rng);
        let len = mutant.input_len();
        crate::alloc::set_iteration(iteration);
        meter.measure(
            &format!("{label}: mutation {iteration} (seed {SEED:#x})"),
            len,
            || decode_audio(open, &mutant),
        );
    }
}

fn audio(name: &'static str, path: &'static str) -> Case {
    let label = format!("decode/{name}");
    Case::new(label.clone(), &[], move |meter: &mut Meter| {
        let bytes = fixture(path);
        let (track, source) = first_track(&bytes, TrackKind::Audio);
        let packets = block_on(track.to_encoded_audio_samples(&source, &Limits::default()))
            .expect("the fixture's packets");
        let stream = Stream {
            config: track.decoder_config.clone(),
            packets,
        };
        let open = |config: &[u8]| {
            let mut track = track.clone();
            track.decoder_config = config.to_vec();
            audio_decoder(&track, limits())
        };
        audio_stream(&label, meter, stream, &open);
    })
}

/// libvorbis's stereo stream, straight from its Ogg pages: the Vorbis
/// decoder takes its three headers, Xiph-laced as WebM carries them.
fn vorbis() -> Case {
    let label = "decode/vorbis-stereo".to_owned();
    Case::new(label.clone(), &[], move |meter: &mut Meter| {
        let bytes = fixture("crates/zvidlib-vorbis-decoder/tests/fixtures/vorbis_stereo_44k.ogg");
        let (mut packets, _) = ogg::ogg_packets(&bytes);
        let audio = packets.split_off(3);
        let [identification, comment, setup]: [Vec<u8>; 3] =
            packets.try_into().expect("three Vorbis headers");
        let config = VorbisConfig::from_headers(identification, comment, setup)
            .expect("the fixture's headers");
        let stream = Stream {
            config: config.to_codec_private(),
            packets: config
                .encoded_samples(audio)
                .expect("the fixture's packets"),
        };
        let open = |private: &[u8]| -> Result<Box<dyn AudioDecoder>> {
            Ok(Box::new(zvidlib::NativeVorbisDecoder::new(
                &VorbisConfig::from_codec_private(private)?,
                limits(),
            )?))
        };
        audio_stream(&label, meter, stream, &open);
    })
}

/// A stable hash of a stream's name, so each stream mutates differently.
fn fnv(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

pub fn cases() -> Vec<Case> {
    use CodecProfile::*;
    vec![
        video(
            "h264-high",
            "crates/zvidlib-h264-decoder/tests/fixtures/bbb_h264_high_256x140.mp4",
            H264High,
        ),
        video(
            "h264-high422",
            "crates/zvidlib-h264-decoder/tests/fixtures/bbb_h264_high422_256x140.mp4",
            H264High422,
        ),
        video(
            "h264-interlaced",
            "crates/zvidlib-h264-decoder/tests/fixtures/interlaced_h264_high_176x144.mp4",
            H264High,
        ),
        video(
            "hevc-main",
            "crates/zvidlib-hevc-decoder/tests/fixtures/bbb_hevc_main_128x72.mp4",
            HevcMain,
        ),
        video(
            "hevc-main10",
            "crates/zvidlib-hevc-decoder/tests/fixtures/bbb_hevc_main10_128x72.mkv",
            HevcMain10,
        ),
        video(
            "av1-tiles",
            "crates/zvidlib-av1-decoder/tests/fixtures/av1_tiles.mp4",
            Av1Main,
        ),
        video(
            "av1-film-grain",
            "crates/zvidlib-av1-decoder/tests/fixtures/av1_film_grain.mp4",
            Av1Main,
        ),
        video(
            "av1-high444",
            "crates/zvidlib-av1-decoder/tests/fixtures/av1_high444_64x64.mp4",
            Av1High,
        ),
        video(
            "vp8-altref",
            "crates/zvidlib-vp8/tests/fixtures/vp8/vp8_altref_98x66.webm",
            Vp8,
        ),
        video(
            "vp9-profile0",
            "crates/zvidlib-vp9-decoder/tests/fixtures/vp9_bbb_256x144.webm",
            Vp9Profile0,
        ),
        video(
            "vp9-profile1",
            "crates/zvidlib-vp9-decoder/tests/fixtures/vp9_bbb_160x90_444.mp4",
            Vp9Profile1,
        ),
        audio("aac-lc", "tests/fixtures/codec/aac_lc_mono_48k.m4a"),
        audio("aac-he-v2", "tests/fixtures/codec/aac_he_v2_44k.m4a"),
        audio("alac", "tests/fixtures/codec/alac_s16_stereo_44k.m4a"),
        audio("mp3", "tests/fixtures/codec/mp3_stereo_44k.mp4"),
        audio("mp2", "tests/fixtures/codec/mp2_stereo_48k.mp4"),
        audio("pcm", "tests/fixtures/codec/pcm_lpcm_f32_3ch_48k.mov"),
        audio("g711", "tests/fixtures/codec/g711_alaw_mono_8k.mov"),
        audio(
            "flac",
            "crates/zvidlib-flac-decoder/tests/fixtures/flac_s16_stereo_44k.mkv",
        ),
        audio(
            "opus-webm",
            "crates/zvidlib-opus/tests/fixtures/opus_stereo.webm",
        ),
        audio(
            "opus-hybrid",
            "crates/zvidlib-opus/tests/fixtures/opus_hybrid_mono.mp4",
        ),
        audio(
            "ac3",
            "crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mp4",
        ),
        audio(
            "eac3",
            "crates/zvidlib-container/tests/fixtures/dolby/eac3_5.1_48k.mkv",
        ),
        vorbis(),
    ]
}
