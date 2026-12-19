# Codec test fixtures

The fixtures of the codecs zvidlib implements live with the crate that implements each one (#604), each described by that crate's `tests/fixtures/README.md`:

- `crates/zvidlib-av1/tests/fixtures/`
- `crates/zvidlib-av1-decoder/tests/fixtures/`
- `crates/zvidlib-flac-decoder/tests/fixtures/`
- `crates/zvidlib-hevc-decoder/tests/fixtures/`
- `crates/zvidlib-opus/tests/fixtures/`
- `crates/zvidlib-vorbis-decoder/tests/fixtures/`
- `crates/zvidlib-vp8/tests/fixtures/`
- `crates/zvidlib-vp9-decoder/tests/fixtures/`

This directory keeps the AAC, MP3, PCM, G.711 and ALAC fixtures, which the root package's `NativeAacDecoder`, `NativeMp3Decoder`, `NativePcmDecoder` and `NativeAlacDecoder` tests and audio benchmarks read.

FFmpeg is only the offline fixture oracle. It is not a build, test, or runtime
dependency, and zvidlib's native codec implementations may not call or link it.

`aac_lc_mono_48k.m4a` is a two-second 48 kHz mono AAC-LC track used by the
`audio_decode` benchmark target. The bundled `examples/media/BigBuckBunny.mp4`
sample supplies the stereo arm, but it is stereo-only and carries no edit list,
while `NativeAacDecoder` accepts AAC-LC mono as well and rejects everything
beyond stereo - so mono and stereo together are the backend's entire supported
input space. This fixture also carries a real `elst` whose media time is the
decoder priming, which is what makes the edit-list and gapless priming/padding
mapping in `AacSampleReader` measurable at all. It was generated offline with

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=2.048" \
  -af "volume=0.5,tremolo=f=5:d=0.7" -ac 1 -c:a aac -b:a 64k \
  -movflags +faststart aac_lc_mono_48k.m4a
```

The duration is 2.048 s rather than a round two seconds so that the media
duration is an exact multiple of the 1024-sample AAC-LC access unit and no
packet's indexed interval is truncated. As above, FFmpeg is only the offline
fixture generator and is not a build, test, or runtime dependency.

`aac_reference.bin` is the AAC decode both AAC tracks above produced before
issue #561 replaced Symphonia's AAC decoder with the platform ones on macOS
and Windows, and what `tests/native_aac_decoder.rs` holds AudioToolbox and
Media Foundation to; on Linux, which still decodes through Symphonia, the same
test holds Symphonia to it. For the bundled stereo sample and then the mono
fixture, it holds three 1024-frame windows of each one's presentation
timeline, as `AacSampleReader` returned them over `symphonia-codec-aac` 0.5.5
with a preroll of two access units: the first window, one starting at half the
presentation length plus 333 frames, and the last full window. The samples are
interleaved little-endian `f32`, 36,864 bytes in all. It must only ever be
regenerated with Symphonia, on Linux; a platform decoder is compared against it
by signal-to-noise ratio, since AAC decoders are not bit-exact with each other.

The HE-AAC fixtures are what `tests/native_he_aac_decoder.rs` holds every
`NativeAacDecoder` backend to on HE-AAC v1 and v2 (#702). They share a 2.048 s
44.1 kHz source with a tremolo tone, a 5 kHz tone and high-passed pink noise in
the SBR band, its right channel delayed seven samples, generated with

```sh
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=2.048" \
  -f lavfi -i "anoisesrc=color=pink:sample_rate=44100:duration=2.048:amplitude=0.2:seed=7" \
  -f lavfi -i "sine=frequency=5000:sample_rate=44100:duration=2.048" \
  -filter_complex "[0]volume=0.4,tremolo=f=5:d=0.6[s];[1]highpass=f=6000[n];[2]volume=0.15[h];\
[s][n][h]amix=inputs=3:normalize=0,aformat=channel_layouts=mono,asplit=2[l][r0];\
[r0]adelay=7[r];[l][r]join=inputs=2:channel_layout=stereo[a]" -map "[a]" source.wav
```

- `aac_he_v1_stereo_44k.m4a` is AudioToolbox's HE-AAC through FFmpeg
  (`ffmpeg -i source.wav -c:a aac_at -profile:a 4 -b:a 40k -movflags +faststart`):
  the backward-compatible SBR extension, a sample entry and timescale at the
  44.1 kHz output rate, and an edit list trimming 2112 frames of priming.
  FFmpeg gave one sample-table entry a duration of 1843 ticks where its
  access unit decodes to 2048 frames like every other; that one entry was
  patched to 2048 in place.
- `aac_he_v2_44k.m4a` is AudioToolbox's own HE-AAC v2
  (`afconvert -f m4af -d aacp -b 24000 source.wav`): a mono core with the SBR
  and PS extensions, a sample entry and timescale at the 22.05 kHz core rate
  that still gives two channels, and no edit list.
- `aac_he_v1_implicit_44k.m4a` is the first fixture remuxed through ADTS by
  FFmpeg (`-c copy -f adts`, then `-c copy` back to MP4), which leaves a plain
  AAC-LC configuration whose SBR only the 44.1 kHz sample entry gives away.

`aac_he_reference.bin` holds FFmpeg's decode of three 1024-frame windows of
each HE-AAC fixture's presentation, written by
`tools/aac_he_reference/make_reference.py` from FFmpeg decodes made as its
docstring shows; it also describes the format.
FFmpeg decodes every access unit in order with no trimming of its own, and the
script applies each fixture's edit list. As above, FFmpeg is only the offline
reference and is not a build, test, or runtime dependency.

The Matroska AAC fixtures are the AAC tracks above copied packet for packet
into Matroska, which `tests/matroska_aac.rs` holds sample for sample to the MP4
tracks they came from (#797). `tools/aac_matroska/make_fixtures.py` writes all
four with FFmpeg, whose docstring has the details:

- `aac_lc_h264_48k.mkv`: `aac_lc_mono_48k.m4a`'s track as `A_AAC`, with
  `CodecDelay` and `DiscardPadding`, under a 64x48 H.264 Constrained Baseline
  video track, with `Cues`.
- `aac_he_v1_stereo_44k.mkv` and `aac_he_v2_44k.mkv`: the HE-AAC v1 and v2
  fixtures as `A_AAC`. `aac_he_v2_44k.m4a` has no edit list, so zvidlib
  presents its whole decode, but FFmpeg reads AudioToolbox's own gapless
  metadata and writes its 4224 frames of priming and 1714 of padding as
  `CodecDelay` and `DiscardPadding`; the test offsets the MP4 by them.
- `aac_lc_legacy_48k.mkv`: `aac_lc_mono_48k.m4a`'s track as a legacy
  `A_AAC/MPEG4/LC` track with no `CodecPrivate`, rewritten from FFmpeg's
  `A_AAC` remux, which FFmpeg cannot write itself.

The MP3 fixtures are what `tests/native_mp3_decoder.rs` holds
`NativeMp3Decoder` to (#771), each a second long and made by FFmpeg's own
muxers, so each carries the trims FFmpeg writes: an edit list in MP4 and
QuickTime, and `CodecDelay` and `DiscardPadding` in Matroska.

- `mp3_stereo_44k.mp4`: libmp3lame at 128 kbit/s in an `mp4a` sample entry
  whose `esds` names object type `0x6B`.
- `mp3_mono_22k.mkv`: MPEG-2 Layer III at 32 kbit/s as `A_MPEG/L3`, whose
  small frames reach back across several others for their main data.
- `mp3_vbr_48k.mov`: variable bit rate in QuickTime's `.mp3` sample entry.
- `mp2_stereo_48k.mp4`: FFmpeg's MPEG-1 Layer II encoder in `mp4a` with
  object type `0x6B`.
- `mp2_stereo_44k.mkv`: MPEG-1 Layer II as `A_MPEG/L2` (#788).
- `mp2_mono_24k.mkv`: MPEG-2 Layer II at 24 kHz as `A_MPEG/L2`, whose frames
  are still 1152 samples where Layer III's are 576 below 32 kHz.

They were generated with

```sh
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 \
  -f lavfi -i sine=frequency=660:sample_rate=44100:duration=1 \
  -filter_complex "[0][1]amerge=inputs=2,volume=0.5,tremolo=f=5:d=0.6" \
  -c:a libmp3lame -b:a 128k mp3_stereo_44k.mp4
ffmpeg -f lavfi -i "sine=frequency=330:sample_rate=22050:duration=1" \
  -af "volume=0.6,tremolo=f=4:d=0.7" -c:a libmp3lame -b:a 32k mp3_mono_22k.mkv
ffmpeg -f lavfi -i "sine=frequency=550:sample_rate=48000:duration=1" \
  -f lavfi -i "anoisesrc=color=pink:sample_rate=48000:duration=1:amplitude=0.1:seed=3" \
  -filter_complex "[0][1]amerge=inputs=2,volume=0.6" -c:a libmp3lame -q:a 4 mp3_vbr_48k.mov
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=1" -ac 2 \
  -af "tremolo=f=3:d=0.5" -c:a mp2 -b:a 192k mp2_stereo_48k.mp4
ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100:duration=1" -ac 2 \
  -af "tremolo=f=3:d=0.5" -c:a mp2 -b:a 192k mp2_stereo_44k.mkv
ffmpeg -f lavfi -i "sine=frequency=330:sample_rate=24000:duration=1" \
  -af "volume=0.6,tremolo=f=4:d=0.7" -c:a mp2 -b:a 64k mp2_mono_24k.mkv
```

`mp3_lame_info_44k.mp4` (MPEG-1 Layer III, stereo) and `mp3_lame_info_22k.mkv`
(MPEG-2 Layer III, mono) are LAME `.mp3` files remuxed with the encoder's
Xing/Info frame kept as the track's first packet and no edit list or
`CodecDelay`, so only that frame's LAME tag times them (#789). Each
`*_trimmed.mp4` is FFmpeg's ordinary remux of the same `.mp3`, which drops the
Info frame and writes an edit list, and is what the Info-frame track must
present sample for sample. `mp3_lame_info_22k_cued.mkv` is
`mp3_lame_info_22k.mkv`'s MP3 packets with a VP8 video track and `Cues` added,
which `WebmCuedIndex` indexes span by span (#792).
`tools/mp3_reference/make_info_frame_fixtures.py` writes all five.

`mp3_reference.bin` is FFmpeg's decode of three 512-frame windows of each
one's trimmed presentation timeline - the first, one starting at half its
length plus 333 frames, and the last - as interleaved little-endian `f32`,
written by `tools/mp3_reference/make_reference.py`, whose docstring has the
commands. The Layer II fixtures are decoded with FFmpeg's floating-point `mp2float`
decoder, since FFmpeg reads `A_MPEG/L2` with its fixed-point `mp2` one by
default. MP3 decoders are not bit-exact with each other, so the test compares
by signal-to-noise ratio.

## PCM

The uncompressed PCM fixtures are what `tests/pcm.rs` decodes (#799). Each
holds PCM generated with integer arithmetic only, so the test regenerates it
exactly and compares the decode sample for sample. For channel `c` and frame
`n` it is a triangle wave `|((n * (step + step_per_channel * c)) mod 4A) - 2A| - A`
plus the top `noise_bits` bits of a per-channel xorshift32 (shifts 13, 17, 5,
seeded with `0x9E3779B9 ^ (c + 1) * 0x85EBCA6B`) less half their range: the
same generator `crates/zvidlib-flac-decoder/tests/fixtures/README.md`
describes.

- `pcm_sowt_s16_stereo_44k.mov` (QuickTime `sowt`), `pcm_ipcm_s16_stereo_44k.mp4`
  (ISO/IEC 23003-5 `ipcm` with `pcmC`) and `pcm_s16_stereo_44k.mkv` (Matroska
  `A_PCM/INT/LIT`) hold 5,000 frames of 16-bit stereo at 44.1 kHz, with
  `A = 12000`, `step = 480`, `step_per_channel = 53` and 4 noise bits.
- `pcm_in24_mono_48k.mov` (QuickTime `in24`, big-endian per its `wave` box's
  `enda`) holds 5,000 frames of 24-bit mono at 48 kHz, with `A = 3000000`,
  `step = 120000`, `step_per_channel = 13001` and 8 noise bits.
- `pcm_lpcm_f32_3ch_48k.mov` (a QuickTime version 2 `lpcm` sound description
  with float flags) holds 2,000 frames of three-channel 32-bit float at
  48 kHz: the 24-bit generator with `A = 3000000`, `step = 90000`,
  `step_per_channel = 7001` and 8 noise bits, each sample divided by `2^23`,
  which a float holds exactly.

FFmpeg writes every QuickTime and MP4 track above as one sample per frame in a
single chunk, so the demuxer regroups the frames into packets.

```python
import struct

def gen(channels, frames, amp, k0, kstep, noise_bits):
    states = [(0x9E3779B9 ^ ((c + 1) * 0x85EBCA6B)) & 0xFFFFFFFF for c in range(channels)]
    out = []
    for n in range(frames):
        for c in range(channels):
            s = states[c]
            s ^= (s << 13) & 0xFFFFFFFF
            s ^= s >> 17
            s ^= (s << 5) & 0xFFFFFFFF
            states[c] = s
            t = (n * (k0 + kstep * c)) % (4 * amp)
            out.append(abs(t - 2 * amp) - amp + (s >> (32 - noise_bits)) - (1 << (noise_bits - 1)))
    return out

open("s16.raw", "wb").write(b"".join(struct.pack("<h", v) for v in gen(2, 5000, 12000, 480, 53, 4)))
open("s24.raw", "wb").write(b"".join(struct.pack("<i", v)[:3] for v in gen(1, 5000, 3000000, 120000, 13001, 8)))
open("f32.raw", "wb").write(b"".join(struct.pack("<f", v / 8388608) for v in gen(3, 2000, 3000000, 90000, 7001, 8)))
```

```sh
ffmpeg -f s16le -ar 44100 -ac 2 -i s16.raw -c:a pcm_s16le pcm_sowt_s16_stereo_44k.mov
ffmpeg -f s16le -ar 44100 -ac 2 -i s16.raw -c:a pcm_s16le pcm_ipcm_s16_stereo_44k.mp4
ffmpeg -f s16le -ar 44100 -ac 2 -i s16.raw -c:a pcm_s16le pcm_s16_stereo_44k.mkv
ffmpeg -f s24le -ar 48000 -ac 1 -i s24.raw -c:a pcm_s24be pcm_in24_mono_48k.mov
ffmpeg -f f32le -ar 48000 -ac 3 -i f32.raw -c:a pcm_f32le pcm_lpcm_f32_3ch_48k.mov
```

`pcm_vp9_16k.{mp4,mkv}` are half a second of 64x64 lossless VP9 at 10 fps
beside a 440 Hz 16-bit PCM tone at 16 kHz in stereo, for `OnDemandPlayer`,
which needs a video track. The MP4's `ipcm` track interleaves its frames with
the video in chunks of 2,048, 1,024 and 832 frames. They were generated with

## G.711

The G.711 A-law and μ-law fixtures are what `tests/g711.rs` decodes (#888).
Each holds 6,000 frames at 8 kHz whose code for frame `i` and channel `c` is
`(37 * i + 101 * c) % 256`, so every code appears in every channel, and the
test regenerates the codes rather than storing them.

- `g711_alaw_mono_8k.mov` (QuickTime `alaw`) and `g711_mulaw_stereo_8k.mov`
  (QuickTime `ulaw`).
- `g711_alaw_stereo_8k.mkv` and `g711_mulaw_mono_8k.mkv` (Matroska `A_MS/ACM`
  with `WAVEFORMATEX` tag `0x0006` and `0x0007`).
- `g711_reference.bin` is FFmpeg's 16-bit little-endian decode of every A-law
  code from 0 to 255, then of every μ-law code: the ITU-T G.711 tables the
  decoded samples are held to.

```sh
python3 -c "
for name, ch in [('mono', 1), ('stereo', 2)]:
    open(name + '.raw', 'wb').write(bytes((i * 37 + c * 101) % 256 for i in range(6000) for c in range(ch)))
open('codes.raw', 'wb').write(bytes(range(256)))"
ffmpeg -f alaw -ar 8000 -ac 1 -i mono.raw -c:a copy g711_alaw_mono_8k.mov
ffmpeg -f mulaw -ar 8000 -ac 2 -i stereo.raw -c:a copy g711_mulaw_stereo_8k.mov
ffmpeg -f alaw -ar 8000 -ac 2 -i stereo.raw -c:a copy g711_alaw_stereo_8k.mkv
ffmpeg -f mulaw -ar 8000 -ac 1 -i mono.raw -c:a copy g711_mulaw_mono_8k.mkv
ffmpeg -f alaw -ar 8000 -ac 1 -i codes.raw -f s16le alaw.s16
ffmpeg -f mulaw -ar 8000 -ac 1 -i codes.raw -f s16le mulaw.s16
cat alaw.s16 mulaw.s16 > g711_reference.bin
```

## ALAC

The fixtures `tests/alac_decode.rs` reads (issue #800).
`alac_s16_stereo_44k.{m4a,mov,mkv}` hold 10,000 frames of 16-bit stereo at
44.1 kHz, and `alac_s24_5_1_48k.{m4a,mkv}` 5,000 frames of 24-bit 5.1 at
48 kHz: the same streams as an MP4 `alac` sample entry, a QuickTime version 1
sound description whose `alac` box is inside a `wave` box, and a Matroska
`A_ALAC` track. FFmpeg codes them in 4096-sample frames, so the last frame of
each is a partial frame whose header carries its sample count, and the
Matroska blocks' millisecond timestamps cannot time the frames: the demuxer
has to read each frame's length from its header. The PCM is the one
`crates/zvidlib-flac-decoder/tests/fixtures/README.md` describes for its FLAC
fixtures, made by the Python there into `s16.raw` and `s24.raw`, and FFmpeg
9.1 decodes each fixture back to the exact input:

```sh
for ext in m4a mov mkv; do
  ffmpeg -f s16le -ar 44100 -ac 2 -i s16.raw -c:a alac alac_s16_stereo_44k.$ext
done
for ext in m4a mkv; do
  ffmpeg -f s24le -ar 48000 -ch_layout 5.1 -i s24.raw -c:a alac alac_s24_5_1_48k.$ext
done
```

`alac_vp9_16k.{mp4,mkv}` are half a second of 64x64 lossless VP9 at 10 fps
beside a 440 Hz ALAC tone at 16 kHz in stereo, for `OnDemandPlayer`, which
needs a video track:

```sh
for ext in mp4 mkv; do
  ffmpeg -f lavfi -i "testsrc=size=64x64:rate=10:duration=0.5" \
    -f lavfi -i "sine=frequency=440:sample_rate=16000:duration=0.5" \
    -filter_complex "[1]aformat=channel_layouts=stereo[a]" -map 0:v -map "[a]" \
    -c:v libvpx-vp9 -lossless 1 -pix_fmt yuv420p -c:a pcm_s16le pcm_vp9_16k.$ext

    -c:v libvpx-vp9 -lossless 1 -pix_fmt yuv420p -c:a alac alac_vp9_16k.$ext
done
```
