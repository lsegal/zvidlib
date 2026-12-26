# `zvidlib-opus` test fixtures

The fixtures this crate's tests and benchmarks read; other crates that read them reach them here.

FFmpeg is only the offline fixture oracle. It is not a build, test, or runtime
dependency, and zvidlib's native codec implementations may not call or link it.

`opus_celt_stereo.mp4`, `opus_hybrid_mono.mp4` and `opus_silk_mono.mp4` are
half-second Opus tracks encoded by libopus, one per Opus coding mode: CELT
fullband stereo (TOC configuration 31), hybrid fullband mono (15) and SILK
narrowband mono (1). `crates/zvidlib-opus/tests/opus_codec.rs` checks every packet is in the mode
its name says, so a regenerated fixture that drifts to another mode fails. The
stereo one is music from the bundled `examples/media/BigBuckBunny.mp4`; the
mono ones are a synthetic voice written by `opus_speechlike.py` here, a pulse
train through moving formant filters with an unvoiced burst, which libopus
codes as speech. FFmpeg writes each with a `dOps` box, an edit list whose media
time is the 312-sample pre-skip, and a last sample whose duration is shortened
to trim the end, which is the form zvidlib has to read. They were generated
offline with

```sh
ffmpeg -ss 20 -t 0.5 -i ../../../../examples/media/BigBuckBunny.mp4 -vn -ac 2 \
  -ar 48000 -c:a libopus -b:a 96k -frame_duration 20 -movflags +faststart \
  opus_celt_stereo.mp4
python3 opus_speechlike.py speech.f32 1.0
ffmpeg -f f32le -ar 48000 -ac 1 -i speech.f32 -t 0.5 -c:a libopus -b:a 28k \
  -application voip -frame_duration 20 -movflags +faststart opus_hybrid_mono.mp4
ffmpeg -f f32le -ar 48000 -ac 1 -i speech.f32 -t 0.5 -c:a libopus -b:a 8k \
  -application voip -frame_duration 20 -movflags +faststart opus_silk_mono.mp4
```

Each `opus_*_libopus.s16` is libopus's decode of its fixture as interleaved
16-bit little-endian PCM, the first 24 000 frames of

```sh
ffmpeg -c:a libopus -i opus_celt_stereo.mp4 -f s16le opus_celt_stereo.s16
```

FFmpeg trims the pre-skip but, at the version used, not the end padding, which
is why only the encoded length is kept.

`opus_stereo.webm` is the same half second of music encoded by libopus
straight into WebM, which FFmpeg writes with the pre-skip as `CodecDelay` and
the end trim as the last block's `DiscardPadding`.
`opus_stereo_webm_libopus.s16` is libopus's decode of it, which FFmpeg trims
by both to exactly the 24 000 encoded frames:

```sh
ffmpeg -ss 20 -t 0.5 -i ../../../../examples/media/BigBuckBunny.mp4 -vn -ac 2 \
  -ar 48000 -c:a libopus -b:a 96k -frame_duration 20 opus_stereo.webm
ffmpeg -c:a libopus -i opus_stereo.webm -f s16le opus_stereo_webm_libopus.s16
```

`opus_stereo.webm` is the same half second of music encoded by libopus
straight into WebM, which FFmpeg writes with the pre-skip as `CodecDelay` and
the end trim as the last block's `DiscardPadding`.
`opus_stereo_webm_libopus.s16` is libopus's decode of it, which FFmpeg trims
by both to exactly the 24 000 encoded frames:

```sh
ffmpeg -ss 20 -t 0.5 -i ../../../../examples/media/BigBuckBunny.mp4 -vn -ac 2 \
  -ar 48000 -c:a libopus -b:a 96k -frame_duration 20 opus_stereo.webm
ffmpeg -c:a libopus -i opus_stereo.webm -f s16le opus_stereo_webm_libopus.s16
```

The channel mapping family fixtures are synthetic: a different pair of tones
and a little noise in every channel, written by `opus_multichannel.c` here
against libopus 1.6.1. It encodes with libopus's multistream encoder (family 2
as `opus_multistream_surround_encoder_create` lays it out, family 255 with one
coupled pair and the output channels rotated against the streams) or its
projection encoder (family 3), writes the packets to an Ogg Opus file, and
decodes them again with libopus's multistream or projection decoder into the
`*_libopus.s16` reference: interleaved 16-bit little-endian PCM with the
pre-skip removed and the end trimmed to the encoded length. FFmpeg copies the
Ogg files into the containers:

| Fixture | Family | Channels | Frames |
| --- | --- | --- | --- |
| `opus_foa_family2.mp4` | 2, first-order ambisonics | 4 | 12 000 |
| `opus_toa_family2.webm` | 2, third-order ambisonics | 16 | 4 800 |
| `opus_foa_family3.mp4` | 3, first-order ambisonics | 4 | 12 000 |
| `opus_toa_family3.webm` | 3, third-order ambisonics | 16 | 4 800 |
| `opus_discrete_family255.webm` | 255, discrete | 3 | 12 000 |

```sh
cc -O2 opus_multichannel.c $(pkg-config --cflags --libs opus) -o gen
./gen 2 4 12000 foa2.ogg opus_foa_family2_libopus.s16
./gen 2 16 4800 toa2.ogg opus_toa_family2_libopus.s16
./gen 3 4 12000 foa3.ogg opus_foa_family3_libopus.s16
./gen 3 16 4800 toa3.ogg opus_toa_family3_libopus.s16
./gen 255 3 12000 d255.ogg opus_discrete_family255_libopus.s16
ffmpeg -i foa2.ogg -c copy opus_foa_family2.mp4
ffmpeg -i toa2.ogg -c copy opus_toa_family2.webm
ffmpeg -i foa3.ogg -c copy foa3.mp4
python3 opus_dops_family3.py foa3.ogg foa3.mp4 opus_foa_family3.mp4
ffmpeg -i toa3.ogg -c copy opus_toa_family3.webm
ffmpeg -i d255.ogg -c copy opus_discrete_family255.webm
```

FFmpeg's MP4 muxer keeps only one byte per channel of a family 3 `dOps`
mapping, which cuts the demixing matrix short, so `opus_dops_family3.py`
writes the whole matrix from the Ogg header back into the box.

The official RFC 8251 decoder test
vectors are 75 MB and are not committed; CI downloads them for
`rfc8251_test_vectors_pass_opus_compare`.
