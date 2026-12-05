# `zvidlib-flac-decoder` test fixtures

The fixtures the root package's `tests/flac_decode.rs` reads (issue #775).

FFmpeg is only the offline fixture oracle. It is not a build, test, or runtime
dependency, and zvidlib's native codec implementations may not call or link it.

`flac_s16_stereo_44k.{mp4,mkv}` hold 10,000 frames of 16-bit stereo at
44.1 kHz, and `flac_s24_5_1_48k.{mp4,mkv}` 5,000 frames of 24-bit 5.1 at
48 kHz, each the same stream once in an MP4 `fLaC` sample entry and once in a
Matroska `A_FLAC` track. FFmpeg codes them in 4096-sample frames, so the last
frame of each is short and its header carries an explicit block size, and the
Matroska blocks' millisecond timestamps cannot time the frames: the demuxer
has to read each frame's block size from its header. The PCM is integer
arithmetic only, so `tests/flac_decode.rs` regenerates it exactly and compares
the decode sample for sample: for channel `c` and frame `n`, a triangle wave
`|((n * (step + step_per_channel * c)) mod 4A) - 2A| - A` plus the top
`noise_bits` bits of a per-channel xorshift32 (shifts 13, 17, 5, seeded with
`0x9E3779B9 ^ (c + 1) * 0x85EBCA6B`) less half their range. The 16-bit stream
uses `A = 12000`, `step = 480`, `step_per_channel = 53` and 4 noise bits; the
24-bit one `A = 3000000`, `step = 120000`, `step_per_channel = 13001` and 8.
They were generated offline with this Python and FFmpeg 9.1, and FFmpeg decodes
each one back to the exact input bytes:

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

open("s16.raw", "wb").write(b"".join(struct.pack("<h", v) for v in gen(2, 10000, 12000, 480, 53, 4)))
open("s24.raw", "wb").write(
    b"".join(struct.pack("<i", v)[:3] for v in gen(6, 5000, 3000000, 120000, 13001, 8))
)
```

```sh
ffmpeg -f s16le -ar 44100 -ac 2 -i s16.raw -c:a flac flac_s16_stereo_44k.mp4
ffmpeg -f s16le -ar 44100 -ac 2 -i s16.raw -c:a flac flac_s16_stereo_44k.mkv
ffmpeg -f s24le -ar 48000 -ch_layout 5.1 -i s24.raw -c:a flac flac_s24_5_1_48k.mp4
ffmpeg -f s24le -ar 48000 -ch_layout 5.1 -i s24.raw -c:a flac flac_s24_5_1_48k.mkv
```

`flac_vp9_16k.{mp4,mkv}` are half a second of 64x64 lossless VP9 at 10 fps
beside a 440 Hz FLAC tone at 16 kHz in stereo, for `OnDemandPlayer`, which
needs a video track. They were generated with

```sh
for ext in mp4 mkv; do
  ffmpeg -f lavfi -i "testsrc=size=64x64:rate=10:duration=0.5" \
    -f lavfi -i "sine=frequency=440:sample_rate=16000:duration=0.5" \
    -filter_complex "[1]aformat=channel_layouts=stereo[a]" -map 0:v -map "[a]" \
    -c:v libvpx-vp9 -lossless 1 -pix_fmt yuv420p -c:a flac flac_vp9_16k.$ext
done
```
