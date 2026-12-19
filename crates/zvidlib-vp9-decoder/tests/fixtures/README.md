# `zvidlib-vp9-decoder` test fixtures

The fixtures this crate's tests and benchmarks read; other crates that read them reach them here.

FFmpeg is only the offline fixture oracle. It is not a build, test, or runtime
dependency, and zvidlib's native codec implementations may not call or link it.

`vp9_bbb_256x144.mp4` and `vp9_bbb_250x142.mp4` are VP9 profile 0 (8-bit
4:2:0) tracks encoded by libvpx from the bundled sample, for the VP9 decoder
(issue #527). The first is 48 frames at 256x144 in two groups of pictures,
encoded in two passes so that libvpx codes hidden alternate reference frames,
each carried in a superframe with the frame shown after it; the second is 12
frames at 250x142, whose edges are not a multiple of 8. Both leave their color
space unspecified and use studio range. They were generated offline with
FFmpeg 6.0's libvpx wrapper:

```sh
B=../../../../examples/media/BigBuckBunny.mp4
ffmpeg -ss 10 -i $B -an -frames:v 48 -vf scale=256:144 -pix_fmt yuv420p bbb.y4m
ffmpeg -ss 20 -i $B -an -frames:v 12 -vf scale=250:142 -pix_fmt yuv420p bbb_odd.y4m
A="-c:v libvpx-vp9 -auto-alt-ref 1 -deadline good -cpu-used 2 -row-mt 0"
W="$A -b:v 200k -g 24 -keyint_min 24 -lag-in-frames 16 -arnr-maxframes 5"
O="$A -b:v 150k -g 12 -keyint_min 12 -lag-in-frames 8"
ffmpeg -i bbb.y4m $W -pass 1 -passlogfile a -f null /dev/null
ffmpeg -i bbb.y4m $W -pass 2 -passlogfile a -movflags +faststart vp9_bbb_256x144.mp4
ffmpeg -i bbb_odd.y4m $O -pass 1 -passlogfile b -f null /dev/null
ffmpeg -i bbb_odd.y4m $O -pass 2 -passlogfile b -movflags +faststart vp9_bbb_250x142.mp4
```

`libvpx_vp9_test_vectors.txt` lists the VP9 test vectors of libvpx's own test
suite for profiles 0 to 3 (the `vp90-2-*`, `vp91-2-*`, `vp92-2-*` and `vp93-2-*`
names of libvpx's `test/test_vectors.cc`).
They are not checked in: CI downloads each, with the `.md5` file of per-frame
digests libvpx's test harness checks, from the WebM project's test-data bucket
and runs the ignored `vp9_dec::tests::libvpx_test_vectors` test over them, which
reads the WebM and IVF files directly and requires every shown frame's MD5 to
match libvpx's.

`vp9_bbb_256x144.webm` is `vp9_bbb_256x144.mp4` remuxed to WebM without
re-encoding (`ffmpeg -i vp9_bbb_256x144.mp4 -c copy vp9_bbb_256x144.webm`), a
`V_VP9` track with no `CodecPrivate`; `crates/zvidlib-vp9-decoder/src/vp9_dec/tests.rs` checks that
`WebmDemuxer` yields the same chunks and that they decode to the same digests.

`vp9_bbb_160x90_10bit.mp4` and `vp9_bbb_160x90_12bit.webm` are VP9 profile 2
tracks encoded by libvpx from the bundled sample, for profile 2 decoding (issue
#706): 24 frames at 10 bits in MP4, a two-pass encode whose superframes carry
hidden alternate reference frames, and 12 frames at 12 bits in WebM. 90 rows is
not a multiple of 8. Each `_yuv.sha256` line is the SHA-256 of one frame as
libvpx decodes it, its Y, U and V planes with two little-endian bytes a sample,
which the native unit test and the browser test check;
`vp9_bbb_160x90_10bit_rgba.sha256` is this crate's `Rgba8` conversion of those
frames, which the conformance test and the browser's software fallback check.
They were generated offline with FFmpeg 9.1's libvpx wrapper:

```sh
B=../../../../examples/media/BigBuckBunny.mp4
ffmpeg -ss 10 -i $B -an -frames:v 24 -vf scale=160:90 -pix_fmt yuv420p10le -strict -1 f10.y4m
ffmpeg -ss 20 -i $B -an -frames:v 12 -vf scale=160:90 -pix_fmt yuv420p12le -strict -1 f12.y4m
A="-c:v libvpx-vp9 -profile:v 2 -auto-alt-ref 1 -deadline good -cpu-used 2 -row-mt 0"
W="$A -b:v 120k -g 24 -keyint_min 24 -lag-in-frames 16 -arnr-maxframes 5"
O="$A -b:v 150k -g 12 -keyint_min 12 -lag-in-frames 8"
ffmpeg -i f10.y4m $W -pass 1 -passlogfile p10 -f null /dev/null
ffmpeg -i f10.y4m $W -pass 2 -passlogfile p10 -movflags +faststart vp9_bbb_160x90_10bit.mp4
ffmpeg -i f12.y4m $O -pass 1 -passlogfile p12 -f null /dev/null
ffmpeg -i f12.y4m $O -pass 2 -passlogfile p12 vp9_bbb_160x90_12bit.webm
ffmpeg -c:v libvpx-vp9 -i vp9_bbb_160x90_10bit.mp4 -f framehash -hash sha256 -pix_fmt yuv420p10le -
ffmpeg -c:v libvpx-vp9 -i vp9_bbb_160x90_12bit.webm -f framehash -hash sha256 -pix_fmt yuv420p12le -
```

`vp9_bbb_160x90_444.mp4`, `vp9_bbb_160x90_10bit_422.mp4` and
`vp9_bbb_160x90_rgb.webm` are VP9 profile 1 and 3 tracks encoded by libvpx
from the bundled sample, for profile 1 and 3 decoding (issue #884): 16 frames
of 8-bit 4:4:4 (profile 1) and 16 frames of 10-bit 4:2:2 (profile 3) in MP4,
both two-pass encodes whose superframes carry hidden alternate reference
frames, and 6 frames of 8-bit RGB (profile 1, `color_space` `CS_RGB`, whose
planes are G, B and R) in WebM. Each `_yuv.sha256` line is the SHA-256 of one
frame as libvpx decodes it, its three planes in order with two little-endian
bytes a sample above 8 bits, which the native unit test checks; each
`_rgba.sha256` line is this crate's `Rgba8` conversion of that frame, which the
conformance test checks. They were generated offline with FFmpeg 9.1's libvpx
wrapper:

```sh
B=../../../../examples/media/BigBuckBunny.mp4
ffmpeg -ss 12 -i $B -an -frames:v 16 -vf scale=160:90 -pix_fmt yuv444p f444.y4m
ffmpeg -ss 16 -i $B -an -frames:v 16 -vf scale=160:90 -pix_fmt yuv422p10le -strict -1 f422.y4m
ffmpeg -ss 22 -i $B -an -frames:v 6 -vf scale=160:90 -pix_fmt gbrp -c:v ffv1 rgb.mkv
A="-c:v libvpx-vp9 -auto-alt-ref 1 -deadline good -cpu-used 2 -row-mt 0"
W="$A -b:v 120k -g 24 -keyint_min 24 -lag-in-frames 16 -arnr-maxframes 5"
ffmpeg -i f444.y4m $W -profile:v 1 -pass 1 -passlogfile a -f null /dev/null
ffmpeg -i f444.y4m $W -profile:v 1 -pass 2 -passlogfile a -movflags +faststart vp9_bbb_160x90_444.mp4
ffmpeg -i f422.y4m $W -profile:v 3 -pass 1 -passlogfile b -f null /dev/null
ffmpeg -i f422.y4m $W -profile:v 3 -pass 2 -passlogfile b -movflags +faststart vp9_bbb_160x90_10bit_422.mp4
ffmpeg -i rgb.mkv -c:v libvpx-vp9 -profile:v 1 -deadline good -cpu-used 2 -row-mt 0 -b:v 200k -g 6 vp9_bbb_160x90_rgb.webm
ffmpeg -c:v libvpx-vp9 -i vp9_bbb_160x90_444.mp4 -f framehash -hash sha256 -pix_fmt yuv444p -
ffmpeg -c:v libvpx-vp9 -i vp9_bbb_160x90_10bit_422.mp4 -f framehash -hash sha256 -pix_fmt yuv422p10le -
ffmpeg -c:v libvpx-vp9 -i vp9_bbb_160x90_rgb.webm -f framehash -hash sha256 -pix_fmt gbrp -
```
