# `zvidlib-av1-decoder` test fixtures

The fixtures this crate's tests and benchmarks read; other crates that read them reach them here.

FFmpeg is only the offline fixture oracle. It is not a build, test, or runtime
dependency, and zvidlib's native codec implementations may not call or link it.

`big_buck_bunny_av1_yuv420.sha256` holds one canonical `FrameDigest` per
presentation frame (0-767) of the bundled `examples/media/BigBuckBunny.av1.mp4`
sample (SVT-AV1, 8-bit 4:2:0 Main, 960x540, limited range) as decoded by
FFmpeg's libdav1d wrapper, fingerprinted as `Yuv420p8` frames with limited
color range. They were generated offline with

```sh
ffmpeg -c:v libdav1d -i ../../../../examples/media/BigBuckBunny.av1.mp4 \
  -fps_mode passthrough -f rawvideo -pix_fmt yuv420p ref.yuv
```

and hashed as `FrameDigest::from_frame` does: the big-endian width and height,
the `Yuv420p8` tag (4), the limited-range tag (1), the plane count (3), then
each frame's Y, U and V samples. `crates/zvidlib-av1-decoder/src/av1_dec/tests.rs` checks the crate's AV1
decoder against every one of them. `big_buck_bunny_av1_rgba.sha256` carries the
`Rgba8` digests of the same libdav1d frames after this crate's BT.601
`convert_to_rgba8` (`crates/zvidlib-av1/src/av1_filters.rs`), the conversion
`native_av1_video_decoder_factory` applies to BT.601 (`matrix_coefficients` 6)
streams; `tests/av1_conformance.rs` and the browser fallback test in
`src/web_decoder.rs` compare the factory's output with them.

`av1_high444_64x64.mp4` is a single 64x64 8-bit 4:4:4 AV1 High-profile
frame. The browser fallback test in `src/web_decoder.rs` rewrites its `av1C`
to claim the Main profile, which AV1 does not allow at 4:4:4 (turning the
record's sequence header OBU into a metadata OBU so the two do not disagree),
as its example of a track neither decoder can take. It was generated offline with

```sh
ffmpeg -f lavfi -i testsrc=size=64x64:rate=30 -frames:v 1 -pix_fmt yuv444p hi.y4m
aomenc --profile=1 --cpu-used=8 --end-usage=q --cq-level=40 --limit=1 --ivf -o hi.ivf hi.y4m
ffmpeg -i hi.ivf -c copy -movflags +faststart av1_high444_64x64.mp4
```

As above, FFmpeg is only the offline fixture generator and is not a build,
test, or runtime dependency.

The `av1_*.mp4` fixtures below (except `av1_main10_*`) each hold six frames of 8-bit 4:2:0 AV1 Main,
coded to reach decoder tools the bundled `BigBuckBunny.av1.mp4` sample never
does (issue #519). Together they are about 58 KB.

| Fixture | Tools it exists to reach |
| --- | --- |
| `av1_palette_intrabc.mp4` | palette mode and intra block copy |
| `av1_film_grain.mp4` | film grain synthesis |
| `av1_superres.mp4` | super-resolution upscaling |
| `av1_qmatrix.mp4` | quantizer matrices (`using_qmatrix`) |
| `av1_tiles.mp4` | 2x2 tiles in two tile groups, with `context_update_tile_id` other than 0 |
| `av1_sb128.mp4` | 128x128 superblocks, at an odd frame size |
| `av1_segmentation_deltas.mp4` | segmentation, delta q and delta loop filter |
| `av1_compound_filters.mp4` | filter intra, wedge, difference-weighted and distance-weighted compound, dual filter |

They were generated offline with FFmpeg 6.0's libaom (3.6.0) and SVT-AV1
(1.4.1) wrappers from the bundled HEVC sample and FFmpeg's `testsrc`:

```sh
B=../../../../examples/media/BigBuckBunny.mp4
ffmpeg -ss 10 -i $B -an -frames:v 6 -vf scale=256:144 -pix_fmt yuv420p bbb.y4m
ffmpeg -ss 20 -i $B -an -frames:v 6 -vf scale=250:142 -pix_fmt yuv420p bbb_odd.y4m
ffmpeg -f lavfi -i testsrc=size=256x144:rate=30 -frames:v 6 -pix_fmt yuv420p screen.y4m
A="-c:v libaom-av1 -cpu-used 1 -movflags +faststart"
ffmpeg -i screen.y4m $A -crf 30 -enable-palette 1 -enable-intrabc 1 \
  -aom-params tune-content=screen av1_palette_intrabc.mp4
ffmpeg -i bbb.y4m $A -crf 40 -aom-params film-grain-test=1 av1_film_grain.mp4
ffmpeg -i bbb.y4m $A -crf 40 -aom-params enable-qm=1:qm-min=0:qm-max=15 av1_qmatrix.mp4
ffmpeg -i bbb.y4m $A -crf 40 -tile-columns 1 -tile-rows 1 \
  -aom-params num-tile-groups=2 av1_tiles.mp4
ffmpeg -i bbb_odd.y4m $A -crf 40 -aom-params sb-size=128 av1_sb128.mp4
ffmpeg -i bbb.y4m $A -crf 40 -aq-mode variance \
  -aom-params deltaq-mode=1:delta-lf-mode=1 av1_segmentation_deltas.mp4
ffmpeg -i bbb.y4m $A -crf 40 -enable-filter-intra 1 -enable-masked-comp 1 \
  -enable-interinter-wedge 1 -enable-diff-wtd-comp 1 -enable-dist-wtd-comp 1 \
  -enable-dual-filter 1 av1_compound_filters.mp4
ffmpeg -i bbb_odd.y4m -c:v libsvtav1 -preset 6 -crf 40 \
  -svtav1-params superres-mode=1:superres-denom=12 -movflags +faststart av1_superres.mp4
```

libaom's FFmpeg wrapper cannot set super-resolution, so that fixture comes from
SVT-AV1, which pads the odd 250x142 source to a coded 256x144. Each
`av1_*_yuv420.sha256` holds one `FrameDigest` per presentation frame of
FFmpeg/libdav1d's decode of the fixture, hashed exactly as
`big_buck_bunny_av1_yuv420.sha256` above but at each frame's decoded size:

```sh
ffmpeg -c:v libdav1d -i av1_film_grain.mp4 -fps_mode passthrough \
  -f rawvideo -pix_fmt yuv420p ref.yuv
```

libdav1d applies film grain by default, so `av1_film_grain_yuv420.sha256` is
the grain-applied output. `crates/zvidlib-av1-decoder/src/av1_dec/tests.rs` decodes every fixture,
compares every frame with these digests, and checks that each fixture's decode
reaches the tools it is listed against (recorded by `crates/zvidlib-av1-decoder/src/av1_dec/coverage.rs`
in test builds), so a regenerated fixture that stops using a tool fails rather
than silently losing its check. As above, FFmpeg is only the offline fixture
generator and is not a build, test, or runtime dependency.

The `av1_main10_*.mp4` fixtures each hold six frames of 10-bit 4:2:0 AV1
Main, coded to reach the same tools at 10 bits (issue #705):

| Fixture | Tools it exists to reach |
| --- | --- |
| `av1_main10_tools.mp4` | filter intra, wedge, difference-weighted and distance-weighted compound, dual filter, quantizer matrices |
| `av1_main10_film_grain.mp4` | film grain synthesis |
| `av1_main10_palette_intrabc.mp4` | palette mode and intra block copy |
| `av1_main10_superres.mp4` | super-resolution upscaling |

They were generated offline with aomenc (libaom 3.11) and SvtAv1EncApp from
the same sources at 10 bits:

```sh
B=../../../../examples/media/BigBuckBunny.mp4
P="-pix_fmt yuv420p10le -strict -1"
ffmpeg -ss 10 -i $B -an -frames:v 6 -vf scale=256:144 $P bbb10.y4m
ffmpeg -ss 20 -i $B -an -frames:v 6 -vf scale=250:142 $P bbb10_odd.y4m
ffmpeg -f lavfi -i testsrc=size=256x144:rate=30 -frames:v 6 $P screen10.y4m
A="--bit-depth=10 --input-bit-depth=10 --cpu-used=1 --end-usage=q --limit=6 --ivf"
aomenc $A --cq-level=40 --enable-filter-intra=1 --enable-masked-comp=1 \
  --enable-interinter-wedge=1 --enable-diff-wtd-comp=1 --enable-dist-wtd-comp=1 \
  --enable-dual-filter=1 --enable-qm=1 --qm-min=0 --qm-max=15 -o main10_tools.ivf bbb10.y4m
aomenc $A --cq-level=40 --film-grain-test=1 -o main10_film_grain.ivf bbb10.y4m
aomenc $A --cq-level=30 --tune-content=screen --enable-palette=1 --enable-intrabc=1 \
  -o main10_palette_intrabc.ivf screen10.y4m
SvtAv1EncApp -i bbb10_odd.y4m --preset 6 --crf 40 --input-depth 10 \
  --superres-mode 1 --superres-denom 12 -b main10_superres.ivf
for f in main10_tools main10_film_grain main10_palette_intrabc main10_superres; do
  ffmpeg -i $f.ivf -c copy -movflags +faststart av1_$f.mp4
done
```

Each `av1_main10_*_yuv420p10le.sha256` holds, per presentation frame, the
SHA-256 of FFmpeg/libdav1d's `yuv420p10le` output for that frame (its Y, U and
V samples as 16-bit little-endian words, film grain applied):

```sh
ffmpeg -c:v libdav1d -i av1_main10_tools.mp4 -fps_mode passthrough \
  -f rawvideo -pix_fmt yuv420p10le ref.yuv
```

`crates/zvidlib-av1-decoder/src/av1_dec/tests.rs` compares the decoder's
10-bit samples with them, so the 10-bit decode is checked before any
conversion to 8 bits.
`tests/av1_conformance.rs` compares them with the factory's `Yuv420p10`
output, whose tightly packed planes, laid end to end, are the same bytes.

Each `vp9_bbb_*_yuv420.sha256` holds one `FrameDigest` per presentation
frame of libvpx's own decode of the fixture, hashed as
`big_buck_bunny_av1_yuv420.sha256` above, and each `vp9_bbb_*_rgba.sha256` the
`Rgba8` digests of the same frames after this crate's BT.601
`convert_to_rgba8`, the conversion `native_vp9_video_decoder_factory` applies to
a stream that does not name its color space:

```sh
ffmpeg -c:v libvpx-vp9 -i vp9_bbb_256x144.mp4 -fps_mode passthrough \
  -f rawvideo -pix_fmt yuv420p ref.yuv
```

`crates/zvidlib-vp9-decoder/src/vp9_dec/tests.rs` compares the decoder's YUV output with the first and
`tests/av1_conformance.rs` and the browser fallback test in
`src/web_decoder.rs` the factory's RGBA output with the second. As above, FFmpeg
and libvpx are only the offline fixture generators and are not build, test, or
runtime dependencies.

The `av1_high444_*` and `av1_professional*` fixtures each hold six 256x144
frames of AV1 High profile (4:4:4) or Professional profile (4:2:2, and 12-bit
at every subsampling), coded to reach chroma-from-luma, chroma palette, intra
block copy and film grain with full-resolution and 4:2:2 chroma (issue #885):

| Fixture | Format | Tools it exists to reach |
| --- | --- | --- |
| `av1_high444_tools.mp4` | 8-bit 4:4:4 | filter intra, wedge and difference-weighted compound, quantizer matrices, chroma-from-luma |
| `av1_high444_film_grain.mp4` | 8-bit 4:4:4 | film grain |
| `av1_high444_10_tools.mp4` | 10-bit 4:4:4 | as `av1_high444_tools.mp4` |
| `av1_high444_10_palette_intrabc.mp4` | 10-bit 4:4:4 | luma and chroma palette, intra block copy |
| `av1_professional422_tools.mp4` | 8-bit 4:2:2 | as `av1_high444_tools.mp4` |
| `av1_professional422_palette_intrabc.mp4` | 8-bit 4:2:2 | luma and chroma palette, intra block copy |
| `av1_professional422_10_film_grain.mp4` | 10-bit 4:2:2 | film grain |
| `av1_professional420_12_tools.mp4` | 12-bit 4:2:0 | as `av1_high444_tools.mp4` |
| `av1_professional422_12.mp4` | 12-bit 4:2:2 | chroma-from-luma |
| `av1_professional444_12_film_grain.mp4` | 12-bit 4:4:4 | film grain (photon noise) |

They were generated offline with aomenc (libaom 3.15) and, for 12-bit 4:2:2
and 4:4:4, which aomenc refuses, rav1e (0.7):

```sh
B=../../../../examples/media/BigBuckBunny.mp4
for f in yuv444p yuv422p yuv444p10le yuv422p10le yuv420p12le yuv422p12le yuv444p12le; do
  ffmpeg -ss 10 -i $B -an -frames:v 6 -vf scale=256:144 -pix_fmt $f -strict -1 bbb_$f.y4m
  ffmpeg -f lavfi -i testsrc=size=256x144:rate=30 -frames:v 6 -pix_fmt $f -strict -1 screen_$f.y4m
done
A="--cpu-used=1 --end-usage=q --limit=6 --ivf"
T="--cq-level=40 --enable-filter-intra=1 --enable-masked-comp=1 --enable-interinter-wedge=1 \
  --enable-diff-wtd-comp=1 --enable-dist-wtd-comp=1 --enable-dual-filter=1 --enable-qm=1 \
  --qm-min=0 --qm-max=15"
G="--cq-level=40 --film-grain-test=1"
S="--cq-level=30 --tune-content=screen --enable-palette=1 --enable-intrabc=1"
aomenc $A --profile=1 --bit-depth=8 --i444 $T -o high444_tools.ivf bbb_yuv444p.y4m
aomenc $A --profile=1 --bit-depth=8 --i444 $G -o high444_film_grain.ivf bbb_yuv444p.y4m
aomenc $A --profile=1 --bit-depth=10 --input-bit-depth=10 --i444 $T \
  -o high444_10_tools.ivf bbb_yuv444p10le.y4m
aomenc $A --profile=1 --bit-depth=10 --input-bit-depth=10 --i444 $S \
  -o high444_10_palette_intrabc.ivf screen_yuv444p10le.y4m
aomenc $A --profile=2 --bit-depth=8 --i422 $T -o professional422_tools.ivf bbb_yuv422p.y4m
aomenc $A --profile=2 --bit-depth=8 --i422 $S \
  -o professional422_palette_intrabc.ivf screen_yuv422p.y4m
aomenc $A --profile=2 --bit-depth=10 --input-bit-depth=10 --i422 $G \
  -o professional422_10_film_grain.ivf bbb_yuv422p10le.y4m
aomenc $A --profile=2 --bit-depth=12 --input-bit-depth=12 $T \
  -o professional420_12_tools.ivf bbb_yuv420p12le.y4m
rav1e -q --limit 6 --speed 6 --quantizer 150 -o professional422_12.ivf bbb_yuv422p12le.y4m
rav1e -q --limit 6 --speed 6 --quantizer 150 --photon-noise 16 \
  -o professional444_12_film_grain.ivf bbb_yuv444p12le.y4m
for f in *.ivf; do ffmpeg -i $f -c copy -movflags +faststart av1_${f%.ivf}.mp4; done
```

Each fixture's `_<format>.sha256` (`_yuv444p`, `_yuv422p10le`, `_yuv420p12le`
and so on) holds, per presentation frame, the SHA-256 of libdav1d's raw output
for that frame in that FFmpeg layout: its Y, U and V samples, one byte each at
8 bits and 16-bit little-endian words otherwise, film grain applied:

```sh
dav1d -i professional422_12.ivf -o ref.yuv
```

`crates/zvidlib-av1-decoder/src/av1_dec/tests.rs` compares the decoder's
samples with them and checks each fixture reaches the tools it is listed
against. As above, FFmpeg, libaom, rav1e and dav1d are only the offline fixture
generators and oracle, and are not build, test, or runtime dependencies.
