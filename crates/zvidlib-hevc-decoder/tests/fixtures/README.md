# `zvidlib-hevc-decoder` test fixtures

The fixtures this crate's tests and benchmarks read; other crates that read them reach them here.

FFmpeg is only the offline fixture oracle. It is not a build, test, or runtime
dependency, and zvidlib's native codec implementations may not call or link it.

`big_buck_bunny_hevc_rgba.sha256` contains canonical `FrameDigest` values for
all 768 presentation frames in the repository's existing
`examples/media/BigBuckBunny.mp4` HEVC Main sample (1920x1080, 32 seconds).
The reference RGBA frames were decoded with FFmpeg 6.0 (forcing the BT.601
matrix regardless of resolution, matching the fixed BT.601 coefficients
`picture_to_rgba` in `crates/zvidlib-hevc-decoder/src/lib.rs` always uses), then fingerprinted with
the dimensions, RGBA8 format, limited color range, plane count, and active
pixels defined by `FrameDigest::from_frame`.

`bbb_hevc_512x288_gop768.mp4` and `bbb_hevc_512x288_gop32.mp4` are the paired
random-access-cadence tracks the `exact_seek` benchmark target measures over.
Both are the same 768 frames of the bundled `examples/media/BigBuckBunny.mp4`
sample re-encoded at 512x288 with the same encoder, preset and quality; the
*only* difference between them is `keyint`, so the first carries one
random-access point and the second twenty-four. That is what makes the gap
between them attributable to the cadence rather than to resolution, bitrate or
content, which the bundled sample alone cannot do: it codes its 768 frames as a
single group of pictures and can therefore only ever describe the worst case.
They were generated offline with

```sh
for g in 768 32; do
  ffmpeg -i ../../../../examples/media/BigBuckBunny.mp4 -an -vf scale=512:288 \
    -c:v libx265 -preset medium -crf 32 \
    -x265-params "keyint=$g:min-keyint=$g:scenecut=0" \
    -tag:v hvc1 -movflags +faststart "bbb_hevc_512x288_gop${g}.mp4"
done
```

`scenecut=0` is what makes the cadence exact rather than approximate: without
it x265 inserts extra key frames wherever the content changes, and the
`keyint=768` track would not have had one random-access point. As above, FFmpeg
is only the offline fixture generator and is not a build, test, or runtime
dependency. 512x288 keeps the pair under a megabyte together; the absolute
per-frame decode cost at that size is smaller than the bundled 1080p sample's,
but the ratio between the two arms - which is what the cadence question is
about - is not affected by it.

`bbb_hevc_512x288_gop32_rgba.sha256` carries the canonical `FrameDigest` of
each of the 768 presentation frames of `bbb_hevc_512x288_gop32.mp4`, in the
same format as `big_buck_bunny_hevc_rgba.sha256`. x265 codes that track as
open groups of pictures: each CRA picture after the first is followed in decode
order by RASL pictures that are presented before it and reference pictures from
the group before it, which is what the issue #506 regression test in
`crates/zvidlib-hevc-decoder/src/lib.rs` needs. The reference frames were decoded with FFmpeg 6.0 and
converted with the same BT.601 matrix:

```sh
ffmpeg -i bbb_hevc_512x288_gop32.mp4   -vf "scale=in_color_matrix=bt601:in_range=tv" -pix_fmt rgba -f rawvideo   bbb_hevc_512x288_gop32.rgba
```

then fingerprinted 512x288x4 bytes at a time with `FrameDigest::from_frame`
over a limited-range `Rgba8` frame. The same command reproduces the first
frames of `big_buck_bunny_hevc_rgba.sha256` from the bundled sample.

`bbb_hevc_main10_128x72.mp4` is a 12-frame HEVC Main 10 (`yuv420p10le`) track
cut from the bundled `examples/media/BigBuckBunny.mp4` sample, with one
random-access point and B-frames, for the Main 10 software decode (issue #508).
It was generated offline with

```sh
ffmpeg -ss 10 -i ../../../../examples/media/BigBuckBunny.mp4 -an -frames:v 12   -vf scale=128:72 -pix_fmt yuv420p10le -c:v libx265 -profile:v main10   -preset medium -crf 30   -x265-params "keyint=12:min-keyint=12:scenecut=0:bframes=3"   -tag:v hvc1 -movflags +faststart bbb_hevc_main10_128x72.mp4
```

`bbb_hevc_main10_128x72_yuv420p10le.sha256` is the SHA-256 of each
presentation frame of FFmpeg 6.0's own decode of that track
(`ffmpeg -i bbb_hevc_main10_128x72.mp4 -f rawvideo -pix_fmt yuv420p10le`),
the planar little-endian 16-bit layout `Picture::to_planar_le16` produces. It
is the independent reference: the decoder's 10-bit samples must equal
FFmpeg's before any color conversion, and so must the factory's `Yuv420p10` output frames (issue #756).

`bbb_hevc_main10_128x72_rgba.sha256` carries one canonical `FrameDigest` per
presentation frame of the same track's `Rgba8` output. FFmpeg's scaler has no
10-bit path that reproduces the fixed-point BT.601 matrix `picture_to_rgba`
uses (its 8-bit fast path is the one the Main fixture above matches), so these
digests were computed by applying that matrix, as documented in
`crates/zvidlib-color/src/color_convert.rs`, to FFmpeg's `yuv420p10le` decode in a separate
Python script, with each 10-bit sample shifted up by one bit to the matrix's
11-bit scale. As above, FFmpeg is only the offline fixture generator and is not
a build, test, or runtime dependency.

`bbb_hevc_main_128x72.mp4` is 24 frames of the bundled sample as HEVC Main with
B-frames and a key frame every 12 frames, and `bbb_hevc_main_128x72.mkv` and
`bbb_hevc_main10_128x72.mkv` are FFmpeg's Matroska remuxes of it and of
`bbb_hevc_main10_128x72.mp4`, which `matroska_hevc.rs` decodes against the MP4s
(issue #773). They were generated offline with

```sh
ffmpeg -i ../../../../examples/media/BigBuckBunny.mp4 -an -frames:v 24 \
  -vf scale=128:72 -c:v libx265 -preset medium -crf 28 \
  -x265-params "keyint=12:min-keyint=12:scenecut=0:bframes=3" \
  -tag:v hvc1 bbb_hevc_main_128x72.mp4
for f in bbb_hevc_main_128x72 bbb_hevc_main10_128x72; do
  ffmpeg -i "$f.mp4" -c copy "$f.mkv"
done
```

`bbb_hevc_main422_10_128x72.mp4`, `bbb_hevc_main444_128x72.mp4`,
`bbb_hevc_main444_12_128x72.mp4` and `bbb_hevc_monochrome_128x72.mp4` are HEVC
Range Extensions tracks (issue #887): 36 frames of 10-bit 4:2:2, the
camera-style Long-GOP case with B-frames and a key frame every 12 frames, and
12 frames each of 8-bit 4:4:4, 12-bit 4:4:4 and 8-bit monochrome. Their `hvcC`
records carry `general_profile_idc` 4. They were generated offline with

```sh
gen() {
  ffmpeg -ss 10 -i ../../../../examples/media/BigBuckBunny.mp4 -an -frames:v "$3" \
    -vf scale=128:72 -pix_fmt "$1" -c:v libx265 -preset medium -crf 30 \
    -x265-params "keyint=12:min-keyint=12:scenecut=0:bframes=3" \
    -tag:v hvc1 -movflags +faststart "$2.mp4"
}
gen yuv422p10le bbb_hevc_main422_10_128x72 36
gen yuv444p bbb_hevc_main444_128x72 12
gen yuv444p12le bbb_hevc_main444_12_128x72 12
gen gray bbb_hevc_monochrome_128x72 12
```

Each `<name>_<pix_fmt>.sha256` (`yuv422p10le`, `yuv444p`, `yuv444p12le`,
`gray`) is the SHA-256 of each presentation frame of FFmpeg 9.1's own decode of
that track (`ffmpeg -i <name>.mp4 -f rawvideo -pix_fmt <pix_fmt>`), the planar
layout `Picture::to_planar_u8` and `Picture::to_planar_le16` produce. Each
`<name>_rgba.sha256` carries the canonical `FrameDigest` of each frame's
`Rgba8` output, computed like the Main 10 digests above: the matrix
documented in `crates/zvidlib-color/src/color_convert.rs` applied to
FFmpeg's decode in a separate Python script, with each sample brought to the
matrix's 11-bit scale (shifted up from 8 or 10 bits, rounded to nearest from 12),
subsampled chroma repeated over the luma samples it covers, and monochrome
converted with neutral chroma.

Beyond these fixtures, the engine was checked against the ITU-T HEVC RExt
conformance bitstreams (`draft_conformance/RExt` on the ITU-T site, including
the cross-component prediction, RDPCM, extended precision, persistent Rice
adaptation, transform-skip context and CABAC bypass alignment streams): each
decodes to the MD5 its package gives for HM's reconstruction. Those streams
are not vendored here.

`LTRPSPS_A_Qualcomm_1_first128.bit`, `RPLM_A_qualcomm_4_first16.bit` and
`RPS_E_qualcomm_5_first48.bit` are the first 128, 16 and 48 coded pictures of
the ITU-T HEVC_v1 conformance bitstreams of those names
(`draft_conformance/HEVC_v1` on the ITU-T site, as listed by Fluster's
JCT-VC-HEVC_V1 suite), cut at an access-unit boundary so each prefix is a
complete stream of its own. They exercise long-term reference pictures signaled
in the SPS and in the slice header, reference picture list modification, and
temporal motion-vector prediction across long-term references (#929). Each
`<name>_yuv420p.sha256` lists the SHA-256 of every output frame, in output
order, of FFmpeg 9.1's 8-bit `yuv420p` decode of that prefix. On the complete
streams FFmpeg's output matches the conformance package's MD5.

Three HEVC_v1 conformance bitstreams are vendored, because the decoder failed
on them outright (issue #931) and the reference-picture paths they exercise
have no encoder in this repository that can produce them:
`jctvc_RAP_B_Bossen_2.bit` (a CRA picture with leading pictures after an
end-of-sequence NAL unit), `jctvc_RPLM_B_qualcomm_4.bit` (reference picture
list modification differing between the slices of a picture) and
`jctvc_RPS_D_ericsson_6.bit` (long-term reference pictures). Each is the `.bit`
file of the matching package in `draft_conformance/HEVC_v1` on the ITU-T site,
unchanged. `jctvc_SLICES_A_Rovi_3.bin` (issue #930: pictures whose slices
cycle through B, P and I) is the `.bin` file of its package, also unchanged.
Each `jctvc_<name>_yuv.sha256` lists, one line per output frame in
output order, the SHA-256 of that frame's cropped 8-bit 4:2:0 samples as
FFmpeg decodes it (`ffmpeg -i <name>.bit -f rawvideo -pix_fmt yuv420p`); the
concatenation of those frames has the MD5 the conformance package gives.
`tests/jctvc_conformance.rs` reads them.

Two more are vendored for issue #928, cut to their first coded pictures to
keep them small: `jctvc_DELTAQP_A_BRCM_4.bit` is the first two coded pictures
(an I picture and a P picture whose slices signal different
`five_minus_max_num_merge_cand`) and `jctvc_DELTAQP_B_SONY_3.bit` the first
(slices with their own `slice_cb_qp_offset` / `slice_cr_qp_offset`) of the
matching `draft_conformance/HEVC_v1` packages, each cut at the NAL unit that
starts the next picture and otherwise unchanged. Their `_yuv.sha256` lists come
from FFmpeg's decode of the cut stream the same way. Each frame there equals
the reference output frame with the same picture order count (DELTAQP_A's
two frames are frames 0 and 3 of the full stream).

`bbb_hevc_mixed_slice_types_128x64.265` is an Annex B stream of four 128x64
pictures, two slices each (one 32x32 CTB row per slice), whose second and
third pictures mix slice types (#930): the second codes a P slice over an I
slice, the third an I slice over a P slice, and the I slices are coded at a
different QP than the P slices. No encoder writes that, so it is spliced from
two x265 4.3 encodes of four frames of `examples/media/BigBuckBunny.mp4` by
`tools/hevc_mixed_slices/splice.py`, which gives the I slices of the all-intra
encode the NAL unit type, POC and reference picture set of the P-frame encode:

```sh
ffmpeg -ss 10 -i ../../../../examples/media/BigBuckBunny.mp4 -vf scale=128:64 \
  -frames:v 4 -pix_fmt yuv420p -f rawvideo src.yuv
opts="--input-res 128x64 --fps 24 --ctu 32 --slices 2 --wpp --no-sao \
  --aq-mode 0 --no-weightp --no-weightb --bframes 0 --ref 1 --no-temporal-mvp \
  --no-info --scenecut 0 --no-open-gop --rc-lookahead 0 --no-signhide --no-amp \
  --no-rect --tu-intra-depth 1 --tu-inter-depth 1 --max-tu-size 32 \
  --no-strong-intra-smoothing --no-cutree --frame-threads 1"
x265 $opts --qp 30 --keyint 100 --min-keyint 100 --input src.yuv -o p.265
x265 $opts --qp 22 --keyint 1 --input src.yuv -o i.265
python3 ../../../../tools/hevc_mixed_slices/splice.py p.265 i.265 \
  bbb_hevc_mixed_slice_types_128x64.265
```

`bbb_hevc_mixed_slice_types_128x64_yuv420p.sha256` is the SHA-256 of each
frame of FFmpeg's decode of it (`ffmpeg -i <name>.265 -f rawvideo -pix_fmt
yuv420p`).
