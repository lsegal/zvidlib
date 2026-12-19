# `zvidlib-h264-decoder` test fixtures

FFmpeg is only the offline fixture oracle. It is not a build, test, or runtime
dependency, and zvidlib's codec implementations may not call or link it.

`bbb_h264_high_256x140.mp4` is a 48-frame H.264 High-profile (8-bit 4:2:0)
track cut from the bundled `examples/media/BigBuckBunny.mp4` sample: two
24-frame groups of pictures, up to three B-frames with B-pyramid, and four
reference frames, so decode order differs from presentation order. 140 rows is
not a whole number of macroblocks, so the coded picture is 256x144 and the SPS
crops it, which every backend has to honor. It was generated with FFmpeg 9.1
and libx264:

```sh
ffmpeg -ss 10 -i ../../../../examples/media/BigBuckBunny.mp4 -an -frames:v 48 \
  -vf scale=256:140 -pix_fmt yuv420p -c:v libx264 -profile:v high \
  -preset medium -crf 30 \
  -x264-params "keyint=24:min-keyint=24:scenecut=0:bframes=3:b-pyramid=normal:ref=4" \
  -movflags +faststart bbb_h264_high_256x140.mp4
```

`bbb_h264_high_256x140_rgba.sha256` carries one canonical `FrameDigest` per
presentation frame of that track's `Rgba8` output. H.264 decoding is exact, so
the reference is FFmpeg's own decode,

```sh
ffmpeg -i bbb_h264_high_256x140.mp4 -f rawvideo -pix_fmt yuv420p bbb_h264_high_256x140.yuv
```

converted to RGBA with the fixed BT.601 limited-range integer conversion the
hardware backends use (`decoded_frame` in
`crates/zvidlib-hardware/src/videotoolbox.rs`: each chroma sample covers its
2x2 block of luma samples, with no interpolation), then fingerprinted 256x140x4
bytes at a time with `FrameDigest::from_frame` over a limited-range `Rgba8`
frame. FFmpeg's own `-pix_fmt rgba` scaler interpolates chroma, so it does not
reproduce these digests.

`interlaced_h264_high_176x144.mp4` is a 24-frame interlaced H.264 High-profile
track: MBAFF frames, top field first, in two 12-frame groups of pictures with
B-frames and spatial direct prediction, for the pure-Rust decoder's interlaced
path. `interlaced_h264_high_176x144_rgba.sha256` lists the digest of each frame
as FFmpeg decodes it, converted to RGBA with zvidlib's BT.601 conversion. It was
generated with FFmpeg 9.1 and libx264:

```sh
ffmpeg -f lavfi -i "testsrc2=size=176x144:rate=25,format=yuv420p" -frames:v 24 \
  -c:v libx264 -profile:v high -flags +ildct+ilme \
  -x264-params "tff=1:keyint=12:min-keyint=12:scenecut=0:bframes=2:direct=spatial:ref=3:qp=24" \
  -movflags +faststart interlaced_h264_high_176x144.mp4
```

`bbb_h264_high422_256x140.mp4` is the same 48-frame cut encoded in the High
4:2:2 profile (8-bit 4:2:2, CABAC, B-frames with B-pyramid), for the pure-Rust
decoder's 4:2:2 path:

```sh
ffmpeg -ss 10 -i ../../../../examples/media/BigBuckBunny.mp4 -an -frames:v 48 \
  -vf scale=256:140 -pix_fmt yuv422p -c:v libx264 -profile:v high422 \
  -preset medium -crf 30 \
  -x264-params "keyint=24:min-keyint=24:scenecut=0:bframes=3:b-pyramid=normal:ref=4" \
  -movflags +faststart bbb_h264_high422_256x140.mp4
```

`bbb_h264_high422_256x140_rgba.sha256` lists the digest of each frame of
FFmpeg's `-pix_fmt yuv422p` decode, converted to RGBA with the same BT.601
conversion, each chroma sample covering its 2x1 pair of luma samples.
