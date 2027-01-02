# Dolby Vision fixtures

`tests/dolby_vision.rs` and the resource-bound matrix's Dolby Vision rows
read the two RPU fixtures, and `tests/dolby_vision_detection.rs` the
signaling fixtures [below](#signaling-fixtures-976). Each RPU fixture is four 128x72 frames of 10-bit 4:2:0 video
carrying one Dolby Vision RPU per frame, written by FFmpeg's own Dolby
Vision RPU writer, so zvidlib's parser is checked against another
implementation's output rather than only against its own writer.

- `dv_p81_hevc.mp4`: HEVC, Dolby Vision profile 8.1 (`dvvC`), RPUs in NAL
  units of type 62. Encoded by libx265 through FFmpeg.
- `dv_p10_av1.mp4`: AV1, Dolby Vision profile 10 (`dvvC`), RPUs in ITU-T
  T.35 metadata OBUs. Encoded by SVT-AV1 through FFmpeg.

Frame N's RPU carries L1 = (10 + N, 2081 + N, 1229 + N), one L2 trim for
target 2851 with trim slope 2048 + N and `ms_weight` -1, L5 = (0, 0, 140,
140), L6 = (1000, 1, 1000, 400), and, in its content mapping version 4.0
payload, one L8 trim for target display 1 with trim slope 2048 + N. FFmpeg
parsed those values from the source stream below and wrote RPUs of its own
for the new encodes.

FFmpeg's encoders write RPUs only for an input that already has them, so the
source stream is made first: `tools/dolby_vision_fixtures/inject_rpus.py`
writes the RPUs above from the public RPU syntax and adds them to an x265
encode, and `tools/dolby_vision_fixtures/add_dvcc.py` gives its MP4 the
`dvcC` box FFmpeg needs to treat it as Dolby Vision. Generated offline with
FFmpeg 9.1, libx265 and SVT-AV1 4.3:

```sh
ffmpeg -f lavfi -i testsrc2=size=128x72:rate=24 -frames:v 4 \
  -pix_fmt yuv420p10le -c:v libx265 \
  -x265-params log-level=error:bframes=0:keyint=4 -f hevc base.hevc
python3 tools/dolby_vision_fixtures/inject_rpus.py base.hevc dv.hevc
ffmpeg -i dv.hevc -c copy -tag:v hvc1 dv_nodvcc.mp4
python3 tools/dolby_vision_fixtures/add_dvcc.py dv_nodvcc.mp4 dv.mp4

COLOR="-vf setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv \
  -color_primaries bt2020 -color_trc smpte2084 -colorspace bt2020nc -color_range tv \
  -pix_fmt yuv420p10le"
ffmpeg -i dv.mp4 $COLOR -c:v libx265 -dolbyvision 1 \
  -x265-params 'log-level=error:bframes=0:keyint=4:vbv-maxrate=2000:vbv-bufsize=2000:hrd=1:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400' \
  -strict unofficial dv_p81_hevc.mp4
ffmpeg -i dv.mp4 $COLOR -c:v libsvtav1 -dolbyvision 1 -svtav1-params keyint=4 \
  -strict unofficial dv_p10_av1.mp4
```

FFmpeg is only the offline fixture generator and is not a build, test, or
runtime dependency.

## Signaling fixtures (#976)

Written by `tools/dolby_vision_fixtures/make_fixtures.py` (#976) and read by
`tests/dolby_vision_detection.rs`. Each is a two-frame 64x64 video of FFmpeg's
`testsrc2` pattern, encoded by FFmpeg with libx265 (HEVC Main 10) or
libsvtav1 (AV1 Main, 10-bit). The script renames the MP4 sample entry and
appends a Dolby Vision configuration record written from the public
"Dolby Vision streams within the ISO base media file format" layout, and
FFmpeg remuxes each MP4 to Matroska, where the record becomes a
`BlockAdditionMapping`.

| Fixture | Sample entry | Box | Profile | Level | RPU / EL / BL | Compatibility ID |
| --- | --- | --- | --- | --- | --- | --- |
| `dv_p5_dvh1` | `dvh1` | `dvcC` | 5 | 1 | 1 / 0 / 1 | 0 |
| `dv_p7_dvhe` | `dvhe` | `dvcC` | 7 | 2 | 1 / 1 / 1 | 6 |
| `dv_p8_1_hvc1` | `hvc1` | `dvvC` | 8.1 | 3 | 1 / 0 / 1 | 1 |
| `dv_p8_4_dvh1` | `dvh1` | `dvvC` | 8.4 | 4 | 1 / 0 / 1 | 4 |
| `dv_p10_dav1` | `dav1` | `dvvC` | 10 | 5 | 1 / 0 / 1 | 0 |
| `dv_p10_1_av01` | `av01` | `dvvC` | 10.1 | 6 | 1 / 0 / 1 | 1 |

They are signaling fixtures only. Their frames carry no RPU NAL units or
metadata OBUs and no enhancement layer, and profile 5's pixels are ordinary
BT.2020 YCbCr rather than IPTPQc2. A later fixture that needs real RPUs has
to add them.

### License

Every signaling fixture is generated: the picture is FFmpeg's synthetic `testsrc2`
source, and the container and configuration bytes are written by the script
above. No third-party media or Dolby reference material is included, and the
files are covered by the repository's MIT license. FFmpeg, libx265 and
libsvtav1 are only the offline tools that produced them, not build, test or
runtime dependencies.
