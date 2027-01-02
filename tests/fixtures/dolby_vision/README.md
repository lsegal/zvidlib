# Dolby Vision fixtures

Written by `tools/dolby_vision_fixtures/make_fixtures.py` (#976) and read by
`tests/dolby_vision.rs`. Each is a two-frame 64x64 video of FFmpeg's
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

## License

Every file here is generated: the picture is FFmpeg's synthetic `testsrc2`
source, and the container and configuration bytes are written by the script
above. No third-party media or Dolby reference material is included, and the
files are covered by the repository's MIT license. FFmpeg, libx265 and
libsvtav1 are only the offline tools that produced them, not build, test or
runtime dependencies.
