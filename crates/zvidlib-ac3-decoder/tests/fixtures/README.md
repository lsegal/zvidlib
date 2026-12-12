# AC-3 decoder fixtures

The raw `.ac3` streams and `ac3_reference.bin` are made, and their FFmpeg
reference windows recorded, by `tools/ac3_reference/make_software_reference.py`; its
docstring lists the commands.

All of them encode synthetic signals from FFmpeg's `lavfi` sources made for
this repository; none holds third-party audio. Four come from FFmpeg's AC-3
encoder. `ac3_stereo_blksw_48k.ac3` (stereo whose transients switch blocks to
the 256-point transform) and `ac3_dual_mono_44k.ac3` (1+1 with a different
`dynrng2` gain for the second program) come from Aften 0.0.8, an LGPL-2.1
encoder, patched by `tools/ac3_reference/aften-dual-mono-dynrng2.patch`, since
FFmpeg's encoder produces neither (#822). The encoders' licenses do not
extend to their output.

`ac3_vp9_48k.{mp4,mkv}` are half a second of 64x64 lossless VP9 at 10 fps
beside a 440 Hz AC-3 tone at 48 kHz in stereo, for `OnDemandPlayer`, which
needs a video track. They were generated with

```sh
for ext in mp4 mkv; do
  ffmpeg -f lavfi -i "testsrc=size=64x64:rate=10:duration=0.5" \
    -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.5" \
    -filter_complex "[1]aformat=channel_layouts=stereo[a]" -map 0:v -map "[a]" \
    -c:v libvpx-vp9 -lossless 1 -pix_fmt yuv420p -c:a ac3 -b:a 96k \
    ac3_vp9_48k.$ext
done
```
