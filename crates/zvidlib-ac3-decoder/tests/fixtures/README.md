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

## E-AC-3 fixtures

The `eac3_*` fixtures and `eac3_reference.bin` are from #883.
`tools/ac3_reference/make_software_reference.py` records FFmpeg's reference
windows of them and lists the commands for the two FFmpeg's E-AC-3 encoder
wrote, `eac3_stereo_48k.eac3` and `eac3_5_1_48k.eac3`, and for
`eac3_7_1_48k.{mp4,mkv}`, which put `eac3_7_1_48k.eac3` in an `ec-3` sample
entry and an `A_EAC3` track.

FFmpeg's encoder writes none of the rest of E-AC-3's syntax, so the others
come from the crate's test-only stream writer, `src/eac3_writer.rs`: frames
of random exponents and mantissas, valid in every field, whose bit
allocation runs through the decoder's own. Regenerate them with

```sh
ZVIDLIB_EAC3_FIXTURES=crates/zvidlib-ac3-decoder/tests/fixtures \
  cargo test -p zvidlib-ac3-decoder --lib write_eac3_fixtures -- --ignored
```

and the crate's unit tests check that the committed files are what the
writer writes. They hold no audio from anywhere.

The writer steers around two FFmpeg 9.1 decoder bugs, so that FFmpeg's
decode stays a valid reference:

- FFmpeg starts out as if its overlap buffers held a downmix, so the first
  block in which channels switch transform lengths differently copies or
  clears some channels' overlap. The writer makes that the stream's first
  block, whose overlap is all zero.
- FFmpeg's hebap 4 vector table lacks the first row of ETSI TS 102 366
  Table E.3.4, so it decodes vector `i` as the standard's `i + 1`. The writer
  draws an AHT frame again when it would allocate hebap 4; the unit tests
  hold the decoder's hebap 4 vectors to the standard's table.

FFmpeg also misplaces the side channels of a 5.1 program whose dependent
substream codes only the back pair (Lrs/Rrs) and cannot decode enhanced
coupling at all, so the 7.1 fixture's dependent substream codes Ls, Rs, Lrs
and Rrs, the layout of the standard's own example, and the unit tests check
enhanced coupling and channel placement without FFmpeg.
