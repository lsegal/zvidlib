#!/usr/bin/env python3
"""Writes the pure-Rust AC-3 decoder's FFmpeg reference windows.

`tools/ac3_reference/make_reference.py` writes the reference the
AudioToolbox backend's test uses, from FFmpeg's ordinary decode; this one
writes the crate's and `tests/software_ac3_decoder.rs`'s.

For each AC-3 fixture, in the order its test lists them, FFmpeg decodes the
whole stream, and three 512-frame windows of the decode are written as
interleaved little-endian f32: the first window, one starting at half the
length plus 333 frames, and the last full window.

FFmpeg decodes with consistent noise generation (`-cons_noisegen 1`), which
seeds each frame's dither from the frame's own bytes. zvidlib's decoder
seeds its dither the same way, so its output matches FFmpeg's to within
float rounding wherever a decode starts.

FFmpeg is only the offline reference here; it is not a build, test or runtime
dependency. Decode each fixture with FFmpeg into a scratch directory, then run
this from the repository root with that directory:

    mkdir -p /tmp/ac3_reference
    for fixture in crates/zvidlib-ac3-decoder/tests/fixtures/*.ac3; do
      ffmpeg -v error -cons_noisegen 1 -i "$fixture" -f f32le \\
        "/tmp/ac3_reference/$(basename "${fixture%.*}").f32"
    done
    for fixture in crates/zvidlib-container/tests/fixtures/dolby/ac3_*; do
      name=$(basename "${fixture%.*}")_${fixture##*.}
      ffmpeg -v error -cons_noisegen 1 -i "$fixture" -f f32le \\
        "/tmp/ac3_reference/$name.f32"
    done
    python3 tools/ac3_reference/make_software_reference.py /tmp/ac3_reference

FFmpeg trims the MP4 and Matroska fixtures from #806 as their containers
say, which is the presentation timeline zvidlib's `AudioSampleReader`
returns. The raw `.ac3` fixtures are not trimmed. The raw fixtures
themselves are FFmpeg's AC-3 encoder's output:

    D=crates/zvidlib-ac3-decoder/tests/fixtures
    ffmpeg -f lavfi -i "sine=frequency=1000:duration=0.2:sample_rate=32000" \\
      -c:a ac3 -b:a 64k $D/ac3_mono_32k.ac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.2:c=pink:r=48000:a=0.3:seed=7" \\
      -f lavfi -i "sine=frequency=440:duration=0.2:sample_rate=48000" \\
      -filter_complex "[0][1]amerge=inputs=2" \\
      -c:a ac3 -b:a 192k -channel_coupling 1 $D/ac3_stereo_coupled_48k.ac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.2:c=pink:r=44100:a=0.3:seed=9" \\
      -af "pan=FL+FR+LFE+BC|FL=c0|FR=-0.6*c0|LFE=0.8*c0|BC=0.3*c0" \\
      -c:a ac3 -b:a 192k $D/ac3_2_1_lfe_44k.ac3
    ffmpeg -f lavfi -i "anoisesrc=d=0.2:c=pink:r=48000:a=0.3:seed=11" \\
      -af "pan=5.1(side)|FL=c0|FR=0.5*c0|FC=0.3*c0|LFE=0.8*c0|SL=0.2*c0|SR=-0.4*c0" \\
      -c:a ac3 -b:a 384k $D/ac3_5_1_48k.ac3
"""

import os
import struct
import sys

# (output, [(fixture, channels)]), each fixture list in its test's order.
GROUPS = [
    (
        "crates/zvidlib-ac3-decoder/tests/fixtures/ac3_reference.bin",
        [
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_mono_32k.ac3", 1),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_stereo_coupled_48k.ac3", 2),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_2_1_lfe_44k.ac3", 4),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_5_1_48k.ac3", 6),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_stereo_blksw_48k.ac3", 2),
            ("crates/zvidlib-ac3-decoder/tests/fixtures/ac3_dual_mono_44k.ac3", 2),
        ],
    ),
    (
        "tests/fixtures/codec/ac3_software_reference.bin",
        [
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mp4", 2),
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_stereo_48k.mkv", 2),
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mp4", 6),
            ("crates/zvidlib-container/tests/fixtures/dolby/ac3_5.1_44k.mkv", 6),
        ],
    ),
]
WINDOW = 512


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: make_software_reference.py DECODED_DIRECTORY")
    for output, fixtures in GROUPS:
        out = bytearray()
        for path, channels in fixtures:
            stem, extension = os.path.splitext(os.path.basename(path))
            name = stem if extension == ".ac3" else f"{stem}_{extension[1:]}"
            pcm = open(os.path.join(sys.argv[1], name + ".f32"), "rb").read()
            samples = struct.unpack(f"<{len(pcm) // 4}f", pcm)
            length = len(samples) // channels
            for start in (0, length // 2 + 333, length - WINDOW):
                window = samples[start * channels : (start + WINDOW) * channels]
                out += struct.pack(f"<{len(window)}f", *window)
            print(f"{path}: length {length}")
        open(output, "wb").write(out)


if __name__ == "__main__":
    main()
