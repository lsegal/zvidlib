#!/usr/bin/env python3
"""Writes tests/fixtures/codec/ac3_reference.bin from FFmpeg's decode.

For each AC-3 and E-AC-3 fixture, in the order tests/native_ac3_decoder.rs
lists them, FFmpeg decodes the presentation (an MP4's edit list applied) into
interleaved little-endian f32 in its own channel order, which is WAVE order.
Three 256-frame windows of it are written: one starting at frame 512, one at
half the presentation length plus 333 frames, and the last full window.

FFmpeg is only the offline reference here; it is not a build, test or runtime
dependency. Decode each fixture with FFmpeg into a scratch directory, then run
this from the repository root with that directory:

    mkdir -p /tmp/ac3
    for fixture in crates/zvidlib-container/tests/fixtures/dolby/*; do
      ffmpeg -v error -i "$fixture" -f f32le \
        "/tmp/ac3/$(basename "$fixture" | tr . _).f32"
    done
    python3 tools/ac3_reference/make_reference.py /tmp/ac3
"""

import os
import struct
import sys

DIRECTORY = "crates/zvidlib-container/tests/fixtures/dolby"
# (file name, channels), as tests/native_ac3_decoder.rs lists them.
FIXTURES = [
    ("ac3_stereo_48k.mp4", 2),
    ("ac3_stereo_48k.mkv", 2),
    ("ac3_5.1_44k.mp4", 6),
    ("ac3_5.1_44k.mkv", 6),
    ("eac3_5.1_48k.mp4", 6),
    ("eac3_5.1_48k.mkv", 6),
]
OUTPUT = "tests/fixtures/codec/ac3_reference.bin"
WINDOW = 256


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: make_reference.py DECODED_DIRECTORY")
    out = bytearray()
    for name, channels in FIXTURES:
        decoded = os.path.join(sys.argv[1], name.replace(".", "_") + ".f32")
        pcm = open(decoded, "rb").read()
        length = len(pcm) // (4 * channels)
        for start in (512, length // 2 + 333, length - WINDOW):
            first = start * channels * 4
            out += pcm[first : first + WINDOW * channels * 4]
        print(f"{name}: presentation length {length}")
    open(OUTPUT, "wb").write(out)


if __name__ == "__main__":
    main()
