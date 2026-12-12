#!/usr/bin/env python3
"""Writes tests/fixtures/codec/ac3_reference.bin from FFmpeg's decode.

For each AC-3 and E-AC-3 fixture, in the order tests/native_ac3_decoder.rs
lists them, FFmpeg decodes the whole track and trims it as the container
says: the MP4 edit list, or the Matroska CodecDelay. That is the presentation
timeline zvidlib's `AudioSampleReader` returns, so three 512-frame windows of
it are written as interleaved little-endian f32: the first window, one
starting at half the presentation length plus 333 frames, and the last full
window.

FFmpeg is only the offline reference here; it is not a build, test or runtime
dependency. Decode each fixture with FFmpeg into a scratch directory, then run
this from the repository root with that directory:

    mkdir -p /tmp/ac3_reference
    for fixture in crates/zvidlib-container/tests/fixtures/dolby/*; do
      name=$(basename "$fixture")
      ffmpeg -v error -i "$fixture" -f f32le \\
        "/tmp/ac3_reference/${name%.*}_${name##*.}.f32"
    done
    python3 tools/ac3_reference/make_reference.py /tmp/ac3_reference
"""

import os
import struct
import sys

DOLBY = "crates/zvidlib-container/tests/fixtures/dolby/"
# (fixture, channels), in the test's order.
FIXTURES = [
    ("ac3_stereo_48k.mp4", 2),
    ("ac3_stereo_48k.mkv", 2),
    ("ac3_5.1_44k.mp4", 6),
    ("ac3_5.1_44k.mkv", 6),
    ("eac3_5.1_48k.mp4", 6),
    ("eac3_5.1_48k.mkv", 6),
]
OUTPUT = "tests/fixtures/codec/ac3_reference.bin"
WINDOW = 512


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: make_reference.py DECODED_DIRECTORY")
    out = bytearray()
    for name, channels in FIXTURES:
        stem, extension = os.path.splitext(name)
        decoded = os.path.join(sys.argv[1], f"{stem}_{extension[1:]}.f32")
        pcm = open(decoded, "rb").read()
        samples = struct.unpack(f"<{len(pcm) // 4}f", pcm)
        length = len(samples) // channels
        for start in (0, length // 2 + 333, length - WINDOW):
            window = samples[start * channels : (start + WINDOW) * channels]
            out += struct.pack(f"<{len(window)}f", *window)
        print(f"{DOLBY}{name}: presentation length {length}")
    open(OUTPUT, "wb").write(out)


if __name__ == "__main__":
    main()
