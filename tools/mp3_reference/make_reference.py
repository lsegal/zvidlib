#!/usr/bin/env python3
"""Writes tests/fixtures/codec/mp3_reference.bin from FFmpeg's decode.

For each MPEG audio fixture, in the order tests/native_mp3_decoder.rs lists
them, FFmpeg decodes the whole track and trims it as the container says: the
MP4 edit list, or the Matroska CodecDelay and the last block's
DiscardPadding. That is the presentation timeline zvidlib's
`AudioSampleReader` returns, so three 512-frame windows of it are written as
interleaved little-endian f32: the first window, one starting at half the
presentation length plus 333 frames, and the last full window.

FFmpeg is only the offline reference here; it is not a build, test or runtime
dependency. Decode each fixture with FFmpeg into a scratch directory, then run
this from the repository root with that directory:

    mkdir -p /tmp/mp3_reference
    for fixture in tests/fixtures/codec/mp3_*.[!b]*; do
      ffmpeg -v error -i "$fixture" -f f32le \\
        "/tmp/mp3_reference/$(basename "${fixture%.*}").f32"
    done
    for fixture in tests/fixtures/codec/mp2_*.*; do
      ffmpeg -v error -c:a mp2float -i "$fixture" -f f32le \\
        "/tmp/mp3_reference/$(basename "${fixture%.*}").f32"
    done

    python3 tools/mp3_reference/make_reference.py /tmp/mp3_reference

The Layer II fixtures are decoded with FFmpeg's floating-point `mp2float`
decoder. FFmpeg reads a Matroska `A_MPEG/L2` track with its fixed-point `mp2`
decoder by default, which differs from a floating-point decode by about
70 dB; an MP4 `mp4a` track with object type 0x6B already takes the floating
point path, and decodes identically either way.
"""

import os
import struct
import sys

# (fixture, channels), in the test's order.
FIXTURES = [
    ("tests/fixtures/codec/mp3_stereo_44k.mp4", 2),
    ("tests/fixtures/codec/mp3_mono_22k.mkv", 1),
    ("tests/fixtures/codec/mp3_vbr_48k.mov", 2),
    ("tests/fixtures/codec/mp2_stereo_48k.mp4", 2),
    ("tests/fixtures/codec/mp2_stereo_44k.mkv", 2),
    ("tests/fixtures/codec/mp2_mono_24k.mkv", 1),
]
OUTPUT = "tests/fixtures/codec/mp3_reference.bin"
WINDOW = 512


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: make_reference.py DECODED_DIRECTORY")
    out = bytearray()
    for path, channels in FIXTURES:
        name = os.path.splitext(os.path.basename(path))[0]
        pcm = open(os.path.join(sys.argv[1], name + ".f32"), "rb").read()
        samples = struct.unpack(f"<{len(pcm) // 4}f", pcm)
        length = len(samples) // channels
        for start in (0, length // 2 + 333, length - WINDOW):
            window = samples[start * channels : (start + WINDOW) * channels]
            out += struct.pack(f"<{len(window)}f", *window)
        print(f"{path}: presentation length {length}")
    open(OUTPUT, "wb").write(out)


if __name__ == "__main__":
    main()
