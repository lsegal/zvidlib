#!/usr/bin/env python3
"""Writes tests/fixtures/codec/aac_he_reference.bin from FFmpeg's decode.

For each HE-AAC fixture, in the order tests/native_he_aac_decoder.rs lists
them, FFmpeg decodes every access unit with no trimming at all (no edit list,
no priming skip), which puts access unit `i` at decoded frames
[2048 i, 2048 (i + 1)), the timeline zvidlib's `AacSampleReader` indexes. The
track's edit list then maps the presentation timeline onto it, and three
1024-frame windows of the presentation are written as interleaved
little-endian f32: one starting at frame 2048, past the decoder's start-up
silence, one starting at half the presentation length plus 333 frames, and the
last full window.

FFmpeg is only the offline reference here; it is not a build, test or runtime
dependency. Run from the repository root:

    python3 tools/aac_he_reference/make_reference.py
"""

import struct
import subprocess
import sys

FIXTURES = [
    "tests/fixtures/codec/aac_he_v1_stereo_44k.m4a",
    "tests/fixtures/codec/aac_he_v2_44k.m4a",
    "tests/fixtures/codec/aac_he_v1_implicit_44k.m4a",
]
OUTPUT = "tests/fixtures/codec/aac_he_reference.bin"
WINDOW = 1024
DECODED_RATE = 44_100
CHANNELS = 2


def find_box(data, name):
    at = data.find(name)
    if at < 4:
        return None
    return at - 4


def media_timescale(data):
    at = find_box(data, b"mdhd")
    version = data[at + 8]
    offset = at + (28 if version == 1 else 20)
    return struct.unpack(">I", data[offset : offset + 4])[0]


def movie_timescale(data):
    at = find_box(data, b"mvhd")
    version = data[at + 8]
    offset = at + (28 if version == 1 else 20)
    return struct.unpack(">I", data[offset : offset + 4])[0]


def edit(data):
    """The single edit's (media time, duration), in media and movie ticks."""
    at = find_box(data, b"elst")
    if at is None:
        return None
    version = data[at + 8]
    count = struct.unpack(">I", data[at + 12 : at + 16])[0]
    if count != 1:
        sys.exit("expected a single edit")
    if version == 1:
        duration, media_time = struct.unpack(">Qq", data[at + 16 : at + 32])
    else:
        duration, media_time = struct.unpack(">Ii", data[at + 16 : at + 24])
    return media_time, duration


def decode(path):
    pcm = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ignore_editlist", "1", "-flags2", "+skip_manual",
            "-c:a", "aac", "-i", path, "-f", "f32le", "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return struct.unpack(f"<{len(pcm) // 4}f", pcm)


def main():
    out = bytearray()
    for path in FIXTURES:
        data = open(path, "rb").read()
        samples = decode(path)
        frames = len(samples) // CHANNELS
        found = edit(data)
        if found is None:
            media_start, length = 0, frames
        else:
            media_time, duration = found
            media_start = media_time * DECODED_RATE // media_timescale(data)
            length = duration * DECODED_RATE // movie_timescale(data)
        for start in (2048, length // 2 + 333, length - WINDOW):
            first = (media_start + start) * CHANNELS
            window = samples[first : first + WINDOW * CHANNELS]
            out += struct.pack(f"<{len(window)}f", *window)
        print(f"{path}: presentation length {length}, media start {media_start}")
    open(OUTPUT, "wb").write(out)


if __name__ == "__main__":
    main()
