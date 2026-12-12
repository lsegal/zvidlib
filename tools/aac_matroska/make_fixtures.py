#!/usr/bin/env python3
"""Writes the Matroska AAC fixtures tests/matroska_aac.rs reads (#797).

Each is an MP4 AAC fixture of tests/fixtures/codec, its AAC track copied
packet for packet into Matroska, so the test can hold every Matroska track to
the PCM of the MP4 track it came from:

- `aac_lc_h264_48k.mkv`: `aac_lc_mono_48k.m4a`'s AAC-LC track, under a small
  H.264 Constrained Baseline video track, with `Cues`. FFmpeg writes the
  track as `A_AAC` with its AudioSpecificConfig as `CodecPrivate`, and the
  MP4 edit list's priming and end trim as `CodecDelay` and the last block's
  `DiscardPadding`.
- `aac_he_v1_stereo_44k.mkv` and `aac_he_v2_44k.mkv`: the HE-AAC v1 and v2
  fixtures remuxed alone.
- `aac_lc_legacy_48k.mkv`: the first fixture's AAC track with the legacy
  `A_AAC/MPEG4/LC` `CodecID` and no `CodecPrivate`, as old Matroska muxers
  wrote AAC, so its configuration has to come from the `CodecID` and the
  `Audio` element. FFmpeg cannot write it, so this rewrites FFmpeg's
  `A_AAC` remux: the `CodecID` is renamed, the `CodecPrivate` dropped, and
  the `SeekHead`, `Cues` and `Void` elements, whose offsets the rewrite would
  invalidate, are dropped too, leaving the demuxer to scan the clusters.

FFmpeg is only an offline fixture tool here, not a build, test or runtime
dependency. Run from the repository root with `ffmpeg` on PATH:

    python3 tools/aac_matroska/make_fixtures.py
"""

import os
import subprocess  # nosec B404 - runs the offline ffmpeg fixture tool
import tempfile

FIXTURES = "tests/fixtures/codec"

SEGMENT = 0x18538067
SEEK_HEAD = 0x114D9B74
CUES = 0x1C53BB6B
VOID = 0xEC
TRACKS = 0x1654AE6B
TRACK_ENTRY = 0xAE
CODEC_ID = 0x86
CODEC_PRIVATE = 0x63A2


def ffmpeg(*arguments):
    subprocess.run(  # nosec B603 B607 - fixed arguments to the offline tool
        ["ffmpeg", "-v", "error", "-y", *arguments], check=True
    )


def read_id(data, at):
    first = data[at]
    length = 1
    while not first & (0x80 >> (length - 1)):
        length += 1
    return int.from_bytes(data[at : at + length], "big"), at + length


def read_size(data, at):
    first = data[at]
    length = 1
    while not first & (0x80 >> (length - 1)):
        length += 1
    value = first & (0xFF >> length)
    for byte in data[at + 1 : at + length]:
        value = (value << 8) | byte
    unknown = value == (1 << (7 * length)) - 1
    return (None if unknown else value), at + length


def elements(data, start, end):
    """Yields (id, payload start, payload end) for each child in a range."""
    at = start
    while at < end:
        element, at = read_id(data, at)
        size, at = read_size(data, at)
        payload_end = end if size is None else at + size
        yield element, at, payload_end
        at = payload_end


def encode_id(element):
    return element.to_bytes((element.bit_length() + 7) // 8, "big")


def element_bytes(element, payload):
    return encode_id(element) + (0x0100000000000000 | len(payload)).to_bytes(8, "big") + payload


def legacy_track_entry(data, start, end):
    output = b""
    for element, payload_start, payload_end in elements(data, start, end):
        if element == CODEC_PRIVATE:
            continue
        payload = data[payload_start:payload_end]
        if element == CODEC_ID:
            if payload != b"A_AAC":
                raise ValueError(f"expected an A_AAC track, found {payload!r}")
            payload = b"A_AAC/MPEG4/LC"
        output += element_bytes(element, payload)
    return output


def legacy(data):
    """Rewrites an FFmpeg `A_AAC` remux as a legacy `A_AAC/MPEG4/LC` one."""
    output = b""
    for element, start, end in elements(data, 0, len(data)):
        if element != SEGMENT:
            output += element_bytes(element, data[start:end])
            continue
        segment = b""
        for child, child_start, child_end in elements(data, start, end):
            if child in (SEEK_HEAD, CUES, VOID):
                continue
            payload = data[child_start:child_end]
            if child == TRACKS:
                payload = b"".join(
                    element_bytes(
                        entry,
                        legacy_track_entry(data, entry_start, entry_end)
                        if entry == TRACK_ENTRY
                        else data[entry_start:entry_end],
                    )
                    for entry, entry_start, entry_end in elements(data, child_start, child_end)
                )
            segment += element_bytes(child, payload)
        output += element_bytes(SEGMENT, segment)
    return output


def main():
    lc = os.path.join(FIXTURES, "aac_lc_mono_48k.m4a")
    with tempfile.TemporaryDirectory() as scratch:
        # The video lasts as long as the audio's presentation, 2.048 s.
        ffmpeg(
            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10:duration=2.1",
            "-i", lc,
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
            "-g", "5", "-bf", "0", "-crf", "40", "-x264-params", "keyint_min=5",
            "-c:a", "copy",
            os.path.join(FIXTURES, "aac_lc_h264_48k.mkv"),
        )
        for name in ("aac_he_v1_stereo_44k", "aac_he_v2_44k"):
            ffmpeg(
                "-i", os.path.join(FIXTURES, f"{name}.m4a"),
                "-c", "copy",
                os.path.join(FIXTURES, f"{name}.mkv"),
            )
        audio_only = os.path.join(scratch, "aac_lc_mono_48k.mkv")
        ffmpeg("-i", lc, "-c", "copy", audio_only)
        with open(audio_only, "rb") as source:
            data = source.read()
        with open(os.path.join(FIXTURES, "aac_lc_legacy_48k.mkv"), "wb") as output:
            output.write(legacy(data))


if __name__ == "__main__":
    main()
