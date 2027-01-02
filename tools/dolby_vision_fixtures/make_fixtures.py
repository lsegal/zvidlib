#!/usr/bin/env python3
"""Writes the Dolby Vision signaling fixtures tests/dolby_vision_detection.rs reads (#976).

Each fixture is a two-frame 64x64 video from FFmpeg's `testsrc2` pattern,
encoded by FFmpeg (libx265 for HEVC, libsvtav1 for AV1), whose MP4 sample
entry this script renames to the Dolby Vision entry the profile uses and to
which it appends the `dvcC` or `dvvC` configuration box the profile calls
for. The record is written from the layout in Dolby's public "Dolby Vision
streams within the ISO base media file format" specification. FFmpeg writes
the `moov` after the `mdat`, so growing the sample entry moves no sample and
no chunk offset has to change.

Each MP4 is then remuxed to Matroska by FFmpeg, which reads the record from
the MP4 and writes it as a `BlockAdditionMapping` (from a copy with the plain
`hvc1` or `av01` entry, as FFmpeg's Matroska muxer refuses the Dolby Vision
fourccs), and both files are checked with
`ffprobe`, so an independent parser agrees with every record.

The streams are Dolby Vision signaling only: their frames carry no RPU NAL
units or metadata OBUs and no enhancement layer, and profile 5's pixels are
ordinary BT.2020 YCbCr, not IPTPQc2. They exercise detection, not decoding.

FFmpeg is only an offline fixture tool here, not a build, test or runtime
dependency. Run from the repository root with `ffmpeg` and `ffprobe` on PATH:

    python3 tools/dolby_vision_fixtures/make_fixtures.py
"""

import json
import os
import struct
import subprocess  # nosec B404 - runs the offline ffmpeg fixture tool
import tempfile

FIXTURES = "tests/fixtures/dolby_vision"
HEVC = "hevc"
AV1 = "av1"
DVCC = b"dvcC"
DVVC = b"dvvC"
# FFmpeg and ffprobe options that print errors only.
QUIET = ["-v", "error"]
# FFmpeg options that keep the output byte-for-byte reproducible.
BITEXACT = ["-map_metadata", "-1", "-fflags", "+bitexact"]

PQ = [
    "-color_primaries",
    "bt2020",
    "-color_trc",
    "smpte2084",
    "-colorspace",
    "bt2020nc",
]
HLG = [
    "-color_primaries",
    "bt2020",
    "-color_trc",
    "arib-std-b67",
    "-colorspace",
    "bt2020nc",
]

# name, base codec, sample entry, config box, profile, level, (rpu, el, bl),
# compatibility ID, color flags.
FIXTURE_SPECS = [
    ("dv_p5_dvh1", HEVC, b"dvh1", DVCC, 5, 1, (1, 0, 1), 0, PQ),
    ("dv_p7_dvhe", HEVC, b"dvhe", DVCC, 7, 2, (1, 1, 1), 6, PQ),
    ("dv_p8_1_hvc1", HEVC, b"hvc1", DVVC, 8, 3, (1, 0, 1), 1, PQ),
    ("dv_p8_4_dvh1", HEVC, b"dvh1", DVVC, 8, 4, (1, 0, 1), 4, HLG),
    ("dv_p10_dav1", AV1, b"dav1", DVVC, 10, 5, (1, 0, 1), 0, PQ),
    ("dv_p10_1_av01", AV1, b"av01", DVVC, 10, 6, (1, 0, 1), 1, PQ),
]

# Boxes between the file and the sample entry, each of which grows with it.
PATH = [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"]


def run(*args):
    subprocess.run(args, check=True, capture_output=True)  # nosec B603 B607 - fixed arguments to the offline tool


def encode(codec, color, path):
    video = [
        "-c:v",
        "libx265",
        "-tag:v",
        "hvc1",
        "-x265-params",
        "log-level=error:info=0",
    ]
    if codec == AV1:
        video = ["-c:v", "libsvtav1", "-preset", "12", "-svtav1-params", "tune=0"]
    run(
        "ffmpeg",
        "-nostdin",
        "-y",
        *QUIET,
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x64:rate=24:duration=0.0834",
        "-frames:v",
        "2",
        "-pix_fmt",
        "yuv420p10le",
        *video,
        *color,
        *BITEXACT,
        "-flags:v",
        "+bitexact",
        path,
    )


def dolby_vision_box(kind, profile, level, flags, compatibility):
    rpu, el, bl = flags
    packed = (
        profile << 17 | level << 11 | rpu << 10 | el << 9 | bl << 8 | compatibility << 4
    )
    # dv_version_major 1, dv_version_minor 0, the packed fields, then the
    # 28 reserved bits' remaining bytes and four reserved 32-bit words.
    payload = bytes([1, 0]) + packed.to_bytes(3, "big") + bytes(19)
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def boxes(data, start, end):
    at = start
    while at < end:
        size, kind = struct.unpack_from(">I4s", data, at)
        if size < 8:
            raise ValueError("fixture tool only reads 32-bit box sizes")
        yield at, size, kind
        at += size


def rewrite(data, entry_kind, config_box):
    data = bytearray(data)
    ancestors = []
    start, end = 0, len(data)
    for kind in PATH:
        found = next(
            (at, size) for at, size, child in boxes(data, start, end) if child == kind
        )
        ancestors.append(found[0])
        start, end = found[0] + 8, found[0] + found[1]
        if kind == b"stsd":
            start += 8  # version, flags and entry count
    if ancestors[0] < next(
        at for at, _, kind in boxes(data, 0, len(data)) if kind == b"mdat"
    ):
        raise ValueError("moov precedes mdat; chunk offsets would move")
    entry_at, entry_size, _ = next(boxes(data, start, end))
    data[entry_at + 4 : entry_at + 8] = entry_kind
    insert_at = entry_at + entry_size
    data[insert_at:insert_at] = config_box
    for at in ancestors + [entry_at]:
        size = struct.unpack_from(">I", data, at)[0]
        struct.pack_into(">I", data, at, size + len(config_box))
    return bytes(data)


def probe_record(path):
    out = subprocess.run(  # nosec B603 B607 - fixed arguments to the offline tool
        ["ffprobe", *QUIET, "-show_streams", "-of", "json", path],
        check=True,
        capture_output=True,
    ).stdout
    stream = json.loads(out)["streams"][0]
    for side in stream.get("side_data_list", []):
        if side.get("side_data_type") == "DOVI configuration record":
            return side
    raise ValueError(f"ffprobe found no Dolby Vision record in {path}")


def main():
    os.makedirs(FIXTURES, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        for (
            name,
            codec,
            entry,
            box_kind,
            profile,
            level,
            flags,
            compatibility,
            color,
        ) in FIXTURE_SPECS:
            plain = os.path.join(scratch, f"{name}.mp4")
            encode(codec, color, plain)
            with open(plain, "rb") as file:
                data = file.read()
            config = dolby_vision_box(box_kind, profile, level, flags, compatibility)
            mp4 = os.path.join(FIXTURES, f"{name}.mp4")
            with open(mp4, "wb") as file:
                file.write(rewrite(data, entry, config))
            # FFmpeg's Matroska muxer refuses the Dolby Vision sample entry
            # fourccs, so it remuxes a copy that keeps the plain entry with
            # the same record.
            source = os.path.join(scratch, f"{name}.plain-entry.mp4")
            plain_entry = b"av01" if codec == AV1 else b"hvc1"
            with open(source, "wb") as file:
                file.write(rewrite(data, plain_entry, config))
            mkv = os.path.join(FIXTURES, f"{name}.mkv")
            run(
                "ffmpeg",
                "-nostdin",
                "-y",
                *QUIET,
                "-i",
                source,
                "-c",
                "copy",
                *BITEXACT,
                mkv,
            )
            expected = {
                "dv_profile": profile,
                "dv_level": level,
                "rpu_present_flag": flags[0],
                "el_present_flag": flags[1],
                "bl_present_flag": flags[2],
                "dv_bl_signal_compatibility_id": compatibility,
            }
            for path in (mp4, mkv):
                record = probe_record(path)
                got = {key: record[key] for key in expected}
                if got != expected:
                    raise ValueError(f"{path}: ffprobe read {got}, expected {expected}")
            print(f"{name}: {os.path.getsize(mp4)} + {os.path.getsize(mkv)} bytes")


if __name__ == "__main__":
    main()
