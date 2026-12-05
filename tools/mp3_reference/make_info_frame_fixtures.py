#!/usr/bin/env python3
"""Writes the LAME Info-frame MP3 fixtures tests/native_mp3_decoder.rs reads.

Each fixture is a LAME `.mp3` remuxed by FFmpeg into MP4 or Matroska with the
encoder's Xing/Info frame kept as the track's first packet and no edit list or
CodecDelay: the timing is only in that frame's LAME tag (#789). Next to each,
FFmpeg's ordinary remux of the same `.mp3` - which reads the LAME tag itself,
drops the Info frame and writes an edit list - is what the Info-frame track
has to present sample for sample. That remux is always MP4: FFmpeg's Matroska
muxer writes no CodecDelay for a remuxed `.mp3`.

FFmpeg's mp3 demuxer always drops an Info frame, so this renames the frame's
`Info` tag before the remux, which makes FFmpeg copy the frame as audio, and
restores it in the output, where the packet's bytes are stored verbatim.

FFmpeg and LAME are only offline fixture tools here; neither is a build, test
or runtime dependency. Run from the repository root with `ffmpeg` and `lame`
on PATH:

    python3 tools/mp3_reference/make_info_frame_fixtures.py
"""

import os
import subprocess  # nosec B404 - runs the offline ffmpeg and lame fixture tools
import tempfile

OUTPUT = "tests/fixtures/codec"

# (name, sample rate, channels, frames of source audio, LAME bit rate,
#  info-frame container, trimmed container)
FIXTURES = [
    ("mp3_lame_info_44k", 44_100, 2, 44_100, "128", "mp4", "mp4"),
    ("mp3_lame_info_22k", 22_050, 1, 20_000, "64", "mkv", "mp4"),
]

RENAMED = b"Infx"


def run(*args):
    subprocess.run(args, check=True)  # nosec B603 - fixed tool arguments, no shell


def make(work, name, rate, channels, frames, bitrate, info_ext, trimmed_ext):
    wav = os.path.join(work, f"{name}.wav")
    run(
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={rate}",
        "-af", f"volume=0.6,tremolo=f=5:d=0.6,atrim=end_sample={frames}",
        "-ac", str(channels), "-c:a", "pcm_s16le", wav,
    )
    mp3 = os.path.join(work, f"{name}.mp3")
    run("lame", "--quiet", "--cbr", "-b", bitrate, wav, mp3)

    data = open(mp3, "rb").read()
    tag = data.find(b"Info")
    if tag < 0 or data.find(RENAMED) >= 0:
        raise SystemExit(f"{mp3}: no unique Info tag to rename")
    hidden = os.path.join(work, f"{name}_hidden.mp3")
    with open(hidden, "wb") as out:
        out.write(data[:tag] + RENAMED + data[tag + 4:])

    info = os.path.join(work, f"{name}.{info_ext}")
    editlist = ["-use_editlist", "0"] if info_ext == "mp4" else []
    run("ffmpeg", "-v", "error", "-y", "-i", hidden, "-map_metadata", "-1",
        "-c:a", "copy", *editlist, info)
    muxed = open(info, "rb").read()
    if muxed.count(RENAMED) != 1:
        raise SystemExit(f"{info}: the renamed Info frame is not stored once")
    with open(os.path.join(OUTPUT, f"{name}.{info_ext}"), "wb") as out:
        out.write(muxed.replace(RENAMED, b"Info"))

    run("ffmpeg", "-v", "error", "-y", "-i", mp3, "-map_metadata", "-1",
        "-c:a", "copy",
        os.path.join(OUTPUT, f"{name}_trimmed.{trimmed_ext}"))


def main():
    with tempfile.TemporaryDirectory() as work:
        for fixture in FIXTURES:
            make(work, *fixture)


if __name__ == "__main__":
    main()
