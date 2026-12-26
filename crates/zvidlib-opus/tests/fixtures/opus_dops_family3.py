"""Gives an FFmpeg-written family-3 Opus MP4 its whole demixing matrix.

FFmpeg's MP4 muxer writes a `dOps` box's channel mapping as one byte per
channel whatever the mapping family, so for family 3 it keeps only the first
bytes of the demixing matrix. This replaces the box's mapping with the whole
one from the Ogg file's `OpusHead`, stream and coupled counts and matrix as
that header stores them, and grows every enclosing box to match. The movie box
must follow the media data, so no chunk offset moves.

    python3 opus_dops_family3.py in.ogg in.mp4 out.mp4
"""

import struct
import sys

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def opus_head(ogg):
    # The header is the first page's only packet: its lacing values say how
    # long it is.
    count = ogg[26]
    length = sum(ogg[27 : 27 + count])
    return ogg[27 + count : 27 + count + length]


def find_path(data, start, end, path, chain):
    offset = start
    while offset < end:
        size, kind = struct.unpack(">I4s", data[offset : offset + 8])
        if kind == path[0]:
            chain.append(offset)
            if len(path) == 1:
                return chain
            body = offset + 8
            if kind == b"stsd":
                body += 8
            elif kind == b"Opus":
                body += 28
            return find_path(data, body, offset + size, path[1:], chain)
        offset += size
    raise SystemExit(f"no {path[0]!r} box")


def main():
    with open(sys.argv[1], "rb") as file:
        ogg = file.read()
    with open(sys.argv[2], "rb") as file:
        mp4 = bytearray(file.read())
    head = opus_head(ogg)
    if head[18] != 3:
        raise SystemExit("the Ogg file is not mapping family 3")
    path = [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"Opus", b"dOps"]
    chain = find_path(mp4, 0, len(mp4), path, [])
    dops = chain[-1]
    size = struct.unpack(">I", mp4[dops : dops + 4])[0]
    # Version, channels, pre-skip, input rate, gain and family: 11 bytes.
    mapping_start = dops + 8 + 11
    replacement = head[19:]
    growth = len(replacement) - (dops + size - mapping_start)
    mp4[mapping_start : dops + size] = replacement
    for box in chain:
        old = struct.unpack(">I", mp4[box : box + 4])[0]
        mp4[box : box + 4] = struct.pack(">I", old + growth)
    with open(sys.argv[3], "wb") as file:
        file.write(mp4)


if __name__ == "__main__":
    main()
