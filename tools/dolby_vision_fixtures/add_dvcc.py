"""Add a profile 8.1 `dvcC` box to the first track of an FFmpeg-written MP4.

Usage: add_dvcc.py INPUT.mp4 OUTPUT.mp4

The box goes after the `hvc1` sample entry's other boxes, and every box
around it grows by its size. FFmpeg writes `moov` after `mdat`, so no chunk
offset moves; the script refuses a file laid out the other way.
"""

import struct
import sys

PATH = [b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"]


def dvcc_box():
    # dv_version 1.0; dv_profile 8, dv_level 1, rpu, no EL, BL present;
    # dv_bl_signal_compatibility_id 1.
    flags = (8 << 9) | (1 << 3) | (1 << 2) | 1
    payload = bytes([1, 0]) + struct.pack(">H", flags) + bytes([1 << 4]) + bytes(19)
    return struct.pack(">I", 8 + len(payload)) + b"dvcC" + payload


def find(data, start, end, name):
    at = start
    while at < end:
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        if kind == name:
            return at, size
        at += size
    sys.exit(f"no {name.decode()} box")


def main(source, destination):
    with open(source, "rb") as f:
        data = bytearray(f.read())
    parents = []
    start, end = 0, len(data)
    for name in PATH:
        at, size = find(data, start, end, name)
        parents.append(at)
        start, end = at + 8, at + size
    if data.find(b"mdat") > parents[0]:
        sys.exit("moov comes before mdat")
    entry = start + 8  # past the stsd version, flags and entry count
    entry_size, kind = struct.unpack(">I4s", data[entry : entry + 8])
    if kind != b"hvc1":
        sys.exit("the first sample entry is not hvc1")
    box = dvcc_box()
    data[entry + entry_size : entry + entry_size] = box
    for at in [*parents, entry]:
        size = struct.unpack(">I", data[at : at + 4])[0]
        data[at : at + 4] = struct.pack(">I", size + len(box))
    with open(destination, "wb") as f:
        f.write(data)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
