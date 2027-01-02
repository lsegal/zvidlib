"""Add a Dolby Vision profile 8.1 RPU to every picture of an HEVC stream.

Usage: inject_rpus.py INPUT.hevc OUTPUT.hevc

Each RPU is written from the public RPU syntax, bit by bit, and appended as
the last NAL unit (type 62) of its access unit. Frame N's RPU carries
L1 = (10 + N, 2081 + N, 1229 + N), one L2 trim for target 2851 with trim
slope 2048 + N, L5 = (0, 0, 140, 140), L6 = (1000, 1, 1000, 400), and in
its content mapping version 4.0 payload one L8 trim for target display 1
with trim slope 2048 + N and an L254 block. See
tests/fixtures/dolby_vision/README.md for the rest of the pipeline.
"""

import struct
import sys


class BitWriter:
    def __init__(self):
        self.bits = []

    def u(self, n, value):
        value &= (1 << n) - 1
        self.bits.extend((value >> i) & 1 for i in range(n - 1, -1, -1))

    def ue(self, value):
        code = value + 1
        self.u(code.bit_length() - 1, 0)
        self.u(code.bit_length(), code)

    def se(self, value):
        self.ue(2 * value - 1 if value > 0 else -2 * value)

    def align(self):
        while len(self.bits) % 8:
            self.bits.append(0)

    def to_bytes(self):
        bits = "".join(map(str, self.bits))
        return bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))


def crc32_mpeg2(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = (crc << 1) ^ 0x04C11DB7 if crc & 0x80000000 else crc << 1
            crc &= 0xFFFFFFFF
    return crc


def ext_block(w, level, fields, length):
    """One ext_metadata_block of `length` bytes holding (bits, value) fields."""
    w.ue(length)
    w.u(8, level)
    used = sum(n for n, _ in fields)
    for n, value in fields:
        w.u(n, value)
    w.u(length * 8 - used, 0)


def header(w):
    w.u(6, 2)  # rpu_type
    w.u(11, 18)  # rpu_format
    w.u(4, 1)  # vdr_rpu_profile
    w.u(4, 0)  # vdr_rpu_level
    w.u(1, 1)  # vdr_seq_info_present_flag
    w.u(1, 0)  # chroma_resampling_explicit_filter_flag
    w.u(2, 0)  # coefficient_data_type
    w.ue(23)  # coefficient_log2_denom
    w.u(2, 1)  # vdr_rpu_normalized_idc
    w.u(1, 1)  # bl_video_full_range_flag
    w.ue(2)  # bl_bit_depth_minus8
    w.ue(2)  # el_bit_depth_minus8
    w.ue(4)  # vdr_bit_depth_minus8
    w.u(1, 0)  # spatial_resampling_filter_flag
    w.u(3, 0)  # reserved_zero_3bits
    w.u(1, 0)  # el_spatial_resampling_filter_flag
    w.u(1, 1)  # disable_residual_flag
    w.u(1, 1)  # vdr_dm_metadata_present_flag
    w.u(1, 0)  # use_prev_vdr_rpu_flag
    w.ue(0)  # vdr_rpu_id
    w.ue(0)  # mapping_color_space
    w.ue(0)  # mapping_chroma_format_idc
    for _ in range(3):
        w.ue(0)  # num_pivots_minus2
        w.u(10, 0)
        w.u(10, 1023)
    w.ue(0)  # num_x_partitions_minus1
    w.ue(0)  # num_y_partitions_minus1


def identity_mapping(w):
    for _ in range(3):
        w.ue(0)  # mapping_idc: polynomial
        w.ue(0)  # poly_order_minus1
        w.u(1, 0)  # linear_interp_flag
        w.se(0)
        w.u(23, 0)
        w.se(1)
        w.u(23, 0)


def display_management(w, frame):
    w.ue(0)  # affected_dm_metadata_id
    w.ue(0)  # current_dm_metadata_id
    w.ue(1 if frame == 0 else 0)  # scene_refresh_flag
    for value in [9574, 0, 13802, 9574, -1540, -5348, 9574, 17610, 0]:
        w.u(16, value)
    for value in [16777216, 134217728, 134217728]:
        w.u(32, value)
    for value in [7222, 8771, 390, 2654, 12430, 1300, 0, 422, 15962]:
        w.u(16, value)
    w.u(16, 65535)  # signal_eotf
    w.u(16, 0)
    w.u(16, 0)
    w.u(32, 0)
    w.u(5, 12)  # signal_bit_depth
    w.u(2, 0)  # signal_color_space
    w.u(2, 0)  # signal_chroma_format
    w.u(2, 1)  # signal_full_range_flag
    w.u(12, 62)  # source_min_pq
    w.u(12, 3696)  # source_max_pq
    w.u(10, 42)  # source_diagonal
    w.ue(4)
    w.align()
    ext_block(w, 1, [(12, 10 + frame), (12, 2081 + frame), (12, 1229 + frame)], 5)
    trims = [(12, 2048 + frame)] + [(12, 2048)] * 4
    ext_block(w, 2, [(12, 2851)] + trims + [(13, 0x1FFF)], 11)
    ext_block(w, 5, [(13, 0), (13, 0), (13, 140), (13, 140)], 7)
    ext_block(w, 6, [(16, 1000), (16, 1), (16, 1000), (16, 400)], 8)
    w.ue(2)
    w.align()
    ext_block(w, 8, [(8, 1)] + trims + [(12, 2048)], 10)
    ext_block(w, 254, [(8, 0), (8, 2)], 2)


def rpu(frame):
    w = BitWriter()
    header(w)
    identity_mapping(w)
    display_management(w, frame)
    w.align()
    body = w.to_bytes()
    return body + struct.pack(">I", crc32_mpeg2(body))


def escape(payload):
    out = bytearray()
    zeros = 0
    for byte in payload:
        if zeros >= 2 and byte <= 3:
            out.append(3)
            zeros = 0
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def nal_units(stream):
    units = stream.split(b"\x00\x00\x01")[1:]
    return [unit.rstrip(b"\x00") for unit in units]


def rpu_nal(frame):
    return b"\x00\x00\x00\x01" + escape(b"\x7c\x01\x19" + rpu(frame) + b"\x80")


def main(source, destination):
    with open(source, "rb") as f:
        units = nal_units(f.read())
    out = bytearray()
    frame = 0
    pending = False
    for unit in units:
        nal_type = (unit[0] >> 1) & 0x3F
        starts_picture = nal_type < 32 and unit[2] & 0x80
        if pending and (starts_picture or nal_type in (32, 33, 34, 35, 39)):
            out += rpu_nal(frame)
            frame += 1
            pending = False
        out += b"\x00\x00\x00\x01" + unit
        pending = pending or nal_type < 32
    if pending:
        out += rpu_nal(frame)
    with open(destination, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
