#!/usr/bin/env python3
"""Writes the Dolby Vision profile 5 reconstruction fixture (#980).

tests/dolby_vision_profile5.rs decodes `dv_p5_iptpqc2.mp4` and compares
its first frame with `dv_p5_iptpqc2_reference.yuv`.

The reference is a 64x64 test picture drawn here directly in PQ-coded
BT.2020 R'G'B': flat color patches on a two-pixel grid, a gray ramp and a
smooth color gradient, at most about 1,000 cd/m². It is stored as HDR10
Y'CbCr: limited-range 10-bit BT.2020 non-constant-luminance, with each two
by two block's chroma averaged (yuv420p10le).

The fixture's base layer is the same picture in Dolby Vision profile 5's
IPTPQc2 signal, reshaped, written forward from the public model: linear
BT.2020 RGB to LMS through the RPU's `rgb_to_lms_coef`, the PQ inverse EOTF,
LMS' to IPT through the inverse of the RPU's `ycc_to_rgb_coef` (plus its
`ycc_to_rgb_offset`), and the inverse of the RPU's mapping curves: a
two-piece order-two polynomial for I, an order-two MMR for Ct and an
order-two polynomial for Cp. The matrices are the ones profile 5 streams
commonly carry. Each of the two frames' access units ends with an RPU in an
HEVC NAL unit of type 62; the second RPU reuses the first one's mapping
(`use_prev_vdr_rpu_flag`) and carries no display-management payload, as
later RPUs of a scene may.

libx265 encodes the base layer losslessly, so decoding it gives back the
base-layer samples exactly and the comparison measures reconstruction
alone. The MP4 keeps the plain `hvc1` sample entry with no `dvcC` box:
reconstruction recognizes profile 5 from the RPUs, and detection from the
configuration record is #976's.

FFmpeg is only an offline fixture tool here, not a build, test or runtime
dependency. Run from the repository root with `ffmpeg`, `ffprobe` and
NumPy available:

    python3 tools/dolby_vision_profile5/make_fixture.py
"""

import os
import subprocess  # nosec B404 - runs the offline ffmpeg fixture tool
import tempfile

import numpy as np

FIXTURES = "tests/fixtures/dolby_vision"
WIDTH = HEIGHT = 64
DENOM = 23  # coefficient_log2_denom

# The display-management matrices: IPT to PQ-coded LMS in units of 2^-13,
# its offsets in units of 2^-28, and BT.2020 RGB to LMS in units of 2^-14.
YCC_TO_RGB = [8192, 799, 1681, 8192, -933, 1091, 8192, 267, -5545]
YCC_OFFSET = [0, 1 << 27, 1 << 27]
RGB_TO_LMS = [5845, 9702, 837, 2568, 12886, 929, 0, 1753, 14630]

PIVOT = 512  # the luma curve's middle pivot, a 10-bit code value


def q(value):
    """A coefficient as (int, frac) with DENOM fraction bits, and its value."""
    scaled = round(value * (1 << DENOM))
    integer = scaled >> DENOM
    frac = scaled - (integer << DENOM)
    return (integer, frac), integer + frac / (1 << DENOM)


# The mapping curves, BL (normalized 0 to 1) to VDR. Luma: two order-two
# polynomials, continuous at the middle pivot.
P = PIVOT / 1023
LUMA0 = [q(0.0), q(0.7), q(0.2)]
_at_p = LUMA0[0][1] + LUMA0[1][1] * P + LUMA0[2][1] * P * P
LUMA1 = [q(_at_p - 0.6 * P - 0.1 * P * P), q(0.6), q(0.1)]
# Ct: MMR of order two. Order one: y, u, v, yu, yv, uv, yuv; order two: the
# same terms squared. Only terms linear in u appear, so it inverts exactly.
CT_CONSTANT = q(-0.0638)
CT_ORDER1 = [q(c) for c in (0.02, 1.05, 0.04, 0.03, 0.0, 0.0, 0.0)]
CT_ORDER2 = [q(c) for c in (0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
# Cp: one order-two polynomial.
CP = [q(0.0125), q(0.95), q(0.05)]


# SMPTE ST 2084.
M1, M2 = 2610 / 16384, 2523 / 4096 * 128
C1, C2, C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32


def pq_eotf(code):
    p = np.clip(code, 0, 1) ** (1 / M2)
    return (np.maximum(p - C1, 0) / (C2 - C3 * p)) ** (1 / M1)


def pq_inverse_eotf(linear):
    lin = np.clip(linear, 0, 1) ** M1
    return ((C1 + C2 * lin) / (1 + C3 * lin)) ** M2


def picture():
    """The reference picture as PQ-coded BT.2020 R'G'B', HEIGHT x WIDTH x 3."""
    rgb = np.zeros((HEIGHT, WIDTH, 3))
    patches = [
        (0.58, 0.58, 0.58), (0.62, 0.30, 0.28), (0.30, 0.58, 0.32),
        (0.30, 0.35, 0.62), (0.60, 0.58, 0.30), (0.32, 0.58, 0.60),
        (0.60, 0.32, 0.58), (0.40, 0.40, 0.40),
    ]
    for i, color in enumerate(patches):
        rgb[0:16, i * 8:(i + 1) * 8] = color
    ramp = np.linspace(0.1, 0.72, WIDTH)
    rgb[16:32] = ramp[None, :, None]
    y, x = np.mgrid[0:32, 0:WIDTH].astype(float)
    y, x = y / 31, x / (WIDTH - 1)
    rgb[32:64, :, 0] = 0.35 + 0.25 * x
    rgb[32:64, :, 1] = 0.55 - 0.15 * y
    rgb[32:64, :, 2] = 0.30 + 0.25 * y * (1 - x)
    return rgb


def to_hdr10(rgb):
    """Limited-range 10-bit BT.2020 NCL Y'CbCr 4:2:0 planes."""
    kr, kb = 0.2627, 0.0593
    y = kr * rgb[..., 0] + (1 - kr - kb) * rgb[..., 1] + kb * rgb[..., 2]
    cb = (rgb[..., 2] - y) / (2 * (1 - kb))
    cr = (rgb[..., 0] - y) / (2 * (1 - kr))
    return (
        np.clip(np.round(64 + 876 * y), 0, 1023),
        np.clip(np.round(512 + 896 * block_average(cb)), 0, 1023),
        np.clip(np.round(512 + 896 * block_average(cr)), 0, 1023),
    )


def block_average(plane):
    return plane.reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3))


def matrix(coefficients, scale):
    return np.array(coefficients, dtype=float).reshape(3, 3) / scale


def solve_quadratic(c, value, low, high):
    """The x in [low, high] with c0 + c1 x + c2 x^2 == value."""
    a, b, k = c[2], c[1], c[0] - value
    x = (-b + np.sqrt(b * b - 4 * a * k)) / (2 * a)
    return np.clip(x, low, high)


def base_layer(rgb):
    """The reshaped IPTPQc2 base layer: 10-bit full-range Y, U and V planes."""
    lms = pq_inverse_eotf(pq_eotf(rgb) @ matrix(RGB_TO_LMS, 16384).T)
    offset = np.array(YCC_OFFSET) / (1 << 28)
    ipt = lms @ np.linalg.inv(matrix(YCC_TO_RGB, 8192)).T + offset

    luma0 = [c[1] for c in LUMA0]
    luma1 = [c[1] for c in LUMA1]
    i = ipt[..., 0]
    at_pivot = luma0[0] + luma0[1] * P + luma0[2] * P * P
    if i.min() < luma0[0] or i.max() > sum(luma1):
        raise ValueError("I is outside the luma curve")
    x = np.where(
        i < at_pivot,
        solve_quadratic(luma0, i, 0, P),
        solve_quadratic(luma1, i, P, 1),
    )
    y_codes = np.round(x * 1023)

    # Chroma, at chroma resolution: MMR reads the block's average BL luma.
    ct, cp = block_average(ipt[..., 1]), block_average(ipt[..., 2])
    y = block_average(y_codes) / 1023
    v = solve_quadratic([c[1] for c in CP], cp, 0, 1)
    v = np.round(v * 1023) / 1023
    o1 = [c[1] for c in CT_ORDER1]
    o2 = [c[1] for c in CT_ORDER2]
    rest = CT_CONSTANT[1] + o1[0] * y + o1[2] * v + o2[0] * y * y
    u = (ct - rest) / (o1[1] + o1[3] * y)
    if u.min() < 0 or u.max() > 1:
        raise ValueError("Ct is outside the chroma curve")
    return y_codes, np.round(u * 1023), np.round(v * 1023)


class Bits:
    def __init__(self):
        self.bits = []

    def u(self, n, value):
        self.bits += [(value >> (n - 1 - i)) & 1 for i in range(n)]

    def s(self, n, value):
        self.u(n, value & ((1 << n) - 1))

    def flag(self, value):
        self.u(1, int(value))

    def ue(self, value):
        code = value + 1
        length = code.bit_length()
        self.u(length - 1, 0)
        self.u(length, code)

    def se(self, value):
        self.ue(2 * value - 1 if value > 0 else -2 * value)

    def coefficient(self, c):
        integer, frac = c[0]
        self.se(integer)
        self.u(DENOM, frac)

    def align(self):
        while len(self.bits) % 8:
            self.bits.append(0)

    def bytes(self):
        self.align()
        return bytes(
            int("".join(map(str, self.bits[i:i + 8])), 2)
            for i in range(0, len(self.bits), 8)
        )


def crc32(data):
    """CRC-32/MPEG-2, as `rpu_data_crc32` uses."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) if crc & 0x80000000 else crc << 1
            crc &= 0xFFFFFFFF
    return crc


def write_header(w, first):
    """`rpu_data_header`: a 10-bit profile 5 base layer with no residual."""
    w.u(6, 2)  # rpu_type
    w.u(11, 18)  # rpu_format
    w.u(4, 0)  # vdr_rpu_profile
    w.u(4, 0)  # vdr_rpu_level
    w.flag(1)  # vdr_seq_info_present_flag
    w.flag(0)  # chroma_resampling_explicit_filter_flag
    w.u(2, 0)  # coefficient_data_type
    w.ue(DENOM)
    w.u(2, 1)  # vdr_rpu_normalized_idc
    w.flag(1)  # bl_video_full_range_flag
    w.ue(2)  # bl_bit_depth_minus8
    w.ue(2)  # el_bit_depth_minus8
    w.ue(4)  # vdr_bit_depth_minus8
    w.flag(0)  # spatial_resampling_filter_flag
    w.u(3, 0)  # reserved_zero_3bits
    w.flag(0)  # el_spatial_resampling_filter_flag
    w.flag(1)  # disable_residual_flag
    w.flag(first)  # vdr_dm_metadata_present_flag
    w.flag(not first)  # use_prev_vdr_rpu_flag


def write_mapping(w):
    """`rpu_data_mapping`: the curves this script reshapes with."""
    w.ue(0)  # vdr_rpu_id
    w.ue(0)  # mapping_color_space
    w.ue(0)  # mapping_chroma_format_idc
    for pivots in ([0, PIVOT, 1023], [0, 1023], [0, 1023]):
        w.ue(len(pivots) - 2)
        previous = 0
        for pivot in pivots:
            w.u(10, pivot - previous)
            previous = pivot
    w.ue(0)  # num_x_partitions_minus1
    w.ue(0)  # num_y_partitions_minus1
    for piece in (LUMA0, LUMA1):
        w.ue(0)  # mapping_idc: polynomial
        w.ue(1)  # poly_order_minus1
        for c in piece:
            w.coefficient(c)
    w.ue(1)  # mapping_idc: MMR
    w.u(2, 1)  # mmr_order_minus1
    w.coefficient(CT_CONSTANT)
    for c in CT_ORDER1 + CT_ORDER2:
        w.coefficient(c)
    w.ue(0)  # mapping_idc: polynomial
    w.ue(1)  # poly_order_minus1
    for c in CP:
        w.coefficient(c)


# `vdr_dm_data_payload` fields after the matrices: signal_eotf, its three
# parameters, signal_bit_depth, signal_color_space, signal_chroma_format,
# signal_full_range_flag, source_min_pq, source_max_pq (1,000 cd/m²) and
# source_diagonal, as (bits, value).
DM_SIGNAL = [
    (16, 65535), (16, 0), (16, 0), (32, 0), (5, 12), (2, 0), (2, 0), (2, 1),
    (12, 62), (12, 3079), (10, 42),
]


def write_dm(w):
    """`vdr_dm_data_payload`, with one level 1 extension block."""
    w.ue(0)  # affected_dm_metadata_id
    w.ue(0)  # current_dm_metadata_id
    w.ue(0)  # scene_refresh_flag
    for c in YCC_TO_RGB:
        w.s(16, c)
    for o in YCC_OFFSET:
        w.u(32, o)
    for c in RGB_TO_LMS:
        w.s(16, c)
    for bits, value in DM_SIGNAL:
        w.u(bits, value)
    w.ue(1)  # num_ext_blocks
    w.align()
    w.ue(5)  # ext_block_length
    w.u(8, 1)  # ext_block_level
    for value in (62, 3079, 1800):  # L1 min, max and average PQ
        w.u(12, value)
    w.u(4, 0)


def rpu(first):
    """One RPU's bytes, rpu_type through rpu_data_crc32. The first carries
    the mapping and display-management data; a later one reuses them."""
    w = Bits()
    write_header(w, first)
    if first:
        write_mapping(w)
        write_dm(w)
    else:
        w.ue(0)  # prev_vdr_rpu_id
    body = w.bytes()
    return body + crc32(body).to_bytes(4, "big")


def rpu_nal(payload):
    """The RPU as an HEVC NAL unit of type 62, emulation prevention added."""
    data = bytes([0x19]) + payload + bytes([0x80])
    out = bytearray([62 << 1, 0x01])
    zeros = 0
    for byte in data:
        if zeros >= 2 and byte <= 3:
            out.append(3)
            zeros = 0
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def nal_units(stream):
    """The NAL units of an Annex B byte stream."""
    starts = []
    i = 0
    while i + 3 <= len(stream):
        if stream[i:i + 3] == b"\x00\x00\x01":
            starts.append(i + 3)
            i += 3
        else:
            i += 1
    units = []
    for n, start in enumerate(starts):
        end = starts[n + 1] - 3 if n + 1 < len(starts) else len(stream)
        units.append(stream[start:end].rstrip(b"\x00"))
    return units


def main():
    rgb = picture()
    reference = to_hdr10(rgb)
    with open(os.path.join(FIXTURES, "dv_p5_iptpqc2_reference.yuv"), "wb") as f:
        f.writelines(plane.astype("<u2").tobytes() for plane in reference)

    planes = base_layer(rgb)
    frame = b"".join(plane.astype("<u2").tobytes() for plane in planes)
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "bl.yuv")
        with open(raw, "wb") as f:
            f.write(frame * 2)
        hevc = os.path.join(tmp, "bl.hevc")
        subprocess.run(  # nosec B603 B607
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-color_range", "pc",
                "-s", f"{WIDTH}x{HEIGHT}", "-r", "24", "-i", raw,
                "-c:v", "libx265", "-x265-params",
                "lossless=1:log-level=error:info=0:keyint=2:bframes=0:range=full",
                hevc,
            ],
            check=True,
        )
        with open(hevc, "rb") as f:
            units = nal_units(f.read())
        out = bytearray()
        rpus = [rpu(True), rpu(False)]
        for unit in units:
            out += b"\x00\x00\x00\x01" + unit
            if (unit[0] >> 1) & 0x3F < 32:  # a slice ends the access unit
                out += b"\x00\x00\x00\x01" + rpu_nal(rpus.pop(0))
        if rpus:
            raise ValueError("the stream does not have two pictures")
        with_rpu = os.path.join(tmp, "p5.hevc")
        with open(with_rpu, "wb") as f:
            f.write(out)
        mp4 = os.path.join(FIXTURES, "dv_p5_iptpqc2.mp4")
        subprocess.run(  # nosec B603 B607
            [
                "ffmpeg", "-y", "-loglevel", "error", "-r", "24",
                "-f", "hevc", "-i", with_rpu, "-c", "copy",
                "-tag:v", "hvc1", "-map_metadata", "-1",
                "-fflags", "+bitexact", "-flags:v", "+bitexact", mp4,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
