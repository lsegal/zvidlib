"""Splice two x265 encodes into an HEVC stream whose pictures mix P and I slices.

Usage: splice.py P_FRAME_ENCODE ALL_INTRA_ENCODE OUTPUT

Both encodes code the same four frames with the same SPS and PPS apart from
the profile (see crates/zvidlib-hevc-decoder/tests/fixtures/README.md). The
output keeps the P-frame encode's parameter sets and pictures 0 and 3. Its
picture 1 is that encode's P slice 0 over the all-intra encode's I slice 1,
and picture 2 is the all-intra encode's I slice 0 over the P slice 1. The
I slices take the P-frame encode's NAL unit type, POC and reference picture
set. The slice headers are read and written for those parameter sets only:
MaxPicOrderCntLsb 256, eight CTBs, entropy coding sync on, no SAO, temporal
MVP, deblocking control, chroma QP offsets, weighted prediction or list
modification.
"""

import re
import sys


def nal_units(stream):
    """The NAL units of an Annex B stream, without start codes."""
    return [unit.rstrip(b"\x00") for unit in re.split(b"\x00\x00\x01", stream)[1:]]


def to_rbsp(payload):
    return payload.replace(b"\x00\x00\x03", b"\x00\x00")


def to_payload(rbsp):
    return re.sub(b"\x00\x00(?=[\x00-\x03])", b"\x00\x00\x03", rbsp)


class Reader:
    def __init__(self, data):
        self.bits = "".join(f"{byte:08b}" for byte in data)
        self.pos = 0

    def u(self, n):
        value = int(self.bits[self.pos : self.pos + n] or "0", 2)
        self.pos += n
        return value

    def ue(self):
        zeros = self.bits.index("1", self.pos) - self.pos
        self.pos += zeros + 1
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self):
        k = self.ue()
        return (k + 1) // 2 if k % 2 else -(k // 2)


class Writer:
    def __init__(self):
        self.bits = ""

    def u(self, value, n):
        self.bits += format(value, f"0{n}b") if n else ""

    def ue(self, value):
        code = format(value + 1, "b")
        self.bits += "0" * (len(code) - 1) + code

    def se(self, value):
        self.ue(2 * value - 1 if value > 0 else -2 * value)

    def to_bytes(self):
        self.bits += "1"
        self.bits += "0" * (-len(self.bits) % 8)
        return int(self.bits, 2).to_bytes(len(self.bits) // 8, "big")


def nal_type(unit):
    return (unit[0] >> 1) & 63


def is_irap(kind):
    return 16 <= kind <= 23


def is_idr(kind):
    return kind in (19, 20)


def read_rps(r):
    r.u(1)  # short_term_ref_pic_set_sps_flag (0: num_short_term_ref_pic_sets is 0)
    negative, positive = r.ue(), r.ue()
    return negative, positive, [(r.ue(), r.u(1)) for _ in range(negative + positive)]


def write_rps(w, rps):
    negative, positive, deltas = rps
    w.u(0, 1)
    w.ue(negative)
    w.ue(positive)
    for delta, used in deltas:
        w.ue(delta)
        w.u(used, 1)


def parse_slice(unit):
    """The slice segment header fields of `unit`, and its slice data RBSP."""
    kind = nal_type(unit)
    rbsp = to_rbsp(unit[2:])
    r = Reader(rbsp)
    h = {"type": kind, "first": r.u(1)}
    r.u(1 if is_irap(kind) else 0)  # no_output_of_prior_pics_flag
    r.ue()  # slice_pic_parameter_set_id
    h["addr"] = 0 if h["first"] else r.u(3)
    h["slice_type"] = r.ue()
    if not is_idr(kind):
        h["poc"] = r.u(8)
        h["rps"] = read_rps(r)
    if h["slice_type"] != 2:
        r.u(1)  # num_ref_idx_active_override_flag (0)
        r.u(1 if h["slice_type"] == 0 else 0)  # mvd_l1_zero_flag
        h["merge"] = r.ue()
    h["qp_delta"] = r.se()
    r.ue()  # num_entry_point_offsets (0: one CTB row a slice)
    r.pos += 8 - r.pos % 8  # byte_alignment( )
    h["data"] = rbsp[r.pos // 8 :]
    return h


def write_slice(h):
    """A slice segment NAL unit from `parse_slice`'s fields."""
    w = Writer()
    w.u(h["type"] << 9 | 1, 16)  # nal_unit_header( ), TemporalId 0
    w.u(h["first"], 1)
    w.u(0, 1 if is_irap(h["type"]) else 0)
    w.ue(0)
    w.u(h["addr"], 0 if h["first"] else 3)
    w.ue(h["slice_type"])
    if not is_idr(h["type"]):
        w.u(h["poc"], 8)
        write_rps(w, h["rps"])
    if h["slice_type"] != 2:
        w.u(0, 2 if h["slice_type"] == 0 else 1)
        w.ue(h["merge"])
    w.se(h["qp_delta"])
    w.ue(0)
    header = w.to_bytes()
    return header[:2] + to_payload(header[2:] + h["data"])


def split_pictures(units):
    """The parameter sets before the first picture, and each picture's slices."""
    params, pictures = [], []
    for unit in units:
        if nal_type(unit) < 32:
            if unit[2] & 0x80:  # first_slice_segment_in_pic_flag
                pictures.append([])
            pictures[-1].append(unit)
        elif not pictures:
            params.append(unit)
    return params, pictures


def intra_slice_as(intra, like):
    """`intra`'s I slice with the NAL type, POC and RPS of the slice `like`."""
    h = parse_slice(intra)
    reference = parse_slice(like)
    h.update(type=reference["type"], poc=reference["poc"], rps=reference["rps"])
    return write_slice(h)


def main(p_path, i_path, out_path):
    with open(p_path, "rb") as f:
        params, p = split_pictures(nal_units(f.read()))
    with open(i_path, "rb") as f:
        _, i = split_pictures(nal_units(f.read()))
    groups = [
        params,
        p[0],
        [p[1][0], intra_slice_as(i[1][1], p[1][0])],
        [intra_slice_as(i[2][0], p[2][1]), p[2][1]],
        p[3],
    ]
    with open(out_path, "wb") as f:
        f.write(b"".join(b"\x00\x00\x00\x01" + unit for group in groups for unit in group))


if __name__ == "__main__":
    main(*sys.argv[1:4])
