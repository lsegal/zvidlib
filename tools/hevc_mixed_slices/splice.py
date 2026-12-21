"""Splice two x265 encodes into a stream whose pictures mix P and I slices.

A: P-frame encode, B: all-intra encode of the same source, same SPS/PPS apart
from the profile. Picture 1 = A's P slice 0 + B's I slice 1; picture 2 = B's I
slice 0 + A's P slice 1. B's slices get A's NAL type, POC and RPS.
Assumes the parameter sets x265 writes with the options in the README:
log2_max_poc_lsb 8, 8 CTBs, no SAO / TMVP / deblocking control / chroma QP
offsets / weighted prediction, WPP on (entry points), across-slices filter off.
"""
import sys

def nals(data):
    i, out = 0, []
    starts = []
    while i + 3 <= len(data):
        if data[i:i+3] == b"\0\0\1":
            starts.append(i + 3); i += 3
        else:
            i += 1
    for k, s in enumerate(starts):
        e = starts[k+1] - 3 if k + 1 < len(starts) else len(data)
        nal = data[s:e]
        while nal.endswith(b"\0"):
            nal = nal[:-1]
        out.append(nal)
    return out

def unescape(b):
    out, z = bytearray(), 0
    for x in b:
        if z >= 2 and x == 3:
            z = 0; continue
        out.append(x); z = z + 1 if x == 0 else 0
    return bytes(out)

def escape(b):
    out, z = bytearray(), 0
    for x in b:
        if z >= 2 and x <= 3:
            out.append(3); z = 0
        out.append(x); z = z + 1 if x == 0 else 0
    return bytes(out)

class R:
    def __init__(s, b): s.b, s.p = b, 0
    def u(s, n):
        v = 0
        for _ in range(n):
            v = (v << 1) | ((s.b[s.p >> 3] >> (7 - (s.p & 7))) & 1); s.p += 1
        return v
    def ue(s):
        z = 0
        while s.u(1) == 0: z += 1
        return (1 << z) - 1 + s.u(z)
    def se(s):
        k = s.ue(); return (k + 1) // 2 if k & 1 else -(k // 2)

class W:
    def __init__(s): s.bits = []
    def u(s, v, n): s.bits += [(v >> (n - 1 - i)) & 1 for i in range(n)]
    def ue(s, v):
        v += 1; n = v.bit_length(); s.u(0, n - 1); s.u(v, n)
    def se(s, v): s.ue(2 * v - 1 if v > 0 else -2 * v)
    def align(s):
        s.u(1, 1)
        while len(s.bits) % 8: s.u(0, 1)
    def bytes(s):
        return bytes(int("".join(map(str, s.bits[i:i+8])), 2) for i in range(0, len(s.bits), 8))

def parse(nal):
    t = (nal[0] >> 1) & 63
    rb = unescape(nal[2:]); r = R(rb); h = {"type": t}
    h["first"] = r.u(1)
    if 16 <= t <= 23: r.u(1)
    r.ue()
    h["addr"] = 0 if h["first"] else r.u(3)
    h["slice_type"] = r.ue()
    if t not in (19, 20):
        h["poc"] = r.u(8)
        assert r.u(1) == 0
        neg, pos = r.ue(), r.ue()
        h["rps"] = (neg, pos, [(r.ue(), r.u(1)) for _ in range(neg + pos)])
    if h["slice_type"] != 2:
        h["override"] = r.u(1); assert h["override"] == 0
        if h["slice_type"] == 0: r.u(1)
        h["merge"] = r.ue()
    h["qp_delta"] = r.se()
    n = r.ue(); assert n == 0
    assert r.u(1) == 1
    while r.p % 8: assert r.u(1) == 0
    h["data"] = rb[r.p // 8:]
    return h

def write(h):
    w = W(); t = h["type"]
    w.u(0, 1); w.u(t, 6); w.u(0, 6); w.u(1, 3)
    w.u(h["first"], 1)
    if 16 <= t <= 23: w.u(0, 1)
    w.ue(0)
    if not h["first"]: w.u(h["addr"], 3)
    w.ue(h["slice_type"])
    if t not in (19, 20):
        w.u(h["poc"], 8); w.u(0, 1)
        neg, pos, d = h["rps"]; w.ue(neg); w.ue(pos)
        for a, b in d: w.ue(a); w.u(b, 1)
    if h["slice_type"] != 2:
        w.u(0, 1)
        if h["slice_type"] == 0: w.u(0, 1)
        w.ue(h["merge"])
    w.se(h["qp_delta"]); w.ue(0); w.align()
    raw = w.bytes()
    return raw[:2] + escape(raw[2:] + h["data"])

def pictures(stream):
    params, pics = [], []
    for n in stream:
        t = (n[0] >> 1) & 63
        if t >= 32:
            if not pics: params.append(n)
        else:
            if n[2] & 0x80: pics.append([])
            pics[-1].append(n)
    return params, pics

a_params, a = pictures(nals(open(sys.argv[1], "rb").read()))
_, b = pictures(nals(open(sys.argv[2], "rb").read()))

def from_b(pic, slice_idx, like):
    h = parse(b[pic][slice_idx]); ref = parse(like)
    h.update(type=ref["type"], poc=ref["poc"], rps=ref["rps"])
    assert h["slice_type"] == 2
    return write(h)

out = [a_params, a[0],
       [a[1][0], from_b(1, 1, a[1][0])],
       [from_b(2, 0, a[2][1]), a[2][1]],
       a[3]]
with open(sys.argv[3], "wb") as f:
    for group in out:
        for n in group:
            f.write(b"\0\0\0\1" + n)
