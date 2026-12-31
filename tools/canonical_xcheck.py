from __future__ import annotations

import argparse
import collections
import mmap
import os
import pathlib
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "ref"))

import gguf_reader as G
from gguf_writer import dequantize_q2_0
from load import _dequant_flat

SHARD1 = os.environ.get("HERO_SHARD1") or os.path.join(os.path.dirname(os.path.dirname(REPO)), "Q2_0",
                                                          "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf")

QK = 64
BLOCK_BYTES = 18


def to_s8_q8_0(raw: bytes):
    n = len(raw) // 34
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 34)
    scales = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    codes = np.ascontiguousarray(a[:, 2:34]).view(np.int8).astype(np.int16) + 128
    return codes.astype(np.uint8), scales


def from_s8_q8_0(parts):
    codes, scales = parts
    v = (codes.astype(np.int32) - 128).astype(np.float32)
    return (v * scales[:, None]).reshape(-1)


def to_s4_q4_0(raw: bytes):
    n = len(raw) // 18
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 18)
    scales = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    qs = np.ascontiguousarray(a[:, 2:18])
    codes = np.empty((n, 32), dtype=np.uint8)
    codes[:, 0:16] = qs & 0x0F
    codes[:, 16:32] = qs >> 4
    return codes, scales


def from_s4_q4_0(parts):
    codes, scales = parts
    v = (codes.astype(np.int32) - 8).astype(np.float32)
    return (v * scales[:, None]).reshape(-1)


def get_scale_min_k4(scales, j):
    if j < 4:
        return int(scales[j]) & 63, int(scales[j + 4]) & 63
    return ((int(scales[j + 4]) & 0xF) | ((int(scales[j - 4]) >> 6) << 4),
            (int(scales[j + 4]) >> 4) | ((int(scales[j]) >> 6) << 4))


def to_s4_q4_k(raw: bytes):
    n = len(raw) // 144
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 144)
    d = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    dmin = np.ascontiguousarray(a[:, 2:4]).view(np.float16).astype(np.float32).reshape(-1)
    scb = a[:, 4:16]
    qs = a[:, 16:144]

    scales = np.empty((n, 8), dtype=np.float32)
    offsets = np.empty((n, 8), dtype=np.float32)
    for g in range(8):
        sc = np.array([get_scale_min_k4(scb[i], g)[0] for i in range(n)], dtype=np.float32)
        m = np.array([get_scale_min_k4(scb[i], g)[1] for i in range(n)], dtype=np.float32)
        scales[:, g] = d * sc
        offsets[:, g] = -(dmin * m)

    codes = np.empty((n, 256), dtype=np.uint8)
    for j in range(4):
        blk = qs[:, j * 32:(j + 1) * 32]
        codes[:, j * 64:j * 64 + 32] = blk & 0x0F
        codes[:, j * 64 + 32:j * 64 + 64] = blk >> 4
    return codes, scales, offsets


def from_s4_q4_k(parts):
    codes, scales, offsets = parts
    v = codes.astype(np.float32).reshape(codes.shape[0], 8, 32)
    return (v * scales[:, :, None] + offsets[:, :, None]).reshape(-1)


def unpack_q3_k_scales(sb):
    n = sb.shape[0]
    out = np.empty((n, 16), dtype=np.int32)
    for j in range(4):
        t = sb[:, 8 + j].astype(np.int32)
        lo, hi = sb[:, j].astype(np.int32), sb[:, 4 + j].astype(np.int32)
        out[:, j] = (lo & 0x0F) | ((t & 0x03) << 4)
        out[:, 4 + j] = (hi & 0x0F) | (((t >> 2) & 0x03) << 4)
        out[:, 8 + j] = ((lo >> 4) & 0x0F) | (((t >> 4) & 0x03) << 4)
        out[:, 12 + j] = ((hi >> 4) & 0x0F) | (((t >> 6) & 0x03) << 4)
    return out


def to_s4_q3_k(raw: bytes):
    n = len(raw) // 110
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 110)
    hmask = a[:, 0:32]
    qs = a[:, 32:96]
    sb = a[:, 96:108]
    d = np.ascontiguousarray(a[:, 108:110]).view(np.float16).astype(np.float32).reshape(-1)

    sc6 = unpack_q3_k_scales(sb)
    scales = d[:, None] * (sc6 - 32).astype(np.float32)
    codes = np.empty((n, 256), dtype=np.uint8)
    for half in range(2):
        for j in range(4):
            for sub in range(2):
                g = 8 * half + 2 * j + sub
                base = half * 32 + sub * 16
                c2 = (qs[:, base:base + 16] >> (2 * j)) & 0x03
                m = (hmask[:, sub * 16:sub * 16 + 16] >> (4 * half + j)) & 0x01
                codes[:, g * 16:(g + 1) * 16] = c2 + 4 * m
    return codes, scales


def from_s4_q3_k(parts):
    codes, scales = parts
    v = (codes.astype(np.int32) - 4).astype(np.float32)
    return (v.reshape(-1, 16, 16) * scales[:, :, None]).reshape(-1)


KV_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                        1,   13,  25,  38,  53,  69,  89, 113], dtype=np.float32)


def to_s4_iq4_nl(raw: bytes):
    n = len(raw) // 18
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 18)
    scales = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    qs = np.ascontiguousarray(a[:, 2:18])
    codes = np.empty((n, 32), dtype=np.uint8)
    codes[:, 0:16] = qs & 0x0F
    codes[:, 16:32] = qs >> 4
    return codes, scales


def from_s4_iq4_nl(parts):
    codes, scales = parts
    return (KV_IQ4NL[codes] * scales[:, None]).reshape(-1)


def to_s4_iq4_xs(raw: bytes):
    n = len(raw) // 136
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 136)
    d = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    sh = np.ascontiguousarray(a[:, 2:4]).view(np.uint16).astype(np.int32).reshape(-1)
    sl = a[:, 4:8].astype(np.int32)
    qs = a[:, 8:136]

    ls = np.empty((n, 8), dtype=np.int32)
    for ib in range(8):
        ls[:, ib] = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
    scales = d[:, None] * (ls - 32).astype(np.float32)

    codes = np.empty((n, 256), dtype=np.uint8)
    for ib in range(8):
        blk = qs[:, ib * 16:(ib + 1) * 16]
        codes[:, ib * 32:ib * 32 + 16] = blk & 0x0F
        codes[:, ib * 32 + 16:ib * 32 + 32] = blk >> 4
    return codes, scales


def from_s4_iq4_xs(parts):
    codes, scales = parts
    return (KV_IQ4NL[codes].reshape(-1, 8, 32) * scales[:, :, None]).reshape(-1)


def to_s8_q5_0(raw: bytes):
    n = len(raw) // 22
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 22)
    scales = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    qh = np.ascontiguousarray(a[:, 2:6]).view("<u4").reshape(-1)
    qs = a[:, 6:22]
    j = np.arange(16)
    xh0 = (((qh[:, None] >> j[None, :]) & 1) << 4).astype(np.uint8)
    xh1 = (((qh[:, None] >> (j[None, :] + 16)) & 1) << 4).astype(np.uint8)
    codes = np.empty((n, 32), dtype=np.uint8)
    codes[:, 0:16] = (qs & 0x0F) | xh0
    codes[:, 16:32] = (qs >> 4) | xh1
    return codes, scales


def from_s8_q5_0(parts):
    codes, scales = parts
    v = (codes.astype(np.int32) - 16).astype(np.float32)
    return (v * scales[:, None]).reshape(-1)


def to_s8_q5_k(raw: bytes):
    n = len(raw) // 176
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 176)
    d = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    dmin = np.ascontiguousarray(a[:, 2:4]).view(np.float16).astype(np.float32).reshape(-1)
    scb = a[:, 4:16]
    qh = a[:, 16:48]
    qs = a[:, 48:176]

    scales = np.empty((n, 8), dtype=np.float32)
    offsets = np.empty((n, 8), dtype=np.float32)
    for g in range(8):
        sc = np.array([get_scale_min_k4(scb[i], g)[0] for i in range(n)], dtype=np.float32)
        m = np.array([get_scale_min_k4(scb[i], g)[1] for i in range(n)], dtype=np.float32)
        scales[:, g] = d * sc
        offsets[:, g] = -(dmin * m)

    codes = np.empty((n, 256), dtype=np.uint8)
    for j in range(4):
        blk = qs[:, j * 32:(j + 1) * 32]
        u1, u2 = 1 << (2 * j), 2 << (2 * j)
        lo = (blk & 0x0F) + np.where(qh & u1, 16, 0).astype(np.uint8)
        hi = (blk >> 4) + np.where(qh & u2, 16, 0).astype(np.uint8)
        codes[:, j * 64:j * 64 + 32] = lo
        codes[:, j * 64 + 32:j * 64 + 64] = hi
    return codes, scales, offsets


def from_s8_q5_k(parts):
    codes, scales, offsets = parts
    v = codes.astype(np.float32).reshape(codes.shape[0], 8, 32)
    return (v * scales[:, :, None] + offsets[:, :, None]).reshape(-1)


def to_s8_q6_K(raw: bytes):
    n = len(raw) // 210
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, 210)
    ql = a[:, 0:128]
    qh = a[:, 128:192]
    sc = a[:, 192:208].view(np.int8)
    d = np.ascontiguousarray(a[:, 208:210]).view(np.float16).astype(np.float32).reshape(-1)

    scales = d[:, None] * sc.astype(np.float32)

    codes = np.empty((n, 256), dtype=np.uint8)
    for half in range(2):
        qlb = ql[:, half * 64:(half + 1) * 64]
        qhb = qh[:, half * 32:(half + 1) * 32]
        quads = [(qlb[:, 0:32] & 0x0F, 0), (qlb[:, 32:64] & 0x0F, 2),
                 (qlb[:, 0:32] >> 4, 4), (qlb[:, 32:64] >> 4, 6)]
        for qidx, (nib, sh) in enumerate(quads):
            seg = nib | (((qhb >> sh) & 0x03) << 4)
            codes[:, half * 128 + qidx * 32: half * 128 + qidx * 32 + 32] = seg
    return codes, scales


def from_s8_q6_K(parts):
    codes, scales = parts
    v = (codes.astype(np.int32) - 32).astype(np.float32)
    return (v.reshape(-1, 16, 16) * scales[:, :, None]).reshape(-1)


MAPPINGS_HEADER = None


def to_p32_f32(raw: bytes):
    v = np.frombuffer(raw, dtype="<f4")
    return v, np.ones(len(v), dtype=np.float32)


def from_p32_f32(parts):
    return parts[0]


def to_p32_bf16(raw: bytes):
    v = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return v.view(np.float32), np.ones(len(v), dtype=np.float32)


def from_p32_bf16(parts):
    return parts[0]


def to_p16_f16(raw: bytes):
    return np.frombuffer(raw, dtype="<f2"), np.ones(len(raw) // 2, dtype=np.float32)


def from_p16_f16(parts):
    return parts[0].astype(np.float32)


Mapping = collections.namedtuple(
    "Mapping", "enc dec block_bytes block_elems group_elems form codebook code_bias has_offset")

def to_s2(raw: bytes):
    n = len(raw) // BLOCK_BYTES
    a = np.frombuffer(raw, dtype=np.uint8).reshape(n, BLOCK_BYTES)
    scales = np.ascontiguousarray(a[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1)
    qb = a[:, 2:BLOCK_BYTES]
    codes = np.empty((n, QK), dtype=np.uint8)
    for t in range(4):
        codes[:, t::4] = (qb >> (2 * t)) & 0x03
    return np.ascontiguousarray(codes), scales


def from_s2(parts):
    codes, scales = parts
    v = (codes.astype(np.int32) - 1).astype(np.float32)
    return (v.reshape(-1, QK) * scales[:, None]).reshape(-1)


MAPPINGS = {
    "Q2_0":   Mapping(to_s2,         from_s2,         18,  64,  64, "S2",  None,     -1, False),
    "Q3_K":   Mapping(to_s4_q3_k,    from_s4_q3_k,    110, 256, 16, "S4",  None,     -4, False),
    "Q4_0":   Mapping(to_s4_q4_0,    from_s4_q4_0,    18,  32,  32, "S4",  None,     -8, False),
    "Q4_K":   Mapping(to_s4_q4_k,    from_s4_q4_k,    144, 256, 32, "S4",  None,      0, True),
    "Q5_0":   Mapping(to_s8_q5_0,    from_s8_q5_0,    22,  32,  32, "S8",  None,    -16, False),
    "Q5_K":   Mapping(to_s8_q5_k,    from_s8_q5_k,    176, 256, 32, "S8",  None,      0, True),
    "Q6_K":   Mapping(to_s8_q6_K,    from_s8_q6_K,    210, 256, 16, "S8",  None,    -32, False),
    "Q8_0":   Mapping(to_s8_q8_0,    from_s8_q8_0,    34,  32,  32, "S8",  None,   -128, False),
    "IQ4_NL": Mapping(to_s4_iq4_nl,  from_s4_iq4_nl,  18,  32,  32, "S4",  "IQ4NL",   0, False),
    "IQ4_XS": Mapping(to_s4_iq4_xs,  from_s4_iq4_xs,  136, 256, 32, "S4",  "IQ4NL",   0, False),
    "F32":    Mapping(to_p32_f32,    from_p32_f32,     4,   1,   1, "P32", None,      0, False),
    "BF16":   Mapping(to_p32_bf16,   from_p32_bf16,    2,   1,   1, "P32", None,      0, False),
    "F16":    Mapping(to_p16_f16,    from_p16_f16,     2,   1,   1, "P16", None,      0, False),
}


def reference_values(tname: str, raw: bytes):
    buf = np.frombuffer(raw, dtype=np.uint8)
    if tname in ("F32", "F16", "BF16"):
        from gguf import quants, GGMLQuantizationType as Q
        return np.asarray(quants.dequantize(buf, Q[tname]), dtype=np.float32)
    return np.asarray(_dequant_flat(tname, buf), dtype=np.float32)


def reference_name(tname: str) -> str:
    return "project (Q2_0 decoder) - SELF-CONSISTENCY, oracle-backed by dequant_xcheck" \
        if tname == "Q2_0" else "gguf-py"


def open_shard(path):
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    return mm, mm.size()


def data_section_offset(f, filelen: int) -> int:
    return filelen - max(x.offset + (x.expected_bytes() or 0) for x in f.tensors)


def run_full(args) -> int:
    f = G.GGUFFile(pathlib.Path(args.gguf))
    head, filelen = open_shard(args.gguf)
    data_off = data_section_offset(f, filelen)
    print("shard %s: %d tensors, data at byte %d" % (args.gguf, len(f.tensors), data_off))

    by_type = collections.defaultdict(list)
    want = {s.strip() for s in args.types.split(",")}
    si, sn = (int(x) for x in args.split.split("/"))
    if not 0 <= si < sn:
        print("--split %s: need 0 <= I < N" % args.split)
        return 2
    for idx, t in enumerate(f.tensors):
        if idx % sn == si:
            by_type[t.type_name].append(t)
    if sn > 1:
        print("split %d/%d: %d of %d tensors in this process"
              % (si, sn, sum(len(v) for v in by_type.values()), len(f.tensors)))
    for tn in sorted(by_type):
        if tn not in MAPPINGS:
            print("  %-8s %5d tensors  NO MAPPING - not covered" % (tn, len(by_type[tn])))
        elif tn not in want:
            print("  %-8s %5d tensors  EXCLUDED by --types" % (tn, len(by_type[tn])))

    total_t = total_b = total_bad = 0
    ok = True
    for tname in sorted(by_type):
        if tname not in MAPPINGS or tname not in want:
            continue
        m = MAPPINGS[tname]
        nblocks_sec = max(1, args.chunk // m.block_bytes)
        n_t = n_b = n_bad = 0
        t0 = time.time()
        seen = collections.Counter()
        for t in by_type[tname]:
            if t.elements % m.block_elems:
                print("  %-34s %d elements not a multiple of %d - SKIPPED" % (t.name, t.elements, m.block_elems))
                ok = False
                continue
            nb = t.elements // m.block_elems
            base = data_off + t.offset
            first_bad = None
            for s in range(0, nb, nblocks_sec):
                cnt = min(nblocks_sec, nb - s)
                raw = head[base + s * m.block_bytes: base + (s + cnt) * m.block_bytes]
                if len(raw) != cnt * m.block_bytes:
                    print("  %-34s SHORT READ at block %d - instrument error" % (t.name, s))
                    ok = False
                    break
                ref = reference_values(tname, raw)
                got = m.dec(m.enc(raw))
                if ref.shape != got.shape:
                    print("  %-34s SHAPE %s vs %s - instrument error" % (t.name, ref.shape, got.shape))
                    ok = False
                    break
                ne = np.nonzero(ref != got)[0]
                n_b += cnt
                if ne.size:
                    n_bad += ne.size
                    if first_bad is None:
                        first_bad = (s + int(ne[0]) // m.block_elems, int(ne[0]))
                if args.branches:
                    codes = m.enc(raw)[0]
                    seen["code_hi=%d" % int(codes.max())] += 1
                    seen["code_lo=%d" % int(codes.min())] += 1
            n_t += 1
            if first_bad is not None:
                print("  %-34s FIRST MISMATCH at block %d element %d" % (t.name, first_bad[0], first_bad[1]))
                ok = False
        dt = time.time() - t0
        total_t += n_t
        total_b += n_b
        total_bad += n_bad
        print("  %-8s %5d tensors %9d blocks  %s  %6.1fs  ref=%s"
              % (tname, n_t, n_b, "BIT-EXACT" if not n_bad else "*** %d BAD ***" % n_bad, dt,
                 reference_name(tname)))
        if args.branches and seen:
            print("           branch reach: %s" % "  ".join("%s x%d" % kv for kv in sorted(seen.items())))
    print()
    print("P1.T3 full: %d tensors, %d blocks, %d mismatched elements" % (total_t, total_b, total_bad))
    print("tools/canonical_xcheck.py --full " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=SHARD1)
    ap.add_argument("--types", default=",".join(MAPPINGS),
                    help="source types to test, one mapping each; default is every mapped type")
    ap.add_argument("--tensors", type=int, default=2, help="tensors per type")
    ap.add_argument("--blocks", type=int, default=2048, help="blocks per tensor")
    ap.add_argument("--full", action="store_true",
                    help="P1.T3 over every block of every tensor (overrides --tensors/--blocks)")
    ap.add_argument("--chunk", type=int, default=64 << 20, help="bytes of source per streaming step")
    ap.add_argument("--branches", action="store_true", help="report code range reached per type")
    ap.add_argument("--split", default="0/1",
                    help="I/N: process only tensors whose index %% N == I, so N processes can share the "
                         "work.  Q2_0's reference is a pure-Python loop at ~1.7 MB/s and Q2_0 is 34 GB of "
                         "the shard, so the full run is single-core-bound and worth splitting.")
    args = ap.parse_args()
    if args.full:
        return run_full(args)

    f = G.GGUFFile(pathlib.Path(args.gguf))
    print("shard: %d tensors" % len(f.tensors))
    head, filelen = open_shard(args.gguf)
    data_off = data_section_offset(f, filelen)
    print("data section starts at byte %d (file %d bytes)" % (data_off, filelen))

    ok = True
    covered = 0
    for tname in args.types.split(","):
        tname = tname.strip()
        if tname not in MAPPINGS:
            print("  %s: NO MAPPING in this tool yet" % tname)
            continue
        m = MAPPINGS[tname]
        tensors = [t for t in f.tensors if t.type_name == tname]
        covered += len(tensors)
        print()
        print("--- %s -> %s  codebook=%s bias=%d offset=%s  group=%d  (%d tensors in the shard) ---"
              % (tname, m.form, m.codebook or "affine", m.code_bias, m.has_offset,
                 m.group_elems, len(tensors)))
        for t in tensors[: args.tensors]:
            if t.elements % m.block_elems:
                print("  %-34s %d elements is not a whole number of %d-element blocks - SKIPPED"
                      % (t.name, t.elements, m.block_elems))
                continue
            want = min(args.blocks, t.elements // m.block_elems) * m.block_bytes
            byte_off = data_off + t.offset
            raw = head[byte_off: byte_off + want]
            if len(raw) < want:
                print("  %-34s SHORT READ (%d of %d) - instrument error" % (t.name, len(raw), want))
                ok = False
                continue
            ref = reference_values(tname, raw)
            parts = m.enc(raw)
            got = m.dec(parts)
            if ref.shape != got.shape:
                print("  %-34s SHAPE %s ref vs %s got - instrument error" % (t.name, ref.shape, got.shape))
                ok = False
                continue
            same = np.array_equal(ref, got)
            d = np.abs(ref.astype(np.float64) - got.astype(np.float64))
            print("  %-34s %6d blocks  %s   max|d| %.3e"
                  % (t.name, want // m.block_bytes, "BIT-EXACT" if same else "*** MISMATCH ***", d.max()))
            if not same:
                bad = np.nonzero(ref != got)[0]
                print("      first differing element %d: ref %r got %r" % (bad[0], ref[bad[0]], got[bad[0]]))
                ok = False
            if m.block_elems <= 256:
                vals = np.unique(got[: m.block_elems])
                print("      first block's value set: %s" % np.array2string(vals, precision=6))
    print()
    print("mapped types cover %d of %d tensors in this shard" % (covered, len(f.tensors)))
    print("tools/canonical_xcheck.py " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
