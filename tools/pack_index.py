from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FILE_ID = {"dense.bin": 0, "embd.bin": 1, "experts.bin": 2}
VERBATIM, BF16_IN_F32, F32_COPY, F16_IN_F32 = 0, 1, 2, 3

ACT_Q8_0, ACT_Q8_K = 0, 1
VDT = {
    "Q2_0": ACT_Q8_0, "Q4_0": ACT_Q8_0, "Q5_0": ACT_Q8_0, "Q8_0": ACT_Q8_0, "IQ4_NL": ACT_Q8_0,
    "Q3_K": ACT_Q8_K, "Q4_K": ACT_Q8_K, "Q5_K": ACT_Q8_K, "Q6_K": ACT_Q8_K, "IQ4_XS": ACT_Q8_K,
}

PLANE_KEYS = ("codes", "scales", "offsets")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="pack/full")
    ap.add_argument("-o", "--out", default=None, help="default: <pack>/index.txt")
    args = ap.parse_args()
    out_path = args.out or os.path.join(args.pack, "index.txt")

    with open(os.path.join(args.pack, "manifest.json"), "r", encoding="utf-8") as fh:
        man = json.load(fh)
    align = int(man.get("align", 64))

    def align_up(n: int) -> int:
        return (n + align - 1) // align * align

    rows = []
    dst = 0
    n_reduced = 0
    saved = 0
    widened = 0
    n_widened = 0
    kinds: dict[int, int] = {}
    for name, v in man["tensors"].items():
        f = v.get("file")
        if f not in FILE_ID:
            print("unknown file %r for %s" % (f, name), file=sys.stderr)
            return 1
        shape = v.get("shape") or [0, 0]
        ne0 = int(shape[0]) if len(shape) > 0 else 0
        ne1 = int(shape[1]) if len(shape) > 1 else 0
        elems = int(v.get("elements", 0))
        st = v.get("source_type") or "?"

        codes_bytes = scales_bytes = offset_bytes = 0
        scales_fp16 = 0
        widen_here = 0
        act_kind = ACT_Q8_0
        if "values" in v:
            src_off = int(v["values"]["offset"])
            src_bytes = int(v["values"]["bytes"])
        else:
            planes = [k for k in PLANE_KEYS if isinstance(v.get(k), dict)]
            lo = min(int(v[k]["offset"]) for k in planes)
            hi = max(int(v[k]["offset"]) + int(v[k].get("bytes", 0)) for k in planes)
            src_off, src_bytes = lo, hi - lo

            expect = src_off
            for k in PLANE_KEYS:
                if k not in planes:
                    continue
                if int(v[k]["offset"]) != expect:
                    print("%s: plane %r starts at %d but %d was expected - planes are not contiguous"
                          % (name, k, int(v[k]["offset"]), expect), file=sys.stderr)
                    return 1
                expect += int(v[k].get("bytes", 0))
            if expect != src_off + src_bytes:
                print("%s: plane span %d does not end at %d" % (name, expect, src_off + src_bytes),
                      file=sys.stderr)
                return 1

            if v.get("has_offset") and "offsets" not in planes:
                print("%s says has_offset but has no `offsets` plane (found %s)" % (name, planes),
                      file=sys.stderr)
                return 1

            act_kind = VDT.get(st, ACT_Q8_0)
            code_bits = int(v.get("code_bits") or 0)
            group_elems = int(v.get("group_elems") or 0)
            if code_bits == 0 or group_elems == 0:
                print("%s: a quantized tensor with code_bits=%d group_elems=%d" % (name, code_bits, group_elems),
                      file=sys.stderr)
                return 1
            if ne0 % group_elems:
                print("%s: ne0 %d is not a multiple of group_elems %d" % (name, ne0, group_elems),
                      file=sys.stderr)
                return 1
            n_groups = ne0 // group_elems
            codes_bytes = elems * code_bits // 8
            scales_fp16 = 1 if v.get("scales_fp16") else 0
            offs_fp16 = 1 if v.get("offsets_fp16") else 0
            scales_bytes = ne1 * n_groups * 4
            offset_bytes = ne1 * n_groups * 4 if v.get("has_offset") else 0
            src_planes = (codes_bytes
                          + ne1 * n_groups * (2 if scales_fp16 else 4)
                          + (ne1 * n_groups * (2 if offs_fp16 else 4) if v.get("has_offset") else 0))
            if src_planes != int(v["codes"]["bytes"]) + int(v["scales"]["bytes"]) \
                    + int(v.get("offsets", {}).get("bytes", 0)):
                print("%s: derived planes %d disagree with the manifest's own plane bytes %d"
                      % (name, src_planes, int(v["codes"]["bytes"]) + int(v["scales"]["bytes"])
                         + int(v.get("offsets", {}).get("bytes", 0))), file=sys.stderr)
                return 1
            if src_planes != src_bytes:
                print("%s: derived planes %d do not fill the span %d" % (name, src_planes, src_bytes),
                      file=sys.stderr)
                return 1
            if scales_fp16:
                widen_here = scales_bytes - ne1 * n_groups * 2
                widened += widen_here
                n_widened += 1

        vf = bool(v.get("values_fp16"))
        if st == "BF16":
            kind = BF16_IN_F32
            dst_bytes = elems * 2
            saved += src_bytes - dst_bytes
            n_reduced += 1
        elif st == "F16" and not vf:
            kind = F16_IN_F32
            dst_bytes = elems * 2
            saved += src_bytes - dst_bytes
            n_reduced += 1
        elif st == "F16":
            kind = VERBATIM
            dst_bytes = src_bytes
        elif st == "F32":
            kind = F32_COPY
            dst_bytes = elems * 4
        else:
            kind = VERBATIM
            dst_bytes = codes_bytes + scales_bytes + offset_bytes
            if dst_bytes != src_bytes + widen_here:
                print("%s: engine form %d != pack %d + widening %d" % (name, dst_bytes, src_bytes, widen_here),
                      file=sys.stderr)
                return 1

        cb = v.get("codebook")
        rows.append((name, FILE_ID[f], kind, src_off, src_bytes, dst, dst_bytes, ne0, ne1,
                     int(v.get("code_bits") or 0), int(v.get("code_bias") or 0),
                     int(v.get("group_elems") or 0), 1 if cb == "IQ4NL" else 0,
                     1 if v.get("has_offset") else 0,
                     codes_bytes, scales_bytes, offset_bytes, scales_fp16, act_kind))
        dst = align_up(dst + dst_bytes)
        kinds[kind] = kinds.get(kind, 0) + 1

    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# hero pack index v3  --  generated by tools/pack_index.py; do not hand-edit\n")
        fh.write("# align %d pool %d tensors %d\n" % (align, dst, len(rows)))
        fh.write("# name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias "
                 "group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind\n")
        for r in rows:
            fh.write("%s %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n" % r)

    names = {VERBATIM: "VERBATIM", BF16_IN_F32: "BF16_IN_F32", F32_COPY: "F32", F16_IN_F32: "F16_IN_F32"}
    print("%s: %d tensors, engine pool %d B (%.3f GiB)" % (out_path, len(rows), dst, dst / 2**30))
    for k in sorted(kinds):
        print("   kind %-12s %4d tensors" % (names[k], kinds[k]))
    print("   %d tensors re-rounded to 16 bits, saving %d B (%.3f GiB)"
          % (n_reduced, saved, saved / 2**30))
    print("   %d tensors widened fp16 scales -> f32, costing %d B (%.3f GiB)"
          % (n_widened, widened, widened / 2**30))
    print("   compare with tools/pack_budget.py: the pack's dense+embd engine figure should match this pool")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
