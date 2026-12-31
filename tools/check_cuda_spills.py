import argparse
import csv
import os
import re
import shutil
import subprocess
import sys

ALLOWED = {
    "q36k::k_route_group": {"sm_86": (32, 0)},
    "hero::kernels::native_down_amd_kernel": {"sm_120": (8, 0)},
    "hero::kernels::native_gu_amd_kernel": {"sm_120": (16, 0)},
    "hero::kernels::native_gu_fused_kernel": {"sm_120": (8, 0), "sm_86": (8, 0)},
    "hero::kernels::native_gu_lds_kernel": {"sm_120": (8, 0), "sm_86": (8, 0)},
    "hero::kernels::route_resident_k": {"sm_86": (40, 0)},
    "hero::kernels::{anonymous}::attn_chunk_kernel": {"sm_86": (384, 0)},
    "hero::kernels::{anonymous}::attn_chunk_kernel_pre75": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::attn_chunk_slots_kernel": {"sm_86": (384, 0)},
    "hero::kernels::{anonymous}::block_scores_rows_kernel": {"sm_120": (8, 0)},
    "hero::kernels::{anonymous}::block_scores_simt_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::block_topk_reg_kernel": {"sm_120": (88, 0), "sm_86": (96, 0)},
    "hero::kernels::{anonymous}::copy_kernel": {"sm_120": (88, 0), "sm_86": (88, 0)},
    "hero::kernels::{anonymous}::dequant_gu_kernel": {"sm_120": (16, 0), "sm_86": (16, 0)},
    "hero::kernels::{anonymous}::dequant_kernel": {"sm_120": (128, 0), "sm_86": (64, 0)},
    "hero::kernels::{anonymous}::expdec_down_kernel": {"sm_120": (136, 0), "sm_86": (272, 0)},
    "hero::kernels::{anonymous}::expdec_gu_kernel": {"sm_120": (112, 0), "sm_86": (56, 0)},
    "hero::kernels::{anonymous}::gdn_step_commit_kernel": {"sm_120": (8, 0), "sm_86": (8, 0)},
    "hero::kernels::{anonymous}::gdn_step_norm_multi_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::gemm8_kernel": {"sm_120": (136, 0), "sm_86": (104, 0)},
    "hero::kernels::{anonymous}::gr_down_kernel": {"sm_120": (16, 0)},
    "hero::kernels::{anonymous}::gr_down_multi_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::gr_down_q8_fast_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::gr_down_q8_kernel": {"sm_86": (16, 0)},
    "hero::kernels::{anonymous}::gr_down_staged_kernel": {"sm_120": (8, 0), "sm_86": (16, 0)},
    "hero::kernels::{anonymous}::gr_down_v3_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::gr_up75_kernel": {"sm_120": (16, 0)},
    "hero::kernels::{anonymous}::gr_up_q8_fast_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::gr_up_v3_kernel": {"sm_120": (8, 0)},
    "hero::kernels::{anonymous}::native_down_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::native_down_multi_kernel": {"sm_120": (48, 0), "sm_86": (64, 0)},
    "hero::kernels::{anonymous}::native_gu_kernel": {"sm_120": (8, 0), "sm_86": (8, 0)},
    "hero::kernels::{anonymous}::native_gu_multi_kernel": {"sm_120": (112, 0), "sm_86": (144, 0)},
    "hero::kernels::{anonymous}::native_gu_swiglu_kernel": {"sm_120": (72, 0), "sm_86": (8, 0)},
    "hero::kernels::{anonymous}::native_mmvq_il_kernel": {"sm_120": (24, 0)},
    "hero::kernels::{anonymous}::pair_kernel": {"sm_120": (16, 0), "sm_86": (16, 0)},
    "hero::kernels::{anonymous}::prompt_attn_i8v3_kernel": {"sm_120": (40, 0)},
    "hero::kernels::{anonymous}::prompt_attn_kernel": {"sm_86": (8, 0)},
    "hero::kernels::{anonymous}::rope_table_kernel": {"sm_120": (32, 0), "sm_86": (32, 0)},
    "hero::kernels::{anonymous}::route": {"sm_86": (64, 0)},
    "hero::kernels::{anonymous}::route_multi": {"sm_86": (64, 0)},
    "hero::kernels::{anonymous}::route_prior_k": {"sm_86": (64, 0)},
    "hero::kernels::{anonymous}::route_topk": {"sm_86": (32, 0)},
    "hero::kernels::{anonymous}::s26_gu_l_kernel": {"sm_120": (32, 0), "sm_86": (32, 0)},
    "hero::kernels::{anonymous}::s27_down_kernel": {"sm_86": (16, 0)},
    "hero::kernels::{anonymous}::s27_gu_kernel": {"sm_120": (32, 0), "sm_86": (32, 0)},
    "hero::prefill::fused::{anonymous}::native_kernel": {"sm_120": (32, 0), "sm_86": (32, 0)},
    "hero::prefill::{anonymous}::gr_write_cvec_norm_rs_kernel": {"sm_86": (40, 0)},
    "hero::prefill::{anonymous}::gr_write_norm_rs_kernel": {"sm_86": (40, 0)},
    "hero::prefill::{anonymous}::rope_kernel": {"sm_120": (32, 0), "sm_86": (32, 0)},
    "hero::prefill::{anonymous}::route_kernel": {"sm_86": (64, 0)},
    "{anonymous}::k_attn_prep": {"sm_120": (32, 0), "sm_86": (32, 0)},
}


def kernel_key(demangled):
    s = demangled.replace("(anonymous namespace)", "{anonymous}").replace("<unnamed>", "{anonymous}")
    depth, cut = 0, len(s)
    for i, c in enumerate(s):
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == "(" and depth == 0:
            cut = i
            break
    out, depth = [], 0
    for c in s[:cut]:
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif depth == 0:
            out.append(c)
    s = "".join(out).strip()
    return s.split()[-1] if s else demangled


def vendored(key):
    return "::" not in key


def find_tools(cuobjdump_hint):
    exe = ".exe" if os.name == "nt" else ""
    cuobjdump = cuobjdump_hint if cuobjdump_hint and os.access(cuobjdump_hint, os.X_OK) else shutil.which("cuobjdump")
    if cuobjdump is None:
        return None, None
    for cand in (os.path.join(os.path.dirname(cuobjdump), "cu++filt" + exe), shutil.which("cu++filt"),
                 shutil.which("c++filt")):
        if cand and os.access(cand, os.X_OK):
            return cuobjdump, cand
    return cuobjdump, None


def resource_usage(cuobjdump, path):
    run = subprocess.run([cuobjdump, "--dump-resource-usage", path], capture_output=True, text=True)
    if run.returncode != 0:
        print("check_cuda_spills: cuobjdump failed on %s:\n%s" % (path, (run.stderr or run.stdout).strip()[:2000]))
        return None
    rows, obj, sm, elf, func = [], os.path.basename(path), None, False, None
    for line in run.stdout.splitlines():
        s = line.strip()
        m = re.match(r"^member .*:([^:]+):$", s)
        if m:
            obj, sm, elf, func = m.group(1), None, False, None
            continue
        if s.startswith("Fatbin elf code:"):
            elf = True
            continue
        if s.startswith("Fatbin ptx code:"):
            elf = False
            continue
        m = re.match(r"^arch = (\S+)$", s)
        if m:
            sm = m.group(1)
            continue
        m = re.match(r"^Function (\S+):$", s)
        if m and elf:
            func = m.group(1)
            continue
        if func is not None and s.startswith("REG:"):
            cols = {k: int(v) for k, v in re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", s)}
            rows.append((obj, sm, func, cols))
            func = None
    return rows


def demangle(demangler, names):
    if demangler is None:
        print("check_cuda_spills: no demangler (cu++filt beside cuobjdump, or cu++filt / c++filt on PATH)")
        return None
    if not names:
        return {}
    run = subprocess.run([demangler], input="\n".join(names) + "\n", capture_output=True, text=True)
    out = run.stdout.splitlines()
    if run.returncode != 0:
        print("check_cuda_spills: %s exited %d:\n%s" % (demangler, run.returncode,
                                                        (run.stderr or run.stdout).strip()[:2000]))
        return None
    if len(out) != len(names):
        print("check_cuda_spills: %s printed %d lines for %d names" % (demangler, len(out), len(names)))
        return None
    blank = [n for n, d in zip(names, out) if not d.strip()]
    if blank:
        print("check_cuda_spills: %s printed a blank name for %d of %d names, e.g. %s" % (demangler, len(blank), len(names),
                                                                                    blank[0][:160]))
        return None
    stuck = [n for n, d in zip(names, out) if n.startswith("_Z") and d.strip() == n]
    if stuck:
        print("check_cuda_spills: %s left %d of %d names mangled, e.g. %s" % (demangler, len(stuck), len(names),
                                                                             stuck[0][:160]))
        return None
    return dict(zip(names, out))


def check(path, rows, names):
    archs = sorted({sm for _, sm, _, _ in rows})
    gated = [(obj, sm, func, cols) for obj, sm, func, cols in rows if not vendored(kernel_key(names[func]))]
    held, bad = 0, []
    for obj, sm, func, cols in gated:
        stack, local = cols.get("STACK", 0), cols.get("LOCAL", 0)
        if stack == 0 and local == 0:
            continue
        held += 1
        allow = ALLOWED.get(kernel_key(names[func]), {}).get(sm)
        if allow is None:
            why = "not in ALLOWED"
        elif stack > allow[0] or local > allow[1]:
            why = "over its allowance STACK %d LOCAL %d" % allow
        else:
            continue
        bad.append((names[func], sm, stack, local, why, obj))
    print("check_cuda_spills: %s: %d kernels on %s (%d entries; %d vendored ggml entries skipped), %d use stack / "
          "local memory, %d not allowed" % (path, len({f for _, _, f, _ in gated}), ", ".join(archs), len(gated),
                                           len(rows) - len(gated), held, len(bad)))
    for name, sm, stack, local, why, obj in bad:
        print("  VIOLATION %s %s: STACK %d LOCAL %d (%s) [%s]" % (name[:160], sm, stack, local, why, obj))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("library", nargs="+", help="a static library, object, shared library or executable with SASS")
    ap.add_argument("--list", action="store_true", help="print every kernel on every sm_ as CSV, judge nothing")
    ap.add_argument("--cuobjdump", help="the toolkit's cuobjdump (default: on PATH)")
    a = ap.parse_args()
    cuobjdump, demangler = find_tools(a.cuobjdump)
    if cuobjdump is None:
        print("check_cuda_spills: cuobjdump not found (put the CUDA toolkit's bin/ on PATH, or pass --cuobjdump)")
        return 77
    if demangler is None:
        print("check_cuda_spills: no demangler found (cu++filt beside %s, or cu++filt / c++filt on PATH)" % cuobjdump)
        return 77
    for lib in a.library:
        if not os.path.exists(lib):
            print("check_cuda_spills: %s does not exist" % lib)
            return 77
    out = csv.writer(sys.stdout, lineterminator="\n") if a.list else None
    if out:
        out.writerow(["library", "object", "sm", "reg", "stack", "local", "shared", "kernel", "mangled", "gated"])
    rc = 0
    for lib in a.library:
        rows = resource_usage(cuobjdump, lib)
        if rows is None:
            return 77
        if not rows:
            print("check_cuda_spills: %s: no SASS entry function found (not a CUDA library, or cuobjdump's format "
                  "changed)" % lib)
            return 77
        names = demangle(demangler, sorted({f for _, _, f, _ in rows}))
        if names is None:
            return 77
        if out:
            for obj, sm, func, cols in rows:
                out.writerow([os.path.basename(lib), obj, sm, cols.get("REG", 0), cols.get("STACK", 0),
                              cols.get("LOCAL", 0), cols.get("SHARED", 0), names[func], func,
                              0 if vendored(kernel_key(names[func])) else 1])
        else:
            rc = max(rc, check(lib, rows, names))
    return rc


if __name__ == "__main__":
    sys.exit(main())
