from __future__ import annotations

import contextlib
import io
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_cuda_spills as CS

MANGLED = "_ZN6hero7kernels10test_spillEv"
DEMANGLED = "void hero::kernels::test_spill()"
ROWS = [("test.cu.o", "sm_86", MANGLED, {"REG": 32, "STACK": 64, "LOCAL": 0})]


def demangler(d, body):
    p = Path(d, "filt")
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = fn(*args)
    return rc, out.getvalue()


def run_main(d, filt, lib_rows=ROWS, argv=()):
    lib = Path(d, "libhero_kernels.a")
    lib.write_bytes(b"")
    with mock.patch.object(CS, "find_tools", return_value=("cuobjdump", filt)), \
         mock.patch.object(CS, "resource_usage", return_value=lib_rows), \
         mock.patch.object(sys, "argv", ["check_cuda_spills.py", *argv, str(lib)]):
        return quiet(CS.main)


class Classification(unittest.TestCase):
    def test_a_spilling_hero_kernel_is_a_violation(self):
        rc, out = quiet(CS.check, "x.a", ROWS, {MANGLED: DEMANGLED})
        self.assertEqual(rc, 1)
        self.assertIn("not in ALLOWED", out)

    def test_the_shipped_table_allows_its_own_measurements_and_a_lowered_allowance_fails(self):
        mangled = "_ZN6hero7kernels12_GLOBAL__N_113rope_table_kernelEPKiifPf"
        demangled = "hero::kernels::(anonymous namespace)::rope_table_kernel(int const*, int, float, float*)"
        rows = [("dflash2.cu.o", "sm_86", mangled, {"REG": 16, "STACK": 32, "LOCAL": 0})]
        rc, out = quiet(CS.check, "x.a", rows, {mangled: demangled})
        self.assertEqual(rc, 0, out)
        key = "hero::kernels::{anonymous}::rope_table_kernel"
        self.assertEqual(CS.ALLOWED[key]["sm_86"], (32, 0))
        with mock.patch.dict(CS.ALLOWED, {key: {"sm_86": (16, 0)}}):
            rc, out = quiet(CS.check, "x.a", rows, {mangled: demangled})
        self.assertEqual(rc, 1)
        self.assertIn("over its allowance STACK 16 LOCAL 0", out)

    def test_a_vendored_ggml_kernel_is_skipped_and_counted(self):
        rows = [("mmq.cu.o", "sm_86", "_Z9mul_mat_qILi2ELi8EEvPKvS1_PfRiiiiii", {"REG": 128, "STACK": 64})]
        rc, out = quiet(CS.check, "x.a", rows, {rows[0][2]: "void mul_mat_q<2, 8>(void const*, void const*, float*, int&, int, int, int, int, int)"})
        self.assertEqual(rc, 0)
        self.assertIn("1 vendored ggml entries skipped", out)


class Demangling(unittest.TestCase):

    def test_no_demangler_is_not_a_pass(self):
        rc, out = quiet(CS.demangle, None, [MANGLED])
        self.assertIsNone(rc)
        with tempfile.TemporaryDirectory() as d:
            lib = Path(d, "libhero_kernels.a")
            lib.write_bytes(b"")
            with mock.patch.object(CS, "find_tools", return_value=("cuobjdump", None)), \
                 mock.patch.object(CS, "resource_usage", side_effect=AssertionError("read a library with no demangler")), \
                 mock.patch.object(sys, "argv", ["check_cuda_spills.py", str(lib)]):
                rc, out = quiet(CS.main)
        self.assertEqual(rc, 77)
        self.assertIn("no demangler", out)

    def test_a_demangler_that_exits_nonzero_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat >/dev/null; echo 'no such tool' >&2; exit 3")
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 77)
        self.assertIn("exited 3", out)
        self.assertNotIn("not allowed", out)

    def test_a_demangler_that_prints_the_wrong_number_of_lines_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat >/dev/null; exit 0")
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 77)
        self.assertIn("printed 0 lines for 1 names", out)

    def test_a_demangler_that_hands_a_mangled_name_back_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat")
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
            rc_list, _ = run_main(d, filt, argv=["--list"])
        self.assertEqual(rc, 77)
        self.assertEqual(rc_list, 77)
        self.assertIn("left 1 of 1 names mangled", out)

    def test_a_demangler_that_prints_a_blank_name_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "while read -r n; do echo; done")
            self.assertIsNone(quiet(CS.demangle, filt, [MANGLED])[0])
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 77)
        self.assertIn("printed a blank name for 1 of 1 names", out)
        self.assertNotIn("VIOLATION", out)

    def test_an_unmangled_name_may_come_back_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "cat")
            names, _ = quiet(CS.demangle, filt, ["plain_c_kernel"])
        self.assertEqual(names, {"plain_c_kernel": "plain_c_kernel"})

    def test_a_working_demangler_reaches_the_verdict(self):
        with tempfile.TemporaryDirectory() as d:
            filt = demangler(d, "while read -r n; do echo '%s'; done" % DEMANGLED)
            rc, out = run_main(d, filt)
        self.assertEqual(rc, 1)
        self.assertIn("VIOLATION %s sm_86: STACK 64 LOCAL 0 (not in ALLOWED)" % DEMANGLED, out)


if __name__ == "__main__":
    unittest.main()
