import csv
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import replay


HEADER = ("step,layer,hits,misses,transfers,expert_bytes,available_bytes,cpu_us,gpu_us,"
          "transfer_us,cpu_parallel,gpu_parallel,pred_cpu_us,pred_gpu_us").split(",")
PAPER = [0, 0, 1, 2, 1, 4, 8, 3, 1, 4, 1, 4, 3, 5]
ALL_GPU = [0, 1, 0, 2, 2, 8, 16, 3, 1, 0.5, 1, 4, 0, 2]
ALL_CPU = [0, 2, 1, 2, 0, 4, 3, 3, 1, 4, 1, 4, 6, 1]
NO_MISSES = [0, 3, 5, 0, 0, 4, 0, 3, 1, 4, 1, 4, 0, 2]


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def trace(self, *rows, name="trace.csv", header=HEADER):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def cli(self, *paths):
        return subprocess.run([sys.executable, "-B", replay.__file__, *paths], capture_output=True, text=True)

    def test_paper_example(self):
        self.assertEqual(replay.optimal_split(1, 2, 2, 3, 1, 4, 1, 4), (1, 3, 5))

    def test_compressed_traces(self):
        raw = self.trace(PAPER, ALL_GPU)
        zipped = self.root / "trace.csv.gz"
        zipped.write_bytes(gzip.compress(raw.read_bytes()))
        self.assertEqual(replay.replay(zipped), replay.replay(raw))
        zipped.write_bytes(zipped.read_bytes()[:-4])
        self.assertNotEqual(self.cli(zipped).returncode, 0)

    def test_parallel_batches_ties_and_capacity(self):
        self.assertEqual(replay.optimal_split(3, 5, 5, 4, 2, 1, 2, 4), (3, 4, 7))
        self.assertEqual(replay.optimal_split(0, 1, 1, 3, 1, 2, 1, 1), (0, 3, 0))
        self.assertEqual(replay.optimal_split(0, 4, 1, 3, 1, 0.5, 1, 4), (1, 9, 1.5))
        self.assertEqual(replay.optimal_split(0, 4, 4, 3, 1, 0.5, 1, 4), (3, 3, 2.5))

    def test_multiple_traces_are_pooled_by_decision(self):
        first = self.trace(PAPER, ALL_CPU, NO_MISSES, PAPER)
        second = self.trace(ALL_GPU + ["extra, data"], name="other.csv", header=HEADER + ["prompt"])
        result = self.cli(first, second)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual([t["layers"] for t in report["traces"]], [4, 1])
        total = report["total"]
        self.assertEqual(total["layers"], 5)
        self.assertEqual(total["layers_with_misses"], 4)
        self.assertEqual(total["layers_without_misses"], 1)
        self.assertEqual(total["share_pct"], {"all_gpu": 25, "split": 50, "all_cpu": 25})
        self.assertEqual(total["activated_experts"], 16)
        self.assertEqual(total["hits"], 8)
        self.assertEqual(total["misses"], 8)
        self.assertEqual(total["transfers"], 4)
        self.assertEqual(total["cpu_experts"], 4)
        self.assertEqual(total["gpu_experts"], 12)
        self.assertEqual(total["transfer_bytes"], 24)
        self.assertEqual(total["avoided_bytes"], 16)
        self.assertEqual(total["pred_layer_us"], 20)
        self.assertEqual(total["pred_cpu_us"], 12)
        self.assertEqual(total["pred_gpu_us"], 15)

    def test_no_misses_has_no_share_denominator(self):
        report = replay.replay(self.trace(NO_MISSES)).report()
        self.assertEqual(report["pred_layer_us"], 2)
        self.assertEqual(report["share_pct"], dict.fromkeys(["all_cpu", "split", "all_gpu"]))
        self.assertEqual(report["verified_dispatches"], 0)

    def test_breakdown_pools_matching_decisions(self):
        result = self.cli("--breakdown", self.trace(PAPER, PAPER, NO_MISSES))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["breakdown"], [
            dict(hits=5, misses=0, transfers=0, layers=1),
            dict(hits=1, misses=2, transfers=1, layers=2),
        ])

    def test_engine_dispatch_columns(self):
        header = HEADER + ["actual_cpu", "actual_hits", "actual_transfers", "tokens", "actual_cpu_us"]
        row = PAPER + [1, 1, 1, 1, 3.25]
        self.assertEqual(replay.replay(self.trace(row, header=header)).verified_dispatches, 1)
        for key in header[len(HEADER):]:
            bad = row.copy()
            bad[header.index(key)] = -1 if key == "actual_cpu_us" else 0
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                replay.replay(self.trace(bad, header=header))

    def test_rejects_corrupted_rows(self):
        for key, bad in (
            ("step", -1), ("layer", "1.2"), ("hits", -1), ("misses", -1), ("transfers", 3),
            ("expert_bytes", 0), ("available_bytes", 3), ("cpu_us", 0), ("gpu_us", -1),
            ("transfer_us", "inf"), ("cpu_parallel", 0), ("gpu_parallel", "1.5"),
            ("pred_cpu_us", "NaN"), ("pred_cpu_us", 4), ("pred_gpu_us", 7),
        ):
            with self.subTest(key=key, bad=bad):
                row = PAPER.copy()
                row[HEADER.index(key)] = bad
                with self.assertRaisesRegex(ValueError, "trace.csv:3:"):
                    replay.replay(self.trace(PAPER, row))

    def test_uploaded_bytes_matches_dispatch(self):
        header = HEADER + ["actual_transfers", "uploaded_bytes"]
        totals = replay.replay(self.trace(ALL_GPU + [2, 16], NO_MISSES + [0, 0], header=header))
        self.assertEqual(totals.transfer_bytes, 16)
        with self.assertRaisesRegex(ValueError, "uploaded_bytes"):
            replay.replay(self.trace(ALL_GPU + [2, 8], header=header))

    def test_rejects_invalid_csv(self):
        for header, rows in (
            (HEADER, []), (HEADER[:-1], [PAPER[:-1]]), (HEADER + ["step"], [PAPER + [0]]),
            (HEADER, [PAPER[:-1]]), (HEADER, [PAPER + [0]]),
        ):
            with self.subTest(header=header, rows=rows), self.assertRaises(ValueError):
                replay.replay(self.trace(*rows, header=header))

    def test_feasible_but_suboptimal_choice_aborts_cli(self):
        valid = self.trace(PAPER)
        bad = self.trace([0, 0, 1, 2, 0, 4, 8, 3, 1, 4, 1, 4, 6, 1], name="bad.csv")
        result = self.cli(valid, bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("bad.csv:2:", result.stderr)
        self.assertIn("Algorithm 1 selects 1", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
