import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import archive
import replay
import split_sweep as sweep


class SweepTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / "run"
        self.args = ["--exe", "hero", "--out", str(self.out), "--profile", "3,1,4,1,4"]
        self.small = ["--layers", "2", "--max-tokens", "2", "--reps", "1", "--prompts", "math,zh"]
        self.config = self.root / "hero.json"
        self.config.write_text(json.dumps({
            "cwd": str(self.root), "gpu": 0, "api_key": "never-log-me",
            "env": {"HERO_SPEC_T_CYCLE": "2", "HERO_LOOKAHEAD": "1"},
            "args": ["--native", "first.gguf", "--expert-cache", "auto", "--serve", "--spec", "4",
                     "--mtp", "draft", "--vision", "--pcie-frac", "0.5", "--temperature", "1"],
        }))
        self.model = self.root / "model-00001-of-00002.gguf"
        self.model.symlink_to(self.root / "blob")
        self.calls = []

    def engine(self, cmd, *, env, cwd, stdin, stdout, stderr):
        self.calls.append(cmd)
        native = "--native" in cmd
        if native:
            self.assertEqual(cwd, self.root)
            self.assertEqual(env["HERO_PREFILL_CPU_SHARE"], "0")
            if env.get("FULCRUM_CACHE") == "lfu":
                self.assertIn("--mmap-experts", cmd)
                self.assertEqual(env["HERO_IO_PREFETCH"], "0")
                self.assertEqual(env["FULCRUM_STAGE"], "parallel")
                stderr.write(b"Fulcrum LFU enabled with 10 ranked seed slots\n")
            self.assertEqual(env["HERO_SPEC_T_CYCLE"], "1")
            self.assertEqual(env["HERO_LOOKAHEAD"], "0")
            self.assertEqual(env["FULCRUM_PROFILE"], "3.0,1.0,4.0,1,4")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            path = Path(env["FULCRUM_TRACE"])
            stderr.write(b"decode                    2 tokens in 1.0 ms\n")
        else:
            path = Path(cmd[cmd.index("--trace") + 1])
            stderr.write(b"fulcrum-gguf backend=fulcrum-timeline prompt=33 generated=2 finish=length\n")
        stdout.write(b"output\n")
        with path.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([*replay.REQUIRED, "actual_cpu", "actual_hits", "actual_transfers",
                             "tokens" if native else "uploaded_bytes"])
            for step in range(2):
                for layer in range(2):
                    writer.writerow([step + int(native), layer, 1, 2, 1, 4, 8, 3, 1, 4, 1, 4, 3, 5,
                                     1, 1, 1, 1 if native else 4])
        return subprocess.CompletedProcess(cmd, 0)

    def test_defaults_and_errors(self):
        args = sweep.parse_args(self.args + ["--config", str(self.config)])
        self.assertEqual(args.budgets, [3441, 6636, 13517])
        self.assertEqual((args.reps, args.max_tokens, args.layers, len(args.prompts)), (3, 256, 48, 6))
        for extra in ([], ["--budgets", "0"], ["--budgets", "1,1"], ["--budgets", "1", "--prompts", "foo"],
                      ["--budgets", "1", "--profile", "nan,1,1,1,1"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                sweep.parse_args(self.args + ["--model", "first.gguf", *extra])

    def test_gguf_run(self):
        args = sweep.parse_args(self.args + self.small + ["--model", str(self.model), "--budgets", "64,128"])
        with patch.object(subprocess, "run", self.engine):
            summary = sweep.sweep(args)
            with self.assertRaisesRegex(ValueError, "not empty"):
                sweep.sweep(args)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(json.loads((self.out / "summary.json").read_text()), summary)
        self.assertEqual(summary["64"]["share_pct"]["split"], 100)
        self.assertEqual(summary["128"]["verified_dispatches"], 8)
        self.assertEqual(summary["128"]["generated_tokens"], 4)
        self.assertEqual(summary["128"]["budget_unit"], "MiB")
        self.assertEqual((self.out / "64/r1-zh.stdout").read_bytes(), b"output\n")
        cmd = self.calls[-1]
        self.assertIn(str(self.model), cmd)
        self.assertEqual(cmd[cmd.index("--threads") + 1], "8")
        self.assertEqual(cmd[cmd.index("--cache-mib") + 1], "128")
        self.assertEqual(cmd[cmd.index("--prompt") + 1], sweep.PROMPTS["zh"])
        saved = self.root / "compressed"
        archive.pack(self.out, saved)
        with contextlib.redirect_stdout(io.StringIO()):
            archive.verify(saved)
        summary["64"]["hits"] += 1
        sweep.write_json(saved / "summary.json", summary)
        with self.assertRaisesRegex(ValueError, "hits"):
            archive.verify(saved)

    def test_native_run(self):
        module = Mock()
        module.Tokenizer.from_gguf.return_value.encode.return_value = [123, 456]
        args = sweep.parse_args(self.args + self.small + ["--config", str(self.config), "--budgets", "10",
                                                         "--native-args", "--pool-workers", "7"])
        with patch.dict(sys.modules, hero_tokenizer=module), patch.object(subprocess, "run", self.engine):
            summary = sweep.sweep(args)
        self.assertEqual(json.loads((self.out / "manifest.json").read_text())["environment"]["FULCRUM_CACHE"], "lfu")
        module.Tokenizer.from_gguf.assert_called_once_with(self.root / "first.gguf")
        self.assertEqual(summary["10"]["layers"], 8)
        self.assertEqual(summary["10"]["budget_unit"], "experts")
        self.assertNotIn("never-log-me", (self.out / "manifest.json").read_text())
        cmd = self.calls[0]
        for flag in ("--serve", "--vision", "--mtp", "--pcie-frac"):
            self.assertNotIn(flag, cmd)
        for flag, value in (("--spec", "2"), ("--temperature", "0"), ("--tokens", "123,456"),
                            ("--expert-cache", "10"), ("--pool-workers", "7"), ("--suffix-draft", "0"),
                            ("--lookup-chain", "0"), ("--adapt-swaps", "0")):
            self.assertEqual(cmd.count(flag), 1)
            self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_ranked_control(self):
        module = Mock()
        module.Tokenizer.from_gguf.return_value.encode.return_value = [123, 456]
        args = sweep.parse_args(self.args + self.small + ["--config", str(self.config), "--budgets", "10",
                                                         "--cache-policy", "ranked"])
        with patch.dict(sys.modules, hero_tokenizer=module), patch.object(subprocess, "run", self.engine):
            summary = sweep.sweep(args)
        self.assertEqual(summary["10"]["verified_dispatches"], 8)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["environment"]["FULCRUM_CACHE"], "ranked")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            sweep.parse_args(self.args + ["--model", "first.gguf", "--budgets", "64", "--cache-policy", "lfu"])

    def test_coverage_rejects_missing_layers_and_wrong_profile(self):
        for steps in ([(0, 1)], [(0, 0)], [(0, 0), (0, 1), (2, 0)], [(0, 0), (0, 0)]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                check = sweep.Coverage(2, (3, 1, 4, 1, 4))
                for step, layer in steps:
                    check.check(dict(zip(replay.REQUIRED, [step, layer, 1, 2, 1, 4, 8, 3, 1, 4, 1, 4, 3, 5])))
                check.finish_step()
        row = dict(zip(replay.REQUIRED, [0, 0, 1, 2, 1, 4, 8, 3, 1, 4, 1, 4, 3, 5]))
        with self.assertRaisesRegex(ValueError, "profile"):
            sweep.Coverage(2, (1, 2, 3, 4, 5)).check(row)
        with self.assertRaisesRegex(ValueError, "tokens"):
            sweep.Coverage(2, (3, 1, 4, 1, 4), native=True).check(dict(row, tokens="2"))

    def test_exit_failure_keeps_logs(self):
        args = sweep.parse_args(self.args + self.small + ["--model", str(self.model), "--budgets", "64"])
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 9)):
            with self.assertRaisesRegex(ValueError, "exited 9"):
                sweep.sweep(args)
        self.assertEqual(json.loads((self.out / "64/r1-math.json").read_text())["returncode"], 9)
        self.assertTrue((self.out / "64/r1-math.stderr").exists())
        self.assertFalse((self.out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
