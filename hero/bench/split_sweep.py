import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import replay
from ab_driver import PROMPTS, drop


PROFILE_KEYS = ("cpu_us", "gpu_us", "transfer_us", "cpu_parallel", "gpu_parallel")


def positive(text):
    value = int(text)
    if not 0 < value < 2**31:
        raise ValueError(f"expected a positive int32, got {text!r}")
    return value


def profile(text):
    parts = text.split(",")
    if len(parts) != 5:
        raise ValueError("expected cpu_us,gpu_us,transfer_us,P,Q")
    times = tuple(map(float, parts[:3]))
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("profile times must be finite and positive")
    return times + tuple(map(positive, parts[3:]))


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run and replay a per-layer Fulcrum split sweep.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="native hero run config")
    source.add_argument("--model", type=Path, help="first GGUF shard for fulcrum-gguf")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--profile", required=True, type=profile, metavar="CPU_US,GPU_US,TRANSFER_US,P,Q")
    parser.add_argument("--out", required=True, type=Path, help="new or empty output directory")
    parser.add_argument("--budgets", help="comma-separated MiB for --model or expert counts for --config")
    parser.add_argument("--prompts", default=",".join(PROMPTS))
    parser.add_argument("--reps", type=positive, default=3)
    parser.add_argument("--max-tokens", type=positive, default=256)
    parser.add_argument("--threads", type=positive, default=8, help="fulcrum-gguf threads")
    parser.add_argument("--cache-policy", choices=("ranked", "lfu"), help="native cache policy (default lfu)")
    parser.add_argument("--layers", type=positive, help="expected layers per step (native 48, GGUF inferred)")
    parser.add_argument("--native-args", nargs=argparse.REMAINDER, default=[], help="extra hero arguments, last")
    args = parser.parse_args(argv)
    if args.model and args.cache_policy:
        parser.error("--cache-policy selects native CUDA placement, GGUF uses LFU")
    if args.model and (not args.budgets or args.native_args):
        parser.error("--model requires --budgets in MiB and does not accept --native-args")
    try:
        args.budgets = [positive(b) for b in (args.budgets or "3441,6636,13517").split(",")]
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(args.budgets)) != len(args.budgets):
        parser.error("duplicate budgets")
    args.prompts = [p.strip() for p in args.prompts.split(",")]
    if len(set(args.prompts)) != len(args.prompts) or set(args.prompts) - PROMPTS.keys():
        parser.error("select unique prompt names from " + ",".join(PROMPTS))
    if args.config:
        args.layers = args.layers or 48
        args.cache_policy = args.cache_policy or "lfu"
    args.exe = args.exe.resolve()
    args.out = args.out.resolve()
    return args


class Coverage:
    def __init__(self, layers, expected_profile, native=False):
        self.layers = layers
        self.profile = expected_profile
        self.native = native
        self.step = None
        self.steps = 0
        self.count = 0

    def finish_step(self):
        if self.layers is None:
            self.layers = self.count
        if self.count != self.layers:
            raise ValueError(f"step {self.step} has {self.count} layers, expected {self.layers}")

    def check(self, row):
        step, layer = int(row["step"]), int(row["layer"])
        if self.native and row.get("tokens") != "1":
            raise ValueError(f"step {step} expected tokens=1 for native decode")
        if step != self.step:
            if self.step is not None:
                self.finish_step()
                if step != self.step + 1:
                    raise ValueError(f"step {step} after {self.step}")
            elif step not in (0, 1):
                raise ValueError(f"unexpected initial step {step}")
            self.steps += 1
            self.step, self.count = step, 0
        if layer != self.count:
            raise ValueError(f"step {step} layer {layer}, expected layer {self.count}")
        if tuple(float(row[key]) for key in PROFILE_KEYS) != self.profile:
            raise ValueError("trace profile differs from --profile")
        self.count += 1


def native_setup(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    cwd = Path(cfg.get("cwd") or ".").resolve()
    base = cfg.get("args")
    if not isinstance(base, list) or not all(isinstance(v, str) for v in base):
        raise ValueError("native config needs an args list of strings")
    base = base + args.native_args
    for flag in ("--vision", "--serve", "--batch-mtp", "--stop-eos"):
        base = drop(base, flag, False)
    for flag in ("--expert-cache", "--expert-profile-save", "--pcie-frac", "--pcie-mode", "--temperature",
                 "--max-new", "--tokens", "--tokens-file", "--batch", "--slots", "--spec", "--spec-min-p",
                 "--suffix-draft", "--lookup-chain", "--mtp", "--mtp-q4", "--mtp-hnorm", "--mtp-draft-vocab"):
        base = drop(base, flag, True)
    base.extend(["--spec", "2", "--suffix-draft", "0", "--lookup-chain", "0"])
    if "--adapt-swaps" not in args.native_args:
        base = drop(base, "--adapt-swaps", True) + ["--adapt-swaps", "0"]
    if "--native" not in base or base[-1] == "--native":
        raise ValueError("native config must specify --native FIRST.gguf")
    model = cwd / base[base.index("--native") + 1]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from hero_tokenizer import Tokenizer
    tokenizer = Tokenizer.from_gguf(model)
    tokens = {p: ",".join(map(str, tokenizer.encode(PROMPTS[p]))) for p in args.prompts}
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    env.update(HERO_SPEC_T_CYCLE="1", HERO_LOOKAHEAD="0", HERO_IO_PREFETCH="0",
               HERO_ROUTE_TAIL_SKIP="0", HERO_PREFILL_CPU_SHARE="0")
    if cfg.get("gpu") is not None:
        device = cfg["gpu"]
        if isinstance(device, list):
            if len(device) != 1:
                raise ValueError("the native sweep requires one GPU")
            device = device[0]
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env.setdefault("CUDA_VISIBLE_DEVICES", str(device))
    if cfg.get("lib_dirs"):
        key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        dirs = [str(cwd / d) for d in cfg["lib_dirs"]]
        env[key] = os.pathsep.join(dirs + [v for v in [env.get(key, os.getenv(key))] if v])
    return cwd, model, base, tokens, env


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def generated_tokens(native, stdout, stderr, steps, limit):
    if native:
        match = re.search(rb"^decode\s+(\d+) tokens in ", stdout.read_bytes() + b"\n" + stderr.read_bytes(), re.M)
        if not match or int(match[1]) != limit or steps != limit:
            raise ValueError(f"expected {limit} native tokens and trace steps, got {steps} steps, see {stdout}")
        return limit
    match = re.search(rb"fulcrum-gguf .*generated=(\d+) finish=(length|stop)", stderr.read_bytes())
    if not match or int(match[1]) != steps or steps > limit or (match[2] == b"length" and steps != limit):
        raise ValueError(f"expected one complete trace step per generated token in {stderr}")
    return steps


def sweep(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f"{args.out} is not empty")
    if args.config:
        cwd, model, base, tokens, env = native_setup(args)
        env["FULCRUM_CACHE"] = args.cache_policy
        if args.cache_policy == "lfu":
            env["FULCRUM_STAGE"] = "parallel"
            if "--mmap-experts" not in base:
                base.append("--mmap-experts")
    else:
        cwd, model, base, tokens, env = Path.cwd(), args.model.absolute(), [], {}, {}
    unit = "experts" if args.config else "MiB"
    profile_text = ",".join(map(str, args.profile))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "exe": str(args.exe), "cwd": str(cwd), "model": str(model), "profile": profile_text,
        "budget_unit": unit, "budgets": args.budgets, "reps": args.reps, "max_tokens": args.max_tokens,
        "prompts": {p: PROMPTS[p] for p in args.prompts}, "layers": args.layers,
        "environment": {k: v for k, v in {**os.environ, **env}.items()
                        if k in {"CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "FULCRUM_SLOTS", "FULCRUM_CACHE",
                                 "FULCRUM_STAGE", "HERO"}
                        or k.startswith("HERO_") and not any(s in k for s in ("KEY", "TOKEN", "SECRET", "PASS"))},
    }
    if args.config:
        manifest["config"] = str(args.config.resolve())
        manifest["config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    write_json(args.out / "manifest.json", manifest)
    summary = {}
    layers = args.layers
    for budget in args.budgets:
        folder = args.out / str(budget)
        folder.mkdir()
        traces, runs = [], []
        for rep in range(1, args.reps + 1):
            for name in args.prompts:
                tag = f"r{rep}-{name}"
                trace = folder / f"{tag}.csv"
                stdout, stderr = folder / f"{tag}.stdout", folder / f"{tag}.stderr"
                if args.config:
                    cmd = [str(args.exe), *base, "--expert-cache", str(budget), "--temperature", "0",
                           "--tokens", tokens[name], "--max-new", str(args.max_tokens)]
                    overrides = {"FULCRUM_PROFILE": profile_text, "FULCRUM_TRACE": str(trace)}
                else:
                    cmd = [str(args.exe), "--model", str(model), "--threads", str(args.threads),
                           "--profile", profile_text, "--cache-mib", str(budget), "--trace", str(trace),
                           "--prompt", PROMPTS[name], "--max-new", str(args.max_tokens)]
                    overrides = {}
                run = {"rep": rep, "prompt": name, "command": cmd, "env": overrides, "trace": trace.name}
                write_json(folder / f"{tag}.json", run)
                print(f"{budget} {unit} {tag}", file=sys.stderr, flush=True)
                with stdout.open("wb") as out, stderr.open("wb") as err:
                    start = time.monotonic()
                    proc = subprocess.run(cmd, env={**os.environ, **env, **overrides}, cwd=cwd,
                                          stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                    run.update(wall_s=time.monotonic() - start, returncode=proc.returncode)
                write_json(folder / f"{tag}.json", run)
                if proc.returncode:
                    raise ValueError(f"engine exited {proc.returncode}, see {stderr}")
                if args.config and (args.cache_policy == "lfu") != (b"Fulcrum LFU enabled" in stderr.read_bytes()):
                    raise ValueError(f"engine did not activate the {args.cache_policy} cache, see {stderr}")
                coverage = Coverage(layers, args.profile, native=bool(args.config))
                totals = replay.replay(trace, coverage.check)
                coverage.finish_step()
                layers = coverage.layers
                generated = generated_tokens(args.config, stdout, stderr, coverage.steps, args.max_tokens)
                run.update(steps=coverage.steps, generated_tokens=generated, totals=totals.report())
                write_json(folder / f"{tag}.json", run)
                traces.append(totals)
                runs.append(run)
        summary[str(budget)] = {
            "budget_unit": unit, "runs": len(runs), "layers_per_step": layers,
            "steps": sum(r["steps"] for r in runs),
            "generated_tokens": sum(r["generated_tokens"] for r in runs),
            "requested_tokens": args.max_tokens * len(runs),
            **replay.combine(traces).report(),
        }
        write_json(folder / "summary.json", summary[str(budget)])
        write_json(args.out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    try:
        print(json.dumps(sweep(parse_args(sys.argv[1:])), indent=2, allow_nan=False))
    except (ImportError, OSError, ValueError) as exc:
        sys.exit(f"split_sweep: {exc}")
