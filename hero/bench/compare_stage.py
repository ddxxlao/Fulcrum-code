import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import replay
from split_sweep import Coverage, PROMPTS, native_setup, positive, profile, write_json


def measure(args, cwd, base, ids, engine_env, folder, name, costs, resident=False, teacher=None):
    folder.mkdir()
    cmd = [str(args.exe.resolve()), *base, "--expert-cache", str(args.budget), "--temperature", "0",
           "--tokens", ids, "--max-new", str(args.max_tokens)]
    if resident:
        cmd.append("--resident-experts")
    if teacher:
        cmd.extend(["--spec-follow", str(teacher)])
    env = {**os.environ, **engine_env}
    env.pop("FULCRUM_SLOTS", None)
    lfu = name == "lfu"
    env["FULCRUM_CACHE"] = "lfu" if lfu else "ranked"
    if name == "cpu-misses":
        env["FULCRUM_SLOTS"] = "0"
    mode = "serial" if name == "serial" else "parallel"
    trace = folder / "trace.csv"
    env.update(FULCRUM_STAGE=mode, FULCRUM_PROFILE=",".join(map(str, costs)), FULCRUM_TRACE=str(trace))
    start = time.monotonic()
    with (folder / "stdout").open("wb") as out, (folder / "stderr").open("wb") as err:
        subprocess.run(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, check=True)
    wall_s = time.monotonic() - start
    text = (folder / "stdout").read_text() + "\n" + (folder / "stderr").read_text()
    decoded = re.search(r"^decode\s+(\d+) tokens in ([.\d]+) ms", text, re.M)
    plan = re.search(r"^dispatch\s+plan ([.\d]+).*?run ([.\d]+) ms/round", text, re.M)
    output = re.search(r"^output\s*:(.*)$", text, re.M)
    if not decoded or not plan or not output:
        raise ValueError(f"missing measurements in {folder}")
    if resident and "page-locked" not in text:
        raise ValueError(f"resident setup failed in {folder}")
    if lfu != ("Fulcrum LFU enabled" in text):
        raise ValueError(f"unexpected cache mode in {folder}")
    tokens, ms = int(decoded[1]), float(decoded[2])
    if tokens != args.max_tokens or len(output[1].split()) != tokens or ms <= 0:
        raise ValueError(f"incomplete decode in {folder}")
    coverage = Coverage(48, costs, native=True)
    totals = replay.replay(trace, coverage.check)
    coverage.finish_step()
    if coverage.steps != tokens or totals.verified_dispatches != totals.layers:
        raise ValueError(f"missing expert dispatches in {folder}")
    result = dict(arm=name, profile=costs, wall_s=wall_s, decode_ms=ms, tok_s=tokens * 1000 / ms,
                  plan_ms=float(plan[1]), pool_run_ms=float(plan[2]), transfers=totals.transfers,
                  hits=totals.hits, transfer_bytes=totals.transfer_bytes, verified=totals.verified_dispatches,
                  token_sha256=hashlib.sha256(output[1].strip().encode()).hexdigest())
    if teacher:
        diff = re.search(r"^follow\s+(\d+) of (\d+) emitted tokens differ", text, re.M)
        if not diff or int(diff[2]) != tokens or output[1].split() != teacher.read_text().strip().split(","):
            raise ValueError(f"inconsistent forced history in {folder}")
        result["different_predictions"] = int(diff[1])
    elif name == "ranked" and folder.name == "warmup":
        (folder / "teacher.ids").write_text(",".join(output[1].split()))
    write_json(folder / "metrics.json", result)
    print(name, round(result["tok_s"], 2), round(wall_s, 2), result["token_sha256"][:12], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description="Compare native expert staging with a fixed prompt, budget and token count.")
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--profile", required=True, type=profile)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--budget", type=positive, default=1024)
    p.add_argument("--max-tokens", type=positive, default=64)
    p.add_argument("--reps", type=positive, default=3)
    p.add_argument("--prompt", choices=PROMPTS, default="code")
    p.add_argument("--resident", action="store_true")
    p.add_argument("--staging-only", action="store_true")
    p.add_argument("--cache-comparison", action="store_true")
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--native-args", nargs=argparse.REMAINDER, default=[])
    args = p.parse_args()
    if args.cache_comparison and (args.staging_only or args.resident):
        p.error("cache comparison requires mapped weights and separate staging controls")
    if args.teacher and not args.cache_comparison:
        p.error("--teacher requires --cache-comparison")
    args.prompts = [args.prompt]
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    cwd, model, base, tokens, env = native_setup(args)
    if "--spec-follow" in base:
        p.error("remove --spec-follow from the config and use --teacher for matched histories")
    if any(x in base for x in ("--resident-experts", "--resident-cpu-experts", "--resident-budget-gib")):
        p.error("use an mmap configuration and add --resident for the extra comparison")
    def run(tag, name, costs):
        teacher = args.out / "warmup/teacher.ids" if args.teacher and tag != "warmup" else None
        return measure(args, cwd, base, tokens[args.prompt], env, args.out / tag, name, costs, name == "resident", teacher)
    warm = run("warmup", "ranked" if args.cache_comparison else "parallel", args.profile)
    if not warm["transfers"]:
        raise ValueError("profile made no transfers to calibrate")
    adjusted = list(args.profile)
    adjusted[2] += warm["plan_ms"] * 1000 * args.max_tokens / warm["transfers"]
    arms = ["serial", "parallel"]
    if not args.staging_only:
        arms.extend(["adjusted", "cpu-misses"])
    if args.resident:
        arms.append("resident")
    if args.cache_comparison:
        arms = ["ranked", "lfu"]
    rng = random.Random(1)
    rows = []
    for rep in range(args.reps):
        rng.shuffle(arms)
        for arm in arms:
            row = run(f"r{rep+1}-{arm}", arm, tuple(adjusted) if arm == "adjusted" else args.profile)
            rows.append({"rep": rep + 1, **row})
            write_json(args.out / "runs.json", rows)
    summary = {}
    reference = next(r for r in rows if r["arm"] == ("ranked" if args.cache_comparison else "serial"))
    for arm in arms:
        group = [r for r in rows if r["arm"] == arm]
        metrics = {k: statistics.median(r[k] for r in group)
                   for k in ("tok_s", "wall_s", "plan_ms", "pool_run_ms", "transfers")}
        if args.cache_comparison:
            for key in ("hits", "transfer_bytes"):
                metrics[key] = statistics.median(r[key] for r in group)
            if args.teacher:
                metrics["different_predictions"] = [r["different_predictions"] for r in group]
            else:
                metrics["matches_ranked"] = all(r["token_sha256"] == reference["token_sha256"] for r in group)
        else:
            metrics["matches_serial"] = all(r["token_sha256"] == reference["token_sha256"] for r in group)
        summary[arm] = metrics
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if args.cache_comparison:
        return
    for arm in ("parallel", "resident"):
        if arm in summary and not summary[arm]["matches_serial"]:
            raise ValueError(f"{arm} staging changed output tokens")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"compare_stage: {error}")
