import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import time
from pathlib import Path

import replay
from split_sweep import Coverage, PROMPTS, positive, profile, write_json


def experiment(a):
    if a.max_tokens < 2:
        raise ValueError("at least two generated tokens are needed to measure decode")
    profiles = {"calibrated": a.profile}
    if a.placements:
        cpu, gpu, transfer, p, q = a.profile
        profiles.update({
            "cpu": (1, 1, 1000000, 1, 1),
            "gpu": (1000000, 1, 1, 1, 1),
            "half-transfer": (cpu, gpu, transfer * .5, p, q),
            "double-transfer": (cpu, gpu, transfer * 2, p, q),
        })
    arms = [(positive(t), pin, label) for t in a.threads.split(",")
            for pin in ([False, True] if a.pin else [False]) for label in profiles]
    a.out.mkdir(parents=True, exist_ok=False)
    teacher = a.out / "teacher.ids"
    if a.teacher:
        cmd = [str(a.exe), "--model", str(a.model), "--threads", str(arms[0][0]),
               "--prompt", PROMPTS[a.prompt], "--max-new", str(a.max_tokens),
               "--profile", ",".join(map(str, a.profile)), "--cache-mib", str(a.cache_mib),
               "--record-ids", str(teacher)]
        with (a.out / "teacher.stderr").open("wb") as log:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log, check=True)
        reference = teacher.read_bytes().split()
        if len(reference) != a.max_tokens:
            raise ValueError("reference stopped early")
    rng = random.Random(1)
    runs = []
    for rep in range(a.reps):
        rng.shuffle(arms)
        for threads, pin, label in arms:
            name = f"threads-{threads}-{'pinned' if pin else 'mapped'}"
            if a.placements:
                name += "-" + label
            prefix = a.out / f"r{rep+1}-{name}"
            cmd = [str(a.exe), "--model", str(a.model), "--threads", str(threads),
                   "--prompt", PROMPTS[a.prompt], "--max-new", str(a.max_tokens),
                   "--profile", ",".join(map(str, profiles[label])), "--cache-mib", str(a.cache_mib)]
            trace = prefix.with_suffix(".csv")
            predictions = prefix.with_suffix(".ids")
            if a.teacher:
                cmd.extend(["--teacher-ids", str(teacher), "--record-ids", str(predictions)])
            if a.placements:
                cmd.extend(["--trace", str(trace)])
            env = {**os.environ, "FULCRUM_PIN_EXPERTS": str(int(pin)), "GGML_CUDA_REGISTER_HOST": str(int(pin))}
            start = time.monotonic()
            with prefix.with_suffix(".stderr").open("wb") as log:
                output = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, env=env, check=True).stdout
            wall = time.monotonic() - start
            prefix.with_suffix(".stdout").write_bytes(output)
            text = prefix.with_suffix(".stderr").read_text()
            stats = re.search(r"decode_steps=(\d+) decode_ms=([.\d]+) tok_s=([.\d]+) p50_ms=([.\d]+) p99_ms=([.\d]+)", text)
            if (not stats or int(stats[1]) != a.max_tokens - 1 or (pin and "Fulcrum registered" not in text)
                    or "backend=fulcrum-timeline" not in text):
                raise ValueError(f"incomplete or unmatched run in {prefix}")
            row = dict(arm=name, rep=rep+1, profile=profiles[label], wall_s=wall, decode_ms=float(stats[2]), tok_s=float(stats[3]),
                       p50_ms=float(stats[4]), p99_ms=float(stats[5]), sha256=hashlib.sha256(output).hexdigest())
            if a.teacher:
                actual = predictions.read_bytes().split()
                if len(actual) != len(reference):
                    raise ValueError("incomplete predictions")
                diff = [i+1 for i, (x, y) in enumerate(zip(actual, reference)) if x != y]
                if f"teacher_tokens={a.max_tokens} differences={len(diff)}" not in text:
                    raise ValueError("teacher verification failed")
                row.update(differences=diff, teacher_sha256=hashlib.sha256(teacher.read_bytes()).hexdigest())
            if a.placements:
                coverage = Coverage(None, profiles[label])
                totals = replay.replay(trace, coverage.check)
                coverage.finish_step()
                if coverage.steps != a.max_tokens or totals.verified_dispatches != totals.layers:
                    raise ValueError(f"incomplete dispatch trace in {prefix}")
                row.update(hits=totals.hits, misses=totals.misses, transfers=totals.transfers)
                if ((label == "cpu" and totals.transfers) or
                        (label == "gpu" and totals.transfers != totals.misses)):
                    raise ValueError(f"unexpected dispatch in {prefix}")
            print(name, row["tok_s"], round(wall, 2), row["sha256"][:12], flush=True)
            runs.append(row)
            write_json(a.out / "runs.json", runs)
    summary = {}
    ref = next((r for r in runs if r["arm"].endswith("-calibrated")), runs[0])
    for name in sorted({r["arm"] for r in runs}):
        group = [r for r in runs if r["arm"] == name]
        metrics = {k: statistics.median(r[k] for r in group) for k in ("tok_s", "wall_s", "p50_ms", "p99_ms")}
        if a.placements:
            for key in ("hits", "misses", "transfers"):
                metrics[key] = statistics.median(r[key] for r in group)
        metrics["matches_reference"] = all(r["sha256"] == ref["sha256"] for r in group)
        if a.teacher:
            metrics["different_predictions"] = [len(r["differences"]) for r in group]
        summary[name] = metrics
    write_json(a.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compare GGUF worker counts and optional host registration with a frozen split profile.")
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--profile", required=True, type=profile)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cache-mib", required=True, type=positive)
    p.add_argument("--threads", default="4,8,16")
    p.add_argument("--reps", type=positive, default=3)
    p.add_argument("--max-tokens", type=positive, default=96)
    p.add_argument("--pin", action="store_true")
    p.add_argument("--placements", action="store_true")
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--prompt", choices=PROMPTS, default="code")
    experiment(p.parse_args())
