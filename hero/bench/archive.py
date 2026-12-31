import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import replay
from split_sweep import Coverage, PROFILE_KEYS, write_json


def pack(source, target):
    summary = json.loads((source / "summary.json").read_text())
    target.mkdir(parents=True, exist_ok=False)
    for budget, report in summary.items():
        paths = sorted((source / budget).glob("*.csv"))
        if len(paths) != report["runs"]:
            raise ValueError(f"{budget} run count mismatch")
        with gzip.GzipFile(target / f"{budget}.csv.gz", "wb", mtime=0) as data:
            header = None
            for path in paths:
                with path.open("rb") as stream:
                    columns = stream.readline().rstrip()
                    if header is None:
                        header = columns
                        data.write(header + b",run\n")
                    if columns != header:
                        raise ValueError(f"inconsistent columns in {path}")
                    for line in stream:
                        data.write(line.rstrip() + b"," + path.stem.encode("ascii") + b"\n")
    write_json(target / "summary.json", summary)


def verify(folder):
    summary = json.loads((folder / "summary.json").read_text())
    for budget, report in summary.items():
        path = folder / f"{budget}.csv.gz"
        runs = {}
        active = None
        profile = None

        def check(row):
            nonlocal active, profile
            name = row["run"]
            if name != active:
                if not name or name in runs:
                    raise ValueError(f"missing or interleaved run {name}")
                if profile is None:
                    profile = tuple(float(row[k]) for k in PROFILE_KEYS)
                runs[name] = Coverage(report["layers_per_step"], profile, report["budget_unit"] == "experts")
                active = name
            runs[name].check(row)

        totals = replay.replay(path, check)
        for coverage in runs.values():
            coverage.finish_step()
        steps = sum(c.steps for c in runs.values())
        if len(runs) != report["runs"] or steps != report["steps"] or steps != report["generated_tokens"]:
            raise ValueError(f"{path} incomplete sweep")
        if totals.verified_dispatches != totals.layers:
            raise ValueError(f"{path} missing dispatch counters")
        for key, value in totals.report().items():
            if isinstance(value, float) and math.isclose(value, report[key], rel_tol=1e-9):
                continue
            if value != report[key]:
                raise ValueError(f"{path} inconsistent {key}")
        print(f"{path}  {len(runs)} runs  {steps} tokens  {totals.layers} verified dispatches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check compressed sweeps or archive an engine run without model paths.")
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--pack", type=Path, help="source sweep directory to compress into a new folder")
    args = parser.parse_args()
    try:
        if args.pack:
            if len(args.folders) != 1:
                parser.error("choose a single output directory with --pack")
            pack(args.pack, args.folders[0])
        for folder in args.folders:
            verify(folder)
    except (OSError, EOFError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))
