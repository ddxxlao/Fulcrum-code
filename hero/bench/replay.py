import argparse
import csv
import gzip
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path


REQUIRED = (
    "step", "layer", "hits", "misses", "transfers", "expert_bytes", "available_bytes",
    "cpu_us", "gpu_us", "transfer_us", "cpu_parallel", "gpu_parallel", "pred_cpu_us", "pred_gpu_us",
)
ROUTING_CAPACITY = 128


def integer(row, key, minimum=0, maximum=2**64 - 1):
    text = row[key].strip()
    value = int(text) if text.isascii() and text.isdecimal() else -1
    if not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in {minimum}..{maximum}, got {text!r}")
    return value


def timing(row, key, *, allow_zero=False):
    try:
        value = float(row[key])
    except ValueError:
        raise ValueError(f"invalid {key} {row[key]!r}") from None
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"invalid {key} {row[key]!r}")
    return value


def optimal_split(hits, misses, capacity, cpu_us, gpu_us, transfer_us, cpu_parallel, gpu_parallel):
    best = math.inf
    choice = None
    for i in range(min(misses, capacity) + 1):
        cpu = ((misses - i + cpu_parallel - 1) // cpu_parallel) * cpu_us
        gpu = i * transfer_us + ((hits + i + gpu_parallel - 1) // gpu_parallel) * gpu_us
        latency = max(cpu, gpu)
        if latency < best:
            best = latency
            choice = i, cpu, gpu
    if choice is None:
        raise ValueError("no feasible split with finite latency")
    return choice


@dataclass
class Totals:
    layers: int = 0
    hits: int = 0
    misses: int = 0
    transfers: int = 0
    transfer_bytes: int = 0
    avoided_bytes: int = 0
    pred_cpu_us: float = 0
    pred_gpu_us: float = 0
    pred_layer_us: float = 0
    verified_dispatches: int = 0
    all_gpu: int = 0
    split: int = 0
    all_cpu: int = 0

    def record(self, row):
        integer(row, "step")
        integer(row, "layer")
        hits = integer(row, "hits")
        misses = integer(row, "misses")
        if not 1 <= hits + misses <= ROUTING_CAPACITY:
            raise ValueError(f"hits + misses must be in 1..{ROUTING_CAPACITY}")
        transfers = integer(row, "transfers")
        size = integer(row, "expert_bytes", 1)
        capacity = integer(row, "available_bytes") // size
        if transfers > misses or transfers > capacity:
            raise ValueError("transfers exceed misses or available_bytes")
        expected, cpu, gpu = optimal_split(
            hits, misses, capacity, timing(row, "cpu_us"), timing(row, "gpu_us"), timing(row, "transfer_us"),
            integer(row, "cpu_parallel", 1, 2**31 - 1), integer(row, "gpu_parallel", 1, 2**31 - 1),
        )
        if transfers != expected:
            raise ValueError(f"transfers={transfers}, Algorithm 1 selects {expected}")
        for key, predicted in (("pred_cpu_us", cpu), ("pred_gpu_us", gpu)):
            logged = timing(row, key, allow_zero=True)
            if not math.isclose(logged, predicted, rel_tol=1e-12):
                raise ValueError(f"{key}={logged}, expected {predicted}")
        dispatch = {"actual_hits": hits, "actual_cpu": misses - expected, "actual_transfers": expected}
        for key, count in dispatch.items():
            if key in row and integer(row, key) != count:
                raise ValueError(f"{key}={row[key]}, expected {count}")
        if "uploaded_bytes" in row and integer(row, "uploaded_bytes") != expected * size:
            raise ValueError(f"uploaded_bytes={row['uploaded_bytes']}, expected {expected * size}")
        if "tokens" in row:
            integer(row, "tokens", 1)
        for key in ("actual_cpu_us", "plan_us"):
            if key in row:
                timing(row, key, allow_zero=True)

        self.verified_dispatches += dispatch.keys() <= row.keys()
        self.layers += 1
        self.hits += hits
        self.misses += misses
        self.transfers += transfers
        self.transfer_bytes += transfers * size
        self.avoided_bytes += (misses - transfers) * size
        self.pred_cpu_us += cpu
        self.pred_gpu_us += gpu
        self.pred_layer_us += max(cpu, gpu)
        if misses:
            if transfers == misses:
                self.all_gpu += 1
            elif transfers == 0:
                self.all_cpu += 1
            else:
                self.split += 1

    def report(self):
        decisions = {k: getattr(self, k) for k in ("all_gpu", "split", "all_cpu")}
        count = sum(decisions.values())
        return {
            **asdict(self),
            "layers_with_misses": count,
            "layers_without_misses": self.layers - count,
            "share_pct": {k: 100 * n / count if count else None for k, n in decisions.items()},
            "activated_experts": self.hits + self.misses,
            "cpu_experts": self.misses - self.transfers,
            "gpu_experts": self.hits + self.transfers,
        }


def combine(traces):
    return Totals(**{f.name: sum(getattr(t, f.name) for t in traces) for f in fields(Totals)})


def replay(path, check_row=None):
    totals = Totals()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            header = reader.fieldnames or []
            missing = set(REQUIRED).difference(header)
            if missing:
                raise ValueError("missing columns: " + ", ".join(sorted(missing)))
            if len(header) != len(set(header)) or "" in header:
                raise ValueError("duplicate or empty column name")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("row length differs from header")
                totals.record(row)
                if check_row:
                    check_row(row)
            if not totals.layers:
                raise ValueError("no decisions in trace")
        except (csv.Error, ValueError) as exc:
            raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    return totals


def main():
    parser = argparse.ArgumentParser(
        description="Replay Algorithm 1 and check each transfer count and both predicted path times.",
        epilog="Shares count only layers with misses. pred_layer_us sums per-layer maxima. "
               "Pass multiple traces from one cache budget to pool decisions.",
    )
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--breakdown", action="store_true",
                        help="group decisions by active hits, misses and transfers")
    args = parser.parse_args()
    try:
        counts = Counter()
        def count(row):
            counts[int(row["hits"]), int(row["misses"]), int(row["transfers"])] += 1
        traces = [replay(path, count if args.breakdown else None) for path in args.traces]
        total = combine(traces)
        report = {
            "traces": [{"path": str(path), **t.report()} for path, t in zip(args.traces, traces)],
            "total": total.report(),
        }
        if args.breakdown:
            report["breakdown"] = [
                dict(hits=h, misses=m, transfers=i, layers=n)
                for (h, m, i), n in sorted(counts.items(), key=lambda item: (item[0][1], item[0][0], item[0][2]))
            ]
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
