import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args):
    return subprocess.run(args, stdout=subprocess.PIPE, text=True, check=True).stdout


def main(exe, calibrate, model, cache):
    replay = Path(__file__).resolve().parents[3] / "hero" / "bench" / "replay.py"
    common = ["--model", model, "--threads", "8"]
    calibration = run(calibrate, *common)
    profile = next(line.split("=")[1] for line in calibration.splitlines() if line.startswith("profile="))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "dispatch.csv"
        ids = Path(folder) / "reference.ids"
        predicted = Path(folder) / "predicted.ids"
        options = [*common, "--prompt", "The capital of France is", "--cache-mib", cache, "--profile", profile]
        output = run(exe, *options, "--max-new", "12", "--trace", path, "--record-ids", ids)
        metrics = json.loads(run(sys.executable, "-B", replay, path))["total"]
        if not output.strip() or not metrics["layers"] or metrics["verified_dispatches"] != metrics["layers"]:
            raise RuntimeError("missing output or dispatch verification")
        length = len(ids.read_text().split())
        repeated = run(exe, *options, "--max-new", str(length), "--teacher-ids", ids, "--record-ids", predicted)
        if repeated != output or predicted.read_bytes() != ids.read_bytes():
            raise RuntimeError("teacher mode changed predictions on the same history")
        print(json.dumps(metrics))


if __name__ == "__main__":
    main(*sys.argv[1:])
