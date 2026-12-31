from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

ENGINE = pathlib.Path(__file__).resolve().parents[1]
LLAMA = ENGINE / "third_party" / "llama.cpp"
sys.path.insert(0, str(LLAMA / "gguf-py"))
sys.path.insert(0, str(LLAMA))

import gguf
from conversion import qwen4exp as Q4

T = gguf.GGMLQuantizationType

BF16_SUFFIXES = (
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ssm_alpha.weight", "ssm_beta.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
    "ple_value.weight", "ple_key.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
    "output_hc_down.weight", "output_hc_up.weight",
)
F16_SUFFIXES = ("ple_conv1d.weight",)
Q8_NAMES = {"token_embd.weight", "output.weight"}

dropped_ple: list[str] = []


def install_policy() -> None:
    cls = Q4.Qwen4ExpTextModel
    base_force = cls.tensor_force_quant

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if n_dims >= 2:
            if new_name.endswith(BF16_SUFFIXES):
                return T.BF16
            if new_name.endswith(F16_SUFFIXES):
                return T.F16
            if new_name in Q8_NAMES:
                return T.Q8_0
        return base_force(self, name, new_name, bid, n_dims)

    def place_ple_shard(self, data_torch, name):
        idx = int(name.rsplit("shard_", 1)[1].split(".", 1)[0])
        self._ple_shards[idx] = name
        self._ple_row_dim = int(data_torch.shape[-1])
        dropped_ple.append(name)
        return []

    cls.tensor_force_quant = tensor_force_quant
    cls._place_ple_shard = place_ple_shard


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the ModelOpt NVFP4 checkpoint directory")
    ap.add_argument("--outfile", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    model = pathlib.Path(a.model)
    out = pathlib.Path(a.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)

    install_policy()
    import convert_hf_to_gguf as C

    argv = [str(model), "--outtype", "q8_0", "--outfile", str(out)]
    if a.dry_run:
        argv.append("--dry-run")
    sys.argv = ["convert_hf_to_gguf.py"] + argv
    t0 = time.time()
    rc = C.main()
    took = time.time() - t0

    try:
        commit = subprocess.run(["git", "-C", str(LLAMA), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    if not commit and (LLAMA / "COMMIT").exists():
        commit = (LLAMA / "COMMIT").read_text(encoding="utf-8").strip()
    manifest = {
        "source": str(model),
        "llama_cpp_commit": commit,
        "policy": {"bf16": list(BF16_SUFFIXES), "f16": list(F16_SUFFIXES), "q8_0": sorted(Q8_NAMES),
                   "default_2d": "Q8_0", "experts": "NVFP4 (lossless repack) + per-expert F32 .scale"},
        "ple_table": {"written": False, "shards_dropped": len(dropped_ple),
                      "use": "--ple-gguf with an IQ4_NL per_layer_token_embd (ISTA-DASLab shard 2)"},
        "mtp": "dropped here; pack with tools/mtp_pack.py",
        "seconds": round(took, 1),
    }
    if not a.dry_run:
        out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("nvfp4_convert: done in %.0f s, PLE shards dropped: %d" % (took, len(dropped_ple)))
    return rc or 0


if __name__ == "__main__":
    raise SystemExit(main())
