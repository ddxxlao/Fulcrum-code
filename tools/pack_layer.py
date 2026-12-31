from __future__ import annotations

import json
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile

REPO = pathlib.Path(__file__).resolve().parents[1]
HERO = REPO.parents[min(1, len(REPO.parents) - 1)]
SHARD1 = HERO / "Q2_0" / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"

H, FF, NE = 2560, 640, 512
QK, BLOCK_BYTES = 64, 18
ROW_BYTES_GU = H * 2 // 8
ROW_BYTES_D = FF * 2 // 8
SCALES_GU = H // QK
SCALES_D = FF // QK
ROLE_BYTES = H * FF * BLOCK_BYTES // QK
BLOB_BYTES = 3 * ROLE_BYTES

assert BLOB_BYTES == 1_382_400, BLOB_BYTES
assert 2 * 640 * ROW_BYTES_GU + 2560 * ROW_BYTES_D + 2 * 640 * SCALES_GU * 2 \
    + 2560 * SCALES_D * 2 == BLOB_BYTES


def blob_offsets() -> dict[str, int]:
    gu_codes = 0
    d_codes = gu_codes + 2 * FF * ROW_BYTES_GU
    gu_scales = d_codes + H * ROW_BYTES_D
    d_scales = gu_scales + 2 * FF * SCALES_GU * 2
    end = d_scales + H * SCALES_D * 2
    assert end == BLOB_BYTES, end
    return {"gate_up_codes": gu_codes, "down_codes": d_codes,
            "gate_up_scales": gu_scales, "down_scales": d_scales}


OFF = blob_offsets()


def build(n_layers: int, out_path: pathlib.Path) -> dict:
    g = GGUFFile(SHARD1)
    by_name = {t.name: t for t in g.tensors}
    src = open(SHARD1, "rb")
    manifest = {"blob_bytes": BLOB_BYTES, "offsets": OFF, "layers": [], "n_layers": n_layers}
    total = n_layers * NE * BLOB_BYTES
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("wb") as out:
        for layer in range(n_layers):
            roles = {}
            for role in ("gate", "up", "down"):
                t = by_name[f"blk.{layer}.ffn_{role}_exps.weight"]
                roles[role] = t
                assert t.type_name == "Q2_0", t.type_name
                per_expert = t.elements // NE
                assert per_expert * BLOCK_BYTES // QK == ROLE_BYTES, per_expert
            layer_off = out.tell()
            def role_blocks(role, rows, per_row):
                t = roles[role]
                n = NE * ROLE_BYTES
                src.seek(g.data_start + t.offset)
                a = np.frombuffer(src.read(n), dtype=np.uint8)
                assert a.size == n, (role, a.size)
                return a.reshape(NE, rows, per_row, BLOCK_BYTES)
            gate = role_blocks("gate", FF, SCALES_GU)
            up = role_blocks("up", FF, SCALES_GU)
            down = role_blocks("down", H, SCALES_D)
            gu = np.stack([gate, up], axis=2).reshape(NE, 2 * FF, SCALES_GU, BLOCK_BYTES)
            blobs = np.concatenate([
                gu[:, :, :, 2:].reshape(NE, -1),
                down[:, :, :, 2:].reshape(NE, -1),
                gu[:, :, :, :2].reshape(NE, -1),
                down[:, :, :, :2].reshape(NE, -1),
            ], axis=1)
            assert blobs.shape == (NE, BLOB_BYTES), blobs.shape
            out.write(blobs.tobytes())
            manifest["layers"].append({"layer": layer, "offset": layer_off,
                                       "role_offsets": {r: by_name[f"blk.{layer}.ffn_{r}_exps.weight"].offset
                                                        for r in ("gate", "up", "down")}})
            print(f"  layer {layer}: wrote {NE} blobs at {layer_off}")
    src.close()
    manifest["total_bytes"] = total
    (out_path.with_suffix(".json")).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    dest = REPO / "pack" / ("layer0.bin" if n == 1 else f"experts-{n}l.bin")
    print(f"building {n} layer(s) -> {dest}  ({(n*NE*BLOB_BYTES)/2**30:.2f} GiB)")
    m = build(n, dest)
    print(f"done: {m['total_bytes']/2**30:.2f} GiB, {n*NE} blobs")
