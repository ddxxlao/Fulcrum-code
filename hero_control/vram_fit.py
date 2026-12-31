from __future__ import annotations

from dataclasses import dataclass, field

CTX_STEPS = (32768, 16384, 8192)
CHUNK_STEPS = (1024,)
RESERVE_FLOOR_MIB = 100
AUTO_CHUNK = 2048
MIN_SLOTS = 128
SLOT_MIB = 1.243
MARGIN_MIB = 64
HEAD_MIB = 110
SESSION_FIXED_MIB = 121
KV_BYTES = {"fp16": 2112, "int8": 1056, "q4_0": 576, "k8v4": 816}
KV_MEASURED_FACTOR = 1.054
PROMPT_BASE_MIB = 170
PROMPT_PER_TOKEN_MIB = 0.66
GAP_MIB = {"intel": 471}
GAP_OTHER_MIB = 250
MIN_CARD_GB = 5.0

BASE_MIB = {"gyro-m": 5945, "gyro-s": 4720}
BASE_GENERIC_MIB = 2448


def base_mib(model: str) -> int:
    low = str(model or "").lower().replace("_", "-")
    for key, mib in BASE_MIB.items():
        if key in low:
            return mib
    return BASE_GENERIC_MIB


def known_model(model: str) -> bool:
    low = str(model or "").lower().replace("_", "-")
    return any(k in low for k in BASE_MIB)


def session_mib(ctx: int, kv: str = "int8") -> float:
    return SESSION_FIXED_MIB + ctx * 13 * KV_BYTES.get(kv, 1056) * KV_MEASURED_FACTOR / 2 ** 20


def chunk_of(prefill) -> int:
    try:
        return max(1, int(str(prefill)))
    except (TypeError, ValueError):
        return AUTO_CHUNK


def slack_mib(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, prefill="auto",
              vendor: str = "intel") -> float:
    gap = GAP_MIB.get(str(vendor or "").lower(), GAP_OTHER_MIB)
    prompt = PROMPT_BASE_MIB + PROMPT_PER_TOKEN_MIB * chunk_of(prefill)
    return (vram_gb * 1024 - gap - base_mib(model) - session_mib(ctx, kv) - HEAD_MIB - max(int(reserve_mib), 0) - prompt)


def needed_mib() -> float:
    return MIN_SLOTS * SLOT_MIB + MARGIN_MIB


def fits(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, prefill="auto", vendor: str = "intel") -> bool:
    return slack_mib(model, vram_gb, ctx, kv, reserve_mib, prefill, vendor) >= needed_mib()


def ctx_label(ctx: int) -> str:
    return f"{ctx // 1024}K" if ctx % 1024 == 0 else f"{ctx} tokens"


@dataclass
class Fit:
    ctx: int
    reserve_mib: int
    prefill: str | None = None
    changed: bool = False
    fits: bool = True
    slack_mib: float = 0.0
    line: str = ""
    changes: list = field(default_factory=list)


def plan(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, prefill="auto", vendor: str = "intel",
         title: str = "", ctx_fixed: bool = False, reserve_fixed: bool = False, prefill_fixed: bool = False) -> Fit:
    ctx = int(ctx)
    reserve_mib = int(reserve_mib)
    keep = Fit(ctx, reserve_mib, None, False, True, 0.0)
    if not vram_gb or vram_gb < MIN_CARD_GB:
        return keep
    keep.slack_mib = slack_mib(model, vram_gb, ctx, kv, reserve_mib, prefill, vendor)
    if keep.slack_mib >= needed_mib():
        return keep
    ctxs = [ctx] if ctx_fixed else [ctx] + [c for c in CTX_STEPS if c < ctx]
    chunks = [prefill] if prefill_fixed else [prefill] + [c for c in CHUNK_STEPS if c < chunk_of(prefill)]
    reserves = [reserve_mib] if reserve_fixed or reserve_mib <= RESERVE_FLOOR_MIB else [reserve_mib, RESERVE_FLOOR_MIB]
    best = None
    for c in ctxs:
        for p in chunks:
            for r in reserves:
                s = slack_mib(model, vram_gb, c, kv, r, p, vendor)
                best = (c, p, r, s)
                if s >= needed_mib():
                    return _result(model, vram_gb, title, ctx, reserve_mib, prefill, c, p, r, s, True)
    c, p, r, s = best
    return _result(model, vram_gb, title, ctx, reserve_mib, prefill, c, p, r, s, False)


def _result(model, vram_gb, title, ctx0, reserve0, prefill0, ctx, chunk, reserve, slack, ok) -> Fit:
    changes = []
    if ctx != ctx0:
        changes.append(f"context set to {ctx_label(ctx)}")
    if str(chunk) != str(prefill0):
        changes.append(f"prompts read in chunks of {chunk}")
    if reserve != reserve0:
        changes.append(f"memory kept free for other programs {reserve} MiB")
    name = title or "This model"
    card = f"{vram_gb:.0f} GB card"
    if ok:
        line = f"{name} on this {card}: " + ", ".join(changes) + " so it fits"
    else:
        line = (f"{name} on this {card}: " + (", ".join(changes) + ", but " if changes else "")
                + "it is still tight (the expert cache will get few slots); a smaller model or a card with more memory runs it better")
    return Fit(ctx, reserve, str(chunk) if str(chunk) != str(prefill0) else None, bool(changes), ok, slack, line, changes)


def fit_context(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, vendor: str = "intel") -> int:
    return plan(model, vram_gb, ctx, kv, reserve_mib, "auto", vendor).ctx
