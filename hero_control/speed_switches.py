from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class Switch:
    id: str
    label: str
    effect: str
    env: tuple[tuple[str, str], ...]
    only: str
    default: str = "on"
    legacy: tuple[tuple[str, str], ...] = ()
    terminal_only: bool = False


SWITCHES: tuple[Switch, ...] = (
    Switch("faster_long_prompts", "Faster long prompts",
           "Reads very long prompts faster by approximating part of the work. Off by default: answers about long documents can miss or mix up details.",
           (("HERO_KVA", "1"),), "qwen-gpu", default="off"),
    Switch("faster_12gb_nvidia", "Faster answers on 12 GB NVIDIA cards",
           "Prefers the parts of the model already on the graphics card, which makes answers much faster on 12 GB cards. Turn off if answers look worse than before.",
           (("HERO_ROUTE_PRIOR", "0"),), "qwen-cuda-12gb"),
    Switch("faster_radeon_9000", "Faster answers on Radeon RX 9000 / AI PRO R9700",
           "Shares the work between the graphics card and the processor in a way that makes answers faster on these cards. "
           "Turn off to go back to the previous setting, which is slower.",
           (("HERO_PCIE_FRAC_DEFAULT", "old"),), "qwen-radeon-9000"),
    Switch("qwen_defaults_026", "Qwen: 0.2.6 behaviour",
           "Starts every Qwen speed setting new in 0.2.7 the way 0.2.6 did, for troubleshooting. Use it if something that worked before no longer does.",
           (("HERO_DEFAULTS", "026"),), "qwen-any", default="off", terminal_only=True),
)

BY_ID = {s.id: s for s in SWITCHES}

_GFX12 = re.compile(r"^gfx120[01]$", re.IGNORECASE)
_RADEON_9000 = re.compile(r"\b(?:RX\s*9\d{3}|AI\s*PRO\s*R97\d{2}|R97\d{2})\b", re.IGNORECASE)


def _small_nvidia(gpus: Iterable[Mapping[str, Any]] | None) -> bool:
    for g in gpus or []:
        if g.get("usable") is False or g.get("uma") or g.get("integrated") or (g.get("unified_gb") or 0) > 0:
            continue
        vendor = str(g.get("vendor") or "").lower()
        if vendor not in ("nvidia", "") or (vendor == "" and not re.search(r"nvidia|geforce|\brtx\b|\bgtx\b|quadro|tesla", str(g.get("name") or ""), re.IGNORECASE)):
            continue
        vram = float(g.get("vram_gb") or 0)
        if 0 < vram <= 13.0:
            return True
    return False


def _radeon_9000(gpus: Iterable[Mapping[str, Any]] | None) -> bool:
    for g in gpus or []:
        if g.get("vendor") not in (None, "", "amd"):
            continue
        arch = str(g.get("arch") or "")
        if _GFX12.match(arch) or (not arch and _RADEON_9000.search(str(g.get("name") or ""))):
            return True
    return False


def applies(switch: Switch | str, cfg: Mapping[str, Any] | None, gpus: Iterable[Mapping[str, Any]] | None, backend: str | None = None) -> bool:
    sw = BY_ID[switch] if isinstance(switch, str) else switch
    if sw.only == "qwen-any":
        return True
    backend = (cfg or {}).get("backend") or backend
    if sw.only == "qwen-gpu":
        return not (cfg or {}).get("arch") and backend in ("cuda", "hip")
    if sw.only == "qwen-cuda-12gb":
        return not (cfg or {}).get("arch") and backend == "cuda" and _small_nvidia(gpus)
    if sw.only == "qwen-radeon-9000":
        return backend == "hip" and _radeon_9000(gpus)
    return False


def applicable(cfg: Mapping[str, Any] | None, gpus: Iterable[Mapping[str, Any]] | None, backend: str | None = None) -> list[Switch]:
    gpus = list(gpus or [])
    return [s for s in SWITCHES if applies(s, cfg, gpus, backend)]


def app_switches() -> list[Switch]:
    return [s for s in SWITCHES if not s.terminal_only]


def is_set(env: Mapping[str, Any] | None, switch: Switch | str) -> bool:
    sw = BY_ID[switch] if isinstance(switch, str) else switch
    have = lambda entries: bool(entries) and all((env or {}).get(name) == value for name, value in entries)
    return have(sw.env) or have(sw.legacy)


def is_on(env: Mapping[str, Any] | None, switch: Switch | str) -> bool:
    sw = BY_ID[switch] if isinstance(switch, str) else switch
    return is_set(env, sw) != (sw.default == "on")


def set_switch(env: Mapping[str, Any] | None, switch: Switch | str, on: bool) -> dict[str, Any]:
    sw = BY_ID[switch] if isinstance(switch, str) else switch
    out = dict(env or {})
    write = on != (sw.default == "on")
    for name, value in sw.env:
        if write:
            out[name] = value
        else:
            out.pop(name, None)
    if not write:
        for name, _ in sw.legacy:
            out.pop(name, None)
    return out


def env_names() -> dict[str, Switch]:
    return {name: sw for sw in SWITCHES for name, _ in sw.env}


def env_words(name: str) -> str:
    sw = env_names()[name]
    value = dict(sw.env)[name]
    together = f"; all {len(sw.env)} speed-up rows go together" if len(sw.env) > 1 else ""
    if sw.default == "off":
        return f"{sw.label} (off by default; set {value} to turn on{together}). {sw.effect}"
    return f"{sw.label} (on by default; set {value} to turn off{together}). {sw.effect}"
