from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODES = ("auto", "mtp", "dflash2", "off")
DEFAULT_MODE = "auto"
LABELS = {"auto": "Auto (recommended)", "mtp": "MTP", "dflash2": "DFlash2", "off": "Off"}
DRAFTERS = ("mtp", "dflash2", "off")


@dataclass(frozen=True)
class Suggestion:
    drafter: str
    faster_everywhere: bool
    evidence: str


SUGGESTED: dict[str, Suggestion] = {
    "strix_halo": Suggestion("mtp", False, "gfx1151: faster on chat, code and json; slower on tool_call (-6%)"),
    "blackwell": Suggestion("mtp", False, "sm_120 (RTX 5070, 12 GB): faster on code; slower on chat (-1%)"),
    "rdna4": Suggestion("mtp", False, "gfx1201 (R9700): slower on every prompt"),
    "ampere": Suggestion("mtp", False, "sm_86 (RTX 3060, 12 GB): slower on every prompt"),
    "other": Suggestion("mtp", False, "not measured on this kind of card"),
}

ARCH_CLASS = (
    (re.compile(r"^gfx1151$"), "strix_halo"),
    (re.compile(r"^gfx120[01]$"), "rdna4"),
    (re.compile(r"^sm_12\d$"), "blackwell"),
    (re.compile(r"^sm_86$"), "ampere"),
)


def card_class(archs: Any) -> str:
    for arch in ([archs] if isinstance(archs, str) else list(archs or [])):
        for pattern, name in ARCH_CLASS:
            if pattern.match(str(arch).strip().lower()):
                return name
    return "other"


def suggest(klass: str) -> str:
    row = SUGGESTED.get(klass) or SUGGESTED["other"]
    return "dflash2" if row.drafter == "dflash2" and row.faster_everywhere else "mtp"


REPO = "incoai/Qwen3.8-Flash-Next-DFlash2"
REVISION = "a22a1744e85c17364dcc54a6a420af7135d4c7f6"
LICENSE = "Apache-2.0"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
FILES = (
    ("config.json", 1236, "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9"),
    ("model.safetensors", 1206140008, "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f"),
)
DOWNLOAD_GB = 1.2
PACK_GB = 0.76
PACK_NAME = "qwen3.8-flash-next-dflash2.q8.pack"
VRAM_GB = 1.2
FOLDER = "dflash2"

SUPPORTED_FAMILIES = ("qwen", "gyro")
_SUPPORTED_NAME = re.compile(r"^qwen3\.8-flash-next(-gyro-[a-z0-9._-]+|-(q|iq|tq)\d[a-z0-9_.]*)?$", re.IGNORECASE)


def supported_model(model_name: str | None = None, family: str | None = None) -> bool:
    if family is not None:
        return family.lower() in SUPPORTED_FAMILIES
    return bool(model_name and _SUPPORTED_NAME.match(str(model_name)))


def pack_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / FOLDER / PACK_NAME


def pack_ready(data_dir: str | Path | None) -> bool:
    try:
        return bool(data_dir) and pack_path(data_dir).is_file() and pack_path(data_dir).stat().st_size > (1 << 20)
    except OSError:
        return False


@dataclass
class Decision:
    asked: str
    drafter: str
    note: str = ""
    flags: tuple[str, ...] = ()


def normalize(value: Any) -> str:
    text = str(value if value is not None else DEFAULT_MODE).strip().lower()
    return text if text in MODES else DEFAULT_MODE


ENGINE_SERVES_DFLASH2 = False

DIDNT_FIT = "DFlash2 didn't fit"
NOT_HERE = "DFlash2 isn't available in this mode"
NOT_SUPPORTED = "DFlash2 is for Qwen3.8-Flash-Next only"
NOT_DOWNLOADED = "the DFlash2 drafter isn't downloaded yet"
NOT_SERVED = NOT_HERE
REASONS = (DIDNT_FIT, NOT_HERE, NOT_SUPPORTED, NOT_DOWNLOADED)


def mtp_line(reason: str) -> str:
    return f"Drafting: MTP ({reason})"


def decide(mode: Any, *, klass: str, model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None) -> Decision:
    asked = normalize(mode)
    if asked == "off":
        return Decision(asked, "off")
    want = suggest(klass) if asked == "auto" else asked
    if want != "dflash2":
        return Decision(asked, "mtp")
    if not supported_model(model_name, family):
        return Decision(asked, "mtp", NOT_SUPPORTED if asked == "dflash2" else "")
    if not ENGINE_SERVES_DFLASH2:
        return Decision(asked, "mtp", NOT_SERVED if asked == "dflash2" else "")
    if not pack_ready(data_dir):
        return Decision(asked, "mtp", NOT_DOWNLOADED)
    return Decision(asked, "dflash2", flags=("--draft", "dflash2", "--draft-model", str(pack_path(data_dir))))


def needs_pack(mode: Any, *, klass: str, model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None) -> bool:
    asked = normalize(mode)
    want = suggest(klass) if asked == "auto" else asked
    return want == "dflash2" and ENGINE_SERVES_DFLASH2 and supported_model(model_name, family) and not pack_ready(data_dir)


DRAFT_FLAGS = {"--draft": True, "--draft-model": True}


def strip_draft_flags(args: list[Any]) -> list[str]:
    out: list[str] = []
    items = [str(a) for a in args]
    i = 0
    while i < len(items):
        if items[i] in DRAFT_FLAGS:
            i += 2 if i + 1 < len(items) and not items[i + 1].startswith("--") else 1
            continue
        out.append(items[i])
        i += 1
    return out


def data_dir_of(args: list[Any]) -> Path | None:
    items = [str(a) for a in args]
    for flag, up in (("--pack", 2), ("--mtp", 2)):
        if flag in items and items.index(flag) + 1 < len(items):
            path = Path(items[items.index(flag) + 1])
            if flag == "--mtp" and path.name.isdigit():
                continue
            return path.parents[up - 1] if len(path.parents) >= up else None
    return None


def apply(cfg: dict[str, Any], *, klass: str, data_dir: str | Path | None = None, family: str | None = None) -> Decision:
    from hero_control import draft_layer
    decision = decide(cfg.get("drafting"), klass=klass, model_name=cfg.get("model_name"), family=family, data_dir=data_dir)
    if cfg.get("drafting") is None and decision.drafter == "mtp":
        return decision
    args = strip_draft_flags(cfg.get("args") or [])
    if decision.drafter == "off":
        cfg["mtp"] = False
        cfg["args"] = args
        draft_layer.apply(cfg)
    else:
        if cfg.get("drafting") is not None and normalize(cfg.get("drafting")) != "off" and cfg.get("mtp") is False:
            cfg["mtp"] = True
        cfg["args"] = args + list(decision.flags)
    return decision


_ON = re.compile(r"DFlash2 drafter on\b")


def fallback_note(log_text: str) -> str:
    text = str(log_text or "")
    if _ON.search(text):
        return ""
    if "--draft dflash2" not in text:
        return ""
    low = text.lower()
    if "it is for one card and the cli run" in low or "needs a native pack" in low or "it needs --mtp" in low:
        reason = NOT_HERE
    else:
        reason = DIDNT_FIT
    return mtp_line(reason)


def summary_line(decision: Decision, engine_note: str = "") -> str:
    if engine_note:
        return engine_note
    if decision.note:
        return mtp_line(decision.note)
    return f"Drafting: {LABELS.get(decision.drafter, decision.drafter) if decision.drafter != 'mtp' else 'MTP'}"


_pending_note = ""


def remember_note(note: str) -> None:
    global _pending_note
    _pending_note = note or ""


def take_note() -> str:
    global _pending_note
    note, _pending_note = _pending_note, ""
    return note


def engine_info(args: list[Any], log_text: str = "", note: str = "") -> dict[str, str]:
    items = [str(a) for a in args]
    asked_dflash2 = any(items[i] == "--draft" and i + 1 < len(items) and items[i + 1] == "dflash2" for i in range(len(items)))
    fell_back = fallback_note(log_text) if asked_dflash2 else ""
    if asked_dflash2 and not fell_back:
        return {"drafting": "dflash2", "drafting_note": ""}
    drafter = "mtp" if "--mtp" in items else "off"
    text = fell_back or (mtp_line(note) if note and drafter == "mtp" else "")
    return {"drafting": drafter, "drafting_note": text}
