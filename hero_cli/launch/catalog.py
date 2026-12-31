from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hero_cli.launch import settings as S


class CatalogUnavailable(RuntimeError):
    pass


DENSE_GB = 5.0
SYSTEM_ROOM_GB = 10.0
DENSE_EXTRA_GB = 1.0


def _round1(n: float) -> float:
    return round(n * 10) / 10


def memory_needed(v: dict) -> float:
    if isinstance(v.get("memory_gb"), (int, float)):
        return float(v["memory_gb"])
    if v.get("mem_total") and isinstance(v.get("ram_needed_gb"), (int, float)):
        return float(v["ram_needed_gb"])
    return _round1(float(v.get("experts_gb") or v.get("ram_needed_gb") or 0) + DENSE_EXTRA_GB)


def fit_on(v: dict, ram_gb: float | None, vram_gb: float | None) -> dict[str, Any]:
    memory = memory_needed(v)
    vram = float(vram_gb or 0)
    if not ram_gb or ram_gb <= 0:
        return {"memoryGb": memory, "vramUseGb": 0.0, "ramUseGb": 0.0, "spillGb": 0.0, "known": False}
    experts = max(0.0, memory - DENSE_EXTRA_GB)
    on_gpu = max(0.0, min(experts, vram - DENSE_GB))
    ram_room = max(0.0, float(ram_gb) - SYSTEM_ROOM_GB)
    spill = max(0.0, experts - on_gpu - ram_room)
    in_ram = max(0.0, experts - on_gpu - spill)
    vram_use = min(vram, DENSE_GB + on_gpu) if vram > 0 else 0.0
    return {"memoryGb": memory, "vramUseGb": _round1(vram_use),
            "ramUseGb": _round1(in_ram + (DENSE_EXTRA_GB if vram <= 0 else 0)), "spillGb": _round1(spill), "known": True}


FITS, TIGHT, NO = "fits", "tight", "no"


def verdict(on_this_pc: str | None) -> tuple[str, str]:
    text = (on_this_pc or "").strip()
    low = text.lower()
    if not text:
        return TIGHT, "not checked (this computer's memory could not be read)"
    if low.startswith("does not fit"):
        return NO, "too big (can still try)"
    if "free disk space" in low:
        return TIGHT, "tight: needs more disk space"
    if "low-ram mode" in low:
        return FITS, "fits, a bit slower"
    if "part of its experts" in low or "read from the ssd" in low:
        base = "slow here" in low
        return (TIGHT, "tight: much read from SSD") if base else (FITS, "fits, part read from SSD")
    if low.startswith("tight"):
        return TIGHT, "tight: close other programs"
    if "fits" in low:
        return FITS, "fits"
    return TIGHT, text


@dataclass
class ModelRow:
    family: str
    family_title: str
    model: str
    id: str
    about: str
    download_gb: float
    need_vram_gb: float
    need_ram_gb: float
    spill_gb: float
    verdict: str
    words: str
    experimental: bool
    images: bool
    installed: bool
    recommended: bool = False
    mem_total: bool = False
    memory_gb: float = 0.0

    @property
    def title(self) -> str:
        return f"{self.family_title} {self.model}"


@dataclass
class Computer:
    ram_gb: float | None = None
    gpus: list[dict] = field(default_factory=list)
    disk_free_gb: float | None = None
    os: str = ""
    avx2: bool | None = None
    raw: dict = field(default_factory=dict)
    engine_vendor: str | None = None

    @property
    def usable_gpus(self) -> list[dict]:
        from hero_control import gpu_fit
        return gpu_fit.usable_cards(gpu_fit.for_vendor(self.gpus, self.engine_vendor)[0])[0]

    @property
    def ignored_gpus(self) -> list[dict]:
        from hero_control import gpu_fit
        mine, others = gpu_fit.for_vendor(self.gpus, self.engine_vendor)
        return gpu_fit.usable_cards(mine)[1] + [{**c, "why_ignored": "another make of card than this engine drives"} for c in others]

    @property
    def other_vendor_note(self) -> str | None:
        from hero_control import gpu_fit
        return gpu_fit.other_vendor_note(self.gpus, self.engine_vendor)

    @property
    def new_card_note(self) -> tuple[str, str] | None:
        import re
        from hero_control import gpu_fit
        for c in gpu_fit.usable_cards(gpu_fit.for_vendor(self.gpus, self.engine_vendor)[0])[0]:
            if c.get("vendor") == "intel" and re.search(r"Arc (?:Pro )?B\d", str(c.get("name", ""))):
                return (f"The {str(c['name']).replace('Intel ', '')} is a B-series Arc card. It is new to HERO and we have not tested it ourselves, so pictures or long answers may fail on it.",
                        "If something fails, start again with --vision off to turn pictures off, and report it with the engine log (say it is a B-series card).")
        return None

    @property
    def main_vram_gb(self) -> float:
        return max((float(g.get("vram_gb") or 0) for g in self.usable_gpus), default=0.0)

    def line(self, data_dir: str | None = None) -> str:
        g = self.usable_gpus
        if g and g[0].get("unified_gb"):
            disk = f"{self.disk_free_gb:,.0f} GB free" if self.disk_free_gb is not None else ""
            return " · ".join(x for x in (g[0].get("name", "Apple silicon"), f"{self.ram_gb:.0f} GB unified memory" if self.ram_gb else "memory unknown", disk) if x)
        card = (f"{g[0].get('name', 'GPU').replace('NVIDIA GeForce ', '').replace('AMD Radeon ', '')} {g[0].get('vram_gb', 0):.0f} GB"
                + (f" x{len(g)}" if len(g) > 1 else "")) if g else "no usable graphics card found"
        ram = f"{self.ram_gb:.0f} GB RAM" if self.ram_gb else "RAM unknown"
        disk = f"{self.disk_free_gb:,.0f} GB free" if self.disk_free_gb is not None else ""
        return " · ".join(x for x in (card, ram, disk) if x)


def installer_folder(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        return Path(explicit)
    return Path(__file__).resolve().parents[2]


def install_places(explicit: str | os.PathLike | None = None, src: str | os.PathLike | None = None) -> list:
    from hero_control import discovery
    return discovery.places(here=installer_folder(src), explicit=explicit)


def install_root(explicit: str | os.PathLike | None = None, src: str | os.PathLike | None = None) -> Path:
    from hero_control import discovery
    if explicit:
        return Path(explicit)
    env = os.environ.get("HERO_INSTALL_DIR")
    if env:
        return Path(env)
    return discovery.find_install(here=installer_folder(src))[0]


INTEL_ARC = {"0x56a1": ("Arc A750", 8.0), "0x56a2": ("Arc A580", 8.0), "0x56a0": ("Arc A770", 8.0), "0x56a5": ("Arc A380", 6.0),
             "0x56a6": ("Arc A310", 4.0), "0xe20b": ("Arc B580", 12.0), "0xe20c": ("Arc B570", 10.0), "0xe223": ("Arc Pro B70", 32.0)}


def intel_arc_cards(root: str = "/sys/class/drm") -> list[dict]:
    cards: list[dict] = []
    try:
        for dev in sorted(Path(root).glob("card[0-9]/device")):
            if (dev / "vendor").read_text().strip() != "0x8086":
                continue
            did = (dev / "device").read_text().strip().lower()
            if did not in INTEL_ARC:
                continue
            name, gb = INTEL_ARC[did]
            cards.append({"vendor": "intel", "name": "Intel " + name, "vram_gb": gb, "usable": True, "index": len(cards)})
    except OSError:
        pass
    return cards


class Catalog:

    def __init__(self, src: str | os.PathLike | None = None, root: str | os.PathLike | None = None,
                 hardware: dict | None = None):
        self.src = installer_folder(src)
        self.places = install_places(root, self.src)
        self.root = Path(root) if root else (self.places[0].path if self.places else install_root(None, self.src))
        mcp = self.src / "tools" / "hero_mcp.py"
        if not mcp.is_file() or not (self.src / "setup.py").is_file():
            raise CatalogUnavailable(
                "This Terminal does not carry the model list. Install it again with the one-line installer, "
                "or run `hero launch` from a full HERO folder (the folder with setup.py).")
        self.root.mkdir(parents=True, exist_ok=True)
        name = "hero_mcp_for_launch"
        mod = sys.modules.get(name)
        if mod is None:
            if str(self.src) not in sys.path:
                sys.path.insert(0, str(self.src))
            spec = importlib.util.spec_from_file_location(name, mcp)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            real = sys.stdout
            sys.stdout = sys.stderr
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.stdout = real
        self.mcp = mod
        self.hero = mod.HERO(self.root, self.src)
        self._mcp_data_dir = self.hero.data_dir
        self.hero.data_dir = self.data_dir
        self._hardware_override = hardware

    def hardware(self, fresh: bool = False) -> dict:
        if self._hardware_override is not None:
            hw = dict(self._hardware_override)
            hw.setdefault("disk_free_gb", self.hero.disk_free(self.hero.data_dir()))
            return hw
        hw = dict(self.hero.hardware(fresh=fresh))
        hw["gpus"] = self._admit_old_nvidia(list(hw.get("gpus") or []))
        if not hw.get("gpus") and not str(hw.get("os", "")).startswith("Windows"):
            arc = intel_arc_cards()
            if arc:
                hw["gpus"] = arc
        return hw

    @staticmethod
    def _admit_old_nvidia(gpus: list[dict]) -> list[dict]:
        def arch(g: dict) -> int:
            try:
                return int(g.get("arch"))
            except (TypeError, ValueError):
                return 0
        old = [g for g in gpus if g.get("vendor") == "nvidia" and 60 <= arch(g) <= 70 and not g.get("usable", True)]
        if not old:
            return gpus
        if any(g.get("usable", True) for g in gpus):
            return gpus
        return [({**g, "usable": True, "problem": None,
                  "note": "experimental: the CUDA 12 engine (docs/OLDER_GPUS.md)"} if g in old else g) for g in gpus]

    def computer(self, fresh: bool = False) -> Computer:
        hw = self.hardware(fresh)
        return Computer(ram_gb=hw.get("ram_gb"), gpus=list(hw.get("gpus") or []), disk_free_gb=hw.get("disk_free_gb"),
                        os=str(hw.get("os") or ""), avx2=(hw.get("cpu") or {}).get("avx2"), raw=hw,
                        engine_vendor=self.engine_vendor(hw))

    def installed_backend(self) -> str | None:
        try:
            from hero_control import engine_component as ec
            rep = ec.status()
            if rep.get("usable"):
                return (rep.get("engine") or {}).get("backend")
        except Exception:
            pass
        return None

    def engine_vendor(self, hw: dict | None = None) -> str | None:
        from hero_control import gpu_fit
        hw = hw if hw is not None else self.hardware()
        return gpu_fit.pick_vendor(list(hw.get("gpus") or []), self.installed_backend())

    def tables(self):
        models, families, contexts, source = self.hero.tables()
        return models, families, list(contexts), source

    def contexts(self) -> list[int]:
        return [int(c) for c in self.tables()[2]]

    def contexts_for(self, family: str | None, model: str | None = None) -> list[int]:
        return self.contexts()

    def recommendation(self, hw: dict | None = None) -> dict:
        return self.hero.recommend(hw or self.hardware())

    def rows(self, hw: dict | None = None) -> list[ModelRow]:
        hw = hw or self.hardware()
        comp = Computer(ram_gb=hw.get("ram_gb"), gpus=list(hw.get("gpus") or []), engine_vendor=self.engine_vendor(hw))
        vram = comp.main_vram_gb
        rec = self.recommendation(hw)
        out: list[ModelRow] = []
        for fam in self.hero.model_table(hw):
            for size in fam["sizes"]:
                f = fit_on(size, hw.get("ram_gb"), vram)
                cat, words = verdict(size.get("on_this_pc"))
                out.append(ModelRow(
                    family=fam["family"], family_title=fam["title"], model=size["model"], id=size["id"],
                    about=size["about"], download_gb=float(size["download_gb"]), need_vram_gb=f["vramUseGb"],
                    need_ram_gb=f["ramUseGb"], spill_gb=f["spillGb"], verdict=cat, words=words,
                    experimental=bool(size.get("experimental") or fam.get("experimental")), images=bool(size.get("images")),
                    installed=bool(size.get("installed")) or self.installed_config(str(size["id"])) is not None, mem_total=bool(size.get("mem_total")),
                    memory_gb=float(size.get("memory_gb") or 0),
                    recommended=(rec.get("family") == fam["family"] and rec.get("model") == size["model"])))
        return out

    def resolve(self, model: str, family: str | None = None) -> tuple[str, str]:
        models, families, _ctx, _src = self.tables()
        names = list(models)
        match = next((n for n in names if n.lower() == model.lower()), None)
        if match is None:
            near = S.closest(model, names)
            raise ValueError(f"There is no model called '{model}'." + (f" Did you mean '{near}'?" if near else "")
                             + " Models: " + ", ".join(names) + ".")
        if family is not None and family not in families:
            near = S.closest(family, list(families))
            raise ValueError(f"There is no model family called '{family}'." + (f" Did you mean '{near}'?" if near else "")
                             + " Families: " + ", ".join(families) + ".")
        offered = [f for f in families if match in self.hero.sizes_of(models, f)]
        if family is not None:
            if family not in offered:
                raise ValueError(f"{families[family]['title']} has no size {match}. It offers: "
                                 + ", ".join(self.hero.sizes_of(models, family)) + ".")
            return family, match
        if not offered:
            raise ValueError(f"{match} is not offered by any model family here.")
        return ("qwen" if "qwen" in offered else offered[0]), match

    def tag_of(self, family: str, model: str) -> str:
        _m, families, _c, _s = self.tables()
        return (families[family].get("tag", "") + model).lower()

    def model_folder(self, base: Path, family: str, model: str) -> Path:
        _m, families, _c, _s = self.tables()
        models = Path(base) / "models"
        own = models / (families[family].get("tag", "") + model)
        lower = models / self.tag_of(family, model)
        for candidate in (own, lower):
            if candidate.is_dir():
                return candidate
        try:
            for entry in models.iterdir():
                if entry.name.lower() == lower.name and entry.is_dir():
                    return entry
        except OSError:
            pass
        return own

    def kv_gb(self, tokens: int, kv: str = "int8") -> float:
        mod = self.hero.setup_module()
        table = getattr(mod, "UD_FIT_KV_BYTES", None) or {"fp16": 2112, "int8": 1056, "q4_0": 576, "k8v4": 816}
        return tokens * 13 * table.get(kv, 1056) / 1e9

    def max_context(self, family: str, model: str, hw: dict | None = None) -> int | None:
        hw = hw or self.hardware()
        if hw.get("mac") and hw.get("ram_gb"):
            mac = self.hero.mac()
            if mac is not None:
                return int(mac.recommend_context(float(hw["ram_gb"])))
        usable = [g for g in hw.get("gpus") or [] if g.get("usable", True)]
        vram = max((float(g.get("vram_gb") or 0) for g in usable), default=12.0)
        rec = 32768 if vram < 14 else 65536 if vram < 20 else 131072
        if usable and all(g.get("vendor") == "intel" for g in usable):
            rec = 8192 if vram < 10 else 16384 if vram < 20 else 32768
        mod = self.hero.setup_module()
        models = self.tables()[0]
        if mod is not None and models[model].get("budget"):
            try:
                if mod.unsloth_budget(model, hw.get("ram_gb") or 0.0):
                    rec = 8192 if vram < 14 else 32768
            except Exception:
                pass
        if mod is not None and hasattr(mod, "ram_ctx") and hw.get("ram_gb"):
            try:
                rec = min(rec, int(mod.ram_ctx(model, hw["ram_gb"], False)))
            except Exception:
                pass
        if usable:
            from hero_control import vram_fit
            best = max(usable, key=lambda g: float(g.get("vram_gb") or 0))
            rec = vram_fit.fit_context(f"{family} {model}", float(best.get("vram_gb") or 0), rec, "int8", 300,
                                       str(best.get("vendor") or ""))
        return rec

    def engine_backend(self) -> str | None:
        installed = self.installed_backend()
        if installed:
            return installed
        for g in self.computer().usable_gpus:
            v = str(g.get("vendor") or "").lower()
            if g.get("unified_gb") or v == "apple":
                return "metal"
            return {"nvidia": "cuda", "amd": "hip", "intel": "sycl"}.get(v)
        return None

    def reader_state(self) -> str:
        try:
            from hero_control import engine_component as ec
            rep = ec.status()
            exe = (rep.get("engine") or {}).get("exe") if rep.get("usable") else None
        except Exception:
            exe = None
        if not exe:
            return "unknown"
        from hero_control import vision_reader as VR
        found = VR.find(Path(str(exe)).parent, os.name == "nt")
        return "present" if (found["cpu"] or found["gpu"]) else "missing"

    def picture_default(self, images: bool) -> str:
        from hero_control import vision_reader as VR
        if not images or self.reader_state() == "missing":
            return "off"
        if self.is_mac():
            return VR.default_mode(None, unified=True)
        comp = self.computer()
        vram = comp.main_vram_gb
        return VR.default_mode(vram, "intel" if comp.engine_vendor == "intel" else "") if vram > 0 else "cpu"

    def is_mac(self) -> bool:
        return self.engine_backend() == "metal"

    def installed_configs(self) -> list[dict]:
        out, seen = [], set()
        for path in self.hero.configs():
            seen.add(path.name)
            d = self.hero.describe_config(path)
            d["path"] = str(path)
            out.append(d)
        for place in self.places:
            if place.path == self.root:
                continue
            from hero_control import discovery
            for path in discovery.config_files(place.path):
                if path.name in seen:
                    continue
                seen.add(path.name)
                d = self.hero.describe_config(path)
                d["path"] = str(path)
                out.append(d)
        return out

    def installed_config(self, tag: str) -> Path | None:
        name = f"hero-{tag.lower()}.json"
        for folder in [self.root, *[p.path for p in self.places if p.path != self.root]]:
            p = folder / name
            if p.is_file():
                return p
        return None

    def data_dir_choice(self) -> tuple[Path, str]:
        from hero_control import discovery
        return discovery.data_dir(Path(self._mcp_data_dir()))

    def data_dir(self) -> Path:
        return self.data_dir_choice()[0]

    def data_dir_for(self, family: str | None, model: str | None) -> Path:
        if family and model:
            path = self.installed_config(self.tag_of(family, model))
            if path is not None:
                try:
                    from hero_control import discovery
                    found = discovery.footprint(json.loads(path.read_text(encoding="utf-8-sig")), path).data_dir
                    if found is not None:
                        return found
                except (OSError, ValueError):
                    pass
        return self.data_dir()

    def disk_free(self, path: str | os.PathLike) -> float | None:
        return self.hero.disk_free(Path(path))
