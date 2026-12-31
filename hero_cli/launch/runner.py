from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from hero_control import atomic as _atomic_mod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from hero_cli.launch import access as acc
from hero_cli.launch import modelstate
from hero_cli.launch import settings as S
from hero_cli.launch.catalog import Catalog, CatalogUnavailable

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"


def install_isolation_words(catalog, data_dir: str | os.PathLike | None = None) -> list[str]:
    chosen = data_dir or os.environ.get("HERO_DATA_DIR")
    places = getattr(catalog, "places", None) or []
    if not chosen or not places or places[0].source == "explicit":
        return []
    main = Path(places[0].path)
    try:
        inside = os.path.commonpath([os.path.abspath(main), os.path.abspath(chosen)]) == os.path.abspath(chosen)
    except ValueError:
        inside = False
    if inside:
        return []
    return [f"HERO is using the earlier install in {main} ({places[0].configs} saved model setting(s) and its engine settings), not a clean one in "
            f"{chosen}: the data folder only says where model files are kept. To test from scratch, use a new user account or remove the earlier install first."]


GYRO_METAL_ENGINE = (0, 1, 47)


def version_tuple(version: str | None) -> tuple[int, ...]:
    m = re.match(r"\d+(?:\.\d+)*", str(version or "").strip())
    return tuple(int(x) for x in m.group(0).split(".")) if m else ()


def python_failure(lines: list[str]) -> str | None:
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith("Traceback (most recent call last)"):
            for line in lines[i + 1:]:
                if line.strip() and not line[:1].isspace():
                    return line.strip()[:300]
            return None
    return None


def argparse_failure(lines: list[str]) -> str:
    for line in reversed(lines):
        found = re.match(r"\s*(?:setup|hero)(?:\.py)?: error: (.+)", line)
        if found:
            return found.group(1).strip()[:300]
    return ""


def missing_file(failure: str) -> bool:
    return failure.startswith(("ModuleNotFoundError", "ImportError", "FileNotFoundError"))


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


class LaunchError(RuntimeError):

    def __init__(self, text: str, next: str = "", code: int = 6):
        super().__init__((text + " " + next).strip())
        self.text, self.next, self.code = text, next, code


def setup_failure(lines: list[str], err: str, hint: str, details: str | None, own_files: bool) -> LaunchError:
    err = err or argparse_failure(lines)
    crashed = python_failure(lines) if not err else None
    if crashed:
        where = f" The whole setup output is in {details}." if details else ""
        if missing_file(crashed):
            return LaunchError(f"The model could not be installed. A file that setup needs is missing from this HERO install ({crashed}).",
                               "Update HERO (`hero update`) and run it again." + where, 6)
        if crashed.startswith("PermissionError"):
            folder = re.findall(r"'([^']+)'", crashed)
            shown = folder[-1] if folder else None
            try:
                shown = str(Path(shown).parent) if shown and Path(shown).name in ("models", "packs", "mtp") else shown
            except (OSError, ValueError):
                pass
            return LaunchError("The model could not be installed. " + (f"Windows would not let HERO write to {shown}" if shown else
                               "Windows would not let HERO write to a folder") + " (access denied).",
                               "Pick a folder you own for the model files (the Folder step, or --data-dir D:\\HERO-models) and start again. "
                               "Nothing was downloaded." + where, 6)
        return LaunchError(f"The model could not be installed. Setup stopped with an error ({crashed}).", "Run it again." + where, 6)
    return LaunchError("The model could not be installed." + (f" {capital(err.rstrip('.'))}." if err else ""),
                       (hint or ("Run it again: finished steps are skipped." if own_files else
                                 "Run it again: finished steps are skipped and a download continues where it stopped."))
                       + (f" Details: {details}" if details else ""), 6)


class Cancelled(LaunchError):
    def __init__(self):
        super().__init__("Stopped. Nothing was changed on your computer beyond files already downloaded.", "", 130)


@dataclass
class Event:
    stage: str
    text: str
    pct: float | None = None
    level: str = "info"
    data: dict = field(default_factory=dict)


@dataclass
class Result:
    profile: str
    urls: list[str]
    key: str | None
    tune_word: str | None
    notices: list[str]
    config: str
    tunnel: str | None = None
    serving: bool = True
    engine_problem: str | None = None
    final_text: str = ""
    reused: bool = False


NO_ENGINE_NEXT = ("Update HERO (`hero update`) and run `hero launch` again. Nothing was downloaded, and any model files you already have are kept.")

STAGES = ("engine", "model", "config", "tune", "start", "access")

NO_ENGINE_STEP = ("run `hero update` to get the newest engines and start again; if this stays, your graphics card is not one HERO supports yet, "
                  "and the model files stay on this computer for when it is")

NO_GPU_PREFIX = "no graphics card that HERO can use was found"
NO_GPU_STEP = ("HERO needs an NVIDIA or AMD graphics card, an Intel Arc card or an Apple Silicon Mac, and there is no CPU-only engine for this "
                "computer. Run HERO on a computer that has one; the model files stay here")


def no_gpu_words(names: list[str] | None = None) -> str:
    names = [n for n in (names or []) if n]
    if names:
        return f"{NO_GPU_PREFIX}; this computer has {', '.join(names[:3])}"
    return NO_GPU_PREFIX


def _step_for(reason: str) -> str:
    return NO_GPU_STEP if reason.startswith(NO_GPU_PREFIX) else NO_ENGINE_STEP


def no_engine_warning(reason: str) -> str:
    reason = reason.strip().rstrip(".")
    if reason.startswith(NO_GPU_PREFIX):
        return (f"HERO can't run on this computer: {reason}. The model will download, but it will not run here "
                f"(next step: {NO_GPU_STEP}).")
    return (f"HERO couldn't find an engine for this computer ({reason}). The model will download, but it may not run until you install "
            f"the right engine (next step: {NO_ENGINE_STEP}).")


def no_engine_final(reason: str, name: str = "") -> str:
    reason = reason.strip().rstrip(".")
    if reason.startswith(NO_GPU_PREFIX):
        return f"The model is ready, but HERO can't start it on this computer: {reason}. Next step: {NO_GPU_STEP}."
    return (f"The model is ready, but HERO can't start it yet: it couldn't find an engine for this computer ({reason}). "
            f"Next step: {NO_ENGINE_STEP}. The model files stay on this computer.")


def tune_words(result: dict | None, code: int | None = None) -> tuple[str, str]:
    if not result:
        return "failed", "The tuner did not finish, so the standard settings run. Nothing was changed."
    out = result.get("outcome")
    if out == "improved":
        gain = result.get("gain_pct")
        return "faster", (f"Done: answers are about {gain:.0f}% faster with the tuned settings." if isinstance(gain, (int, float))
                          else "Done: the tuned settings are faster.")
    if out == "default_confirmed":
        return "already fastest", "Your computer already runs at its best with the standard settings. Nothing needed changing."
    if out == "inconclusive":
        return "busy PC", ("The computer was too busy to tell a real gain from noise, so the standard settings run. "
                           "Close other programs and tune again later (hero tune auto).")
    if out == "cancelled":
        return "stopped", "Tuning was stopped. Your settings were not changed."
    return "failed", (result.get("message") or "Tuning could not run here.") + " The standard settings run."


def runtime_max_wait() -> int:
    from hero_control import runtime
    return int(runtime.MAX_START_WAIT)


def read_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def desc_matches(desc: dict, s: S.LaunchSettings) -> bool:
    if s.context and desc.get("context") != s.context:
        return False
    want_kv = s.kv or ("int8" if (s.context or 32768) > 8192 else "fp16")
    if desc.get("kv") not in (None, want_kv) and (s.context or 32768) > 8192:
        return False
    images = desc.get("images") or "off"
    if s.vision is None:
        return True
    if (s.vision == "off") != (images == "off"):
        return False
    if s.vision in ("gpu", "cpu") and images != s.vision:
        return False
    return True


def _inside(path: Path, folder: Path) -> bool:
    a, b = os.path.normcase(str(path)), os.path.normcase(str(folder))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def files_present(cfg: dict) -> list[str]:
    missing = []
    for tok in cfg.get("args") or []:
        if isinstance(tok, str) and tok.lower().endswith(".gguf") and not Path(tok).exists():
            missing.append(tok)
    for flag in ("--pack", "--mtp"):
        args = [str(a) for a in cfg.get("args") or []]
        if flag in args and args.index(flag) + 1 < len(args) and not Path(args[args.index(flag) + 1]).exists():
            missing.append(args[args.index(flag) + 1])
    vision = cfg.get("vision")
    if isinstance(vision, dict) and vision.get("mmproj") and not Path(str(vision["mmproj"])).exists():
        missing.append(str(vision["mmproj"]))
    return missing


def apply_choices(cfg: dict, s: S.LaunchSettings) -> dict:
    import copy
    cfg = copy.deepcopy(cfg)
    args = [str(a) for a in cfg.get("args") or []]

    def put(flag: str, value: str) -> None:
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                args[i + 1] = value
                return
            args.insert(i + 1, value)
        else:
            args.extend([flag, value])

    if s.context:
        put("--max-context", str(int(s.context)))
    kv = s.kv or ("int8" if (s.context or 32768) > 8192 else "fp16")
    if "--kv" in args or s.kv:
        put("--kv", kv)
    if s.vision == "off":
        args = [a for a in args if a != "--vision"]
        cfg.pop("vision", None)
    elif s.vision and "--vision" not in args:
        args.append("--vision")
    cfg["args"] = args
    return cfg


def apply_cards(cfg: dict, gpus: "list[int] | dict | None") -> None:
    if isinstance(gpus, dict):
        for k in ("gpu", "gpu_order", "gpu_none", "gpu_roles", "gpu_cards"):
            cfg.pop(k, None)
        cfg.update(gpus)
        cfg["gpus_asked"] = True
        cfg.pop("hip_ordinal", None)
        on = gpus.get("gpu")
        if isinstance(on, list) and len(on) > 1:
            cfg["layer_split"] = cfg.get("layer_split") or "auto"
        else:
            cfg.pop("layer_split", None)
        return
    if not gpus:
        return
    for k in ("gpu_roles", "gpu_cards", "gpu_none"):
        cfg.pop(k, None)
    gpus = [int(g) for g in gpus]
    cfg["gpu"] = gpus[0] if len(gpus) == 1 else gpus
    cfg["gpus_asked"] = True
    cfg.pop("hip_ordinal", None)
    if len(gpus) > 1:
        cfg["layer_split"] = cfg.get("layer_split") or "auto"
    else:
        cfg.pop("layer_split", None)


def installed_cards(base: dict | None) -> list[int] | None:
    if not isinstance(base, dict) or not (base.get("gpus_asked") or base.get("gpu_roles")):
        return None
    g = base.get("gpu")
    if g is None or g == "":
        return None
    try:
        cards = [int(str(x).strip()) for x in (g if isinstance(g, (list, tuple)) else str(g).split(",")) if str(x).strip() != ""]
    except ValueError:
        return None
    return cards or None


def cards_for_launch(s: S.LaunchSettings, catalog, ram_gb: float | None = None, base: dict | None = None) -> "list[int] | dict | None":
    if s.gpu_roles:
        try:
            from hero_control import gpu_roles
            comp = catalog.computer()
            cards = gpu_roles.rows(comp.gpus, comp.engine_vendor)
            named = {int(k): v for k, v in s.gpu_roles.items()}
            roles = gpu_roles.normalize({int(c.get("index", 0)): named.get(int(c.get("index", 0)), "off") for c in cards}, cards)
            return gpu_roles.mirror(roles, cards)
        except Exception:
            return None
    if s.gpus:
        return [int(g) for g in s.gpus]
    if installed_cards(base) or (isinstance(base, dict) and base.get("gpu_roles")):
        return None
    try:
        from hero_control import gpu_roles
        comp = catalog.computer()
        if len(comp.usable_gpus) < 2:
            return None
        cards = gpu_roles.rows(comp.gpus, comp.engine_vendor)
        rec = gpu_roles.recommend(cards, comp.engine_vendor)["roles"]
        return gpu_roles.order(rec, cards) or None
    except Exception:
        return None


_SETUP_LOG_NAME = re.compile(r"^hero-[A-Za-z0-9_.-]+\.log$")


def own_log_path(base: dict) -> str | None:
    value = base.get("log")
    if not isinstance(value, str) or not value.strip():
        return None
    return None if _SETUP_LOG_NAME.match(Path(value.replace("\\", "/")).name) else value


def derive_config(base: dict, s: S.LaunchSettings, *, bool_flags: frozenset[str], log: str | None = None, gpus: "list[int] | dict | None" = None) -> dict:
    from hero_control import tune_knobs
    cfg = json.loads(json.dumps(base))
    cfg["host"] = acc.host_for(s.access)
    cfg["port"] = int(s.port)
    if s.api_key:
        cfg["api_key"] = s.api_key
    elif s.no_key and s.access != "local":
        cfg["api_key"] = "none"
    else:
        cfg.pop("api_key", None)
    if s.drafting:
        cfg["drafting"] = s.drafting
    cfg.setdefault("exe", "component:hero-engine")
    cfg["open_browser"] = False
    if isinstance(cfg.get("args"), list):
        cfg["args"] = [a for a in cfg["args"] if a != "--open"]
    if log and not own_log_path(base):
        cfg["log"] = log
    apply_cards(cfg, gpus)
    from hero_control import drafting as _drafting
    drafting_off = _drafting.normalize(s.drafting if s.drafting is not None else cfg.get("drafting")) == "off"
    if s.mtp == "off" or drafting_off:
        from hero_control import draft_layer
        cfg["mtp"] = False
        draft_layer.apply(cfg)
    elif s.mtp == "on":
        cfg["mtp"] = True
    if s.extra:
        a_changes, e_changes = S.as_argv_changes(s.extra, bool_flags)
        cfg["args"] = tune_knobs.apply_to_argv([str(x) for x in cfg.get("args") or []], a_changes)
        if e_changes:
            cfg["env"] = tune_knobs.apply_to_env(dict(cfg.get("env") or {}), e_changes)
    from hero_control import draft_layer
    draft_layer.apply(cfg)
    return cfg


def write_private(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".launch-cfg-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write((json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        _atomic_mod.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    if WINDOWS:
        try:
            from hero_control import private_files
            private_files.restrict_to_current_user(path, directory=False)
        except Exception:
            pass


def launch_dir() -> Path:
    from hero_control import paths
    d = paths.state_base() / "launch"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_text(dl: dict, already: bool, label: str | None = None) -> str:
    if already:
        return f"The model files are already on this computer ({dl['total_gb']:.1f} GB); checking them"
    return f"{label}: {dl['done_gb']:.1f} of {dl['total_gb']:.1f} GB" if label else f"Downloading {dl['done_gb']:.1f} of {dl['total_gb']:.1f} GB"


_END = object()


def _elapsed(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds} s" if seconds < 90 else f"{seconds // 60} min"


class Runner:
    def __init__(self, s: S.LaunchSettings, *, catalog: Catalog | None = None, emit: Callable[[Event], None] | None = None,
                 cancel: threading.Event | None = None, feed: str | None = None, python: str | None = None,
                 components_dir: str | None = None, hardware: dict | None = None,
                 confirm: Callable[[str, str], bool] | None = None, assume_yes: bool = False, move_data: bool = False,
                 retune: bool = False, restart: bool = False, confirm_restart: Callable[[str, str], bool] | None = None,
                 after_check: Callable[[], None] | None = None):
        self.s = s
        self.after_check = after_check
        self.restart = restart
        self.confirm_restart = confirm_restart
        self._stop_first: list[str] = []
        self.retune = retune
        self.move_data = move_data
        self.confirm = confirm
        self.assume_yes = assume_yes
        self.engine_problem: str | None = None
        self._catalog = catalog
        self.emit_cb = emit or (lambda e: None)
        self.cancel = cancel or threading.Event()
        self.feed = feed
        self.python = python or sys.executable
        self.components_dir = components_dir
        self.hardware_override = hardware
        self.children: list[subprocess.Popen] = []
        self.notices: list[str] = []
        self.identity_notes: list[str] = []
        self.tune_result: dict | None = None
        self.config_path: Path | None = None
        self._own_checked = False

    def emit(self, stage: str, text: str, pct: float | None = None, level: str = "info", **data: Any) -> None:
        self.emit_cb(Event(stage, text, pct, level, data))

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    @property
    def catalog(self) -> Catalog:
        if self._catalog is None:
            try:
                self._catalog = Catalog(hardware=self.hardware_override)
            except CatalogUnavailable as e:
                raise LaunchError(str(e), "", 5) from None
        return self._catalog

    @property
    def name(self) -> str:
        return S.slug(self.s.name or (self.s.model or "model") + "-" + S.context_label(self.s.context).lower())

    @property
    def profile(self) -> str:
        return "launch-" + self.name

    def _env(self) -> dict[str, str]:
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env.pop("HERO_NO_ACQUIRE", None)
        if self.components_dir:
            env["HERO_COMPONENTS_DIR"] = self.components_dir
        return env

    def _spawn(self, argv: list[str], *, env: dict | None = None, cwd: str | None = None) -> subprocess.Popen:
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env=env or self._env(), cwd=cwd, bufsize=1, **kw)
        self.children.append(p)
        return p

    def _stop_children(self) -> None:
        for p in self.children:
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=15)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass

    def _cli(self, *args: str) -> list[str]:
        return [self.python, str(ROOT / "hero.py"), *args]

    def warn_wsl_amd(self) -> None:
        try:
            from hero_control import engine_component as ec
            note = ec.wsl_amd_note("hip") and ec.wsl_amd_note(ec.detect_backend()[0])
        except Exception:
            return
        if note:
            self.emit("engine", note, level="warn")
            if note not in self.notices:
                self.notices.append(note)

    def ensure_engine(self) -> None:
        self.warn_wsl_amd()
        self.emit("engine", "Checking the engine for this computer…")
        from hero_control import engine_component as ec
        root = Path(self.components_dir) if self.components_dir else None
        report = ec.status(root)
        stale = None
        if report.get("usable"):
            eng = report["engine"]
            stale = self.stale_engine(eng.get("version"))
            if not stale:
                self.emit("engine", f"Engine {eng['version']} ({eng['backend']}) is installed.", 100)
                return
        feed = self.feed or os.environ.get("HERO_UPDATE_FEED")
        if stale:
            self.emit("engine", stale + " Looking for a newer one…", 0, level="warn")
        else:
            self.emit("engine", "No engine is installed yet. Getting the one for your graphics card…", 0)
        argv = self._cli("update", "--no-control", "--output", "jsonl")
        if feed:
            argv += ["--feed", feed]
        if self.components_dir:
            argv += ["--components-dir", self.components_dir]
        env = self._env()
        for key, value in self.s.extra.items():
            if not key.startswith("--") and value.lower() not in ("off", "unset", "none"):
                env[key] = value
        p = self._spawn(argv, env=env)
        last = None
        tail: list[str] = []
        for line in p.stdout:
            self.check_cancel()
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                tail.append(line)
                continue
            if ev.get("event") == "progress":
                self.emit("engine", f"Downloading the engine… {ev.get('percent', 0)}%", float(ev.get("percent", 0)))
            elif ev.get("event") in ("phase", "waiting"):
                if ev.get("phase") == "warn":
                    self.emit("engine", str(ev.get("message") or ""), level="warn")
                else:
                    self.emit("engine", str(ev.get("message") or ""))
            last = ev
        code = p.wait()
        if stale:
            after = ec.status(root)
            now = (after.get("engine") or {}).get("version") if after.get("usable") else None
            still = self.stale_engine(now) if now else stale
            if still:
                self.notices.append(still + " Run `hero update`, then start it again.")
                self.emit("engine", still + (" The update did not bring a newer one." if code == 0 else " The update did not finish.") +
                          " Run `hero update`, then start it again.", 100, level="warn")
            else:
                self.emit("engine", f"Engine {now} is installed.", 100)
            return
        if code == 0:
            after = ec.status(root)
            if not after.get("usable"):
                self.no_engine(self._no_engine_words(last, after))
                return
        if code != 0:
            why = ""
            if isinstance(last, dict):
                why = str((last.get("error") or {}).get("message") or last.get("message") or "")
                if not why:
                    for res in last.get("results") or []:
                        if isinstance(res, dict) and res.get("status") == "failed" and res.get("error"):
                            why = str(res["error"])
                            break
            why = why or (tail[-1] if tail else "")
            why = capital(why)
            raise LaunchError("The engine could not be installed." + (f" {why}" if why else ""),
                              "Check your internet connection, or point HERO at an update source with --feed, then try again.", 6)
        self.emit("engine", "The engine is installed.", 100)

    def needed_engine(self) -> tuple[int, ...] | None:
        try:
            mod = self.catalog.hero.setup_module()
            need = tuple(getattr(mod, "MIN_ENGINE", ()) or ())
            if self.s.family == "gyro":
                need = max(need, tuple(getattr(mod, "GYRO_ENGINE", ()) or ()))
                if sys.platform == "darwin":
                    need = max(need, GYRO_METAL_ENGINE)
            return need or None
        except Exception:
            return None

    def stale_engine(self, version: str | None) -> str | None:
        have = version_tuple(version)
        need = self.needed_engine()
        if not have or not need or have >= need:
            return None
        return f"The engine installed here ({version}) is older than this model needs ({'.'.join(map(str, need))} or newer)."

    def no_engine(self, reason: str) -> None:
        self.engine_problem = reason
        warning = no_engine_warning(reason)
        self.emit("engine", warning, 100, level="warn")
        if self.assume_yes or self.confirm is None:
            return
        try:
            gb = self.download_gb()
        except Exception:
            gb = 0.0
        if gb < 0.05:
            return
        if not self.confirm("No engine for this computer yet", warning + f" Download the model now (about {gb:.0f} GB)?"):
            raise LaunchError("Stopped. Nothing was downloaded.", "Install the engine first, or run this again and answer yes.", 130)

    @staticmethod
    def _no_engine_words(last: object, report: dict) -> str:
        note = ""
        if isinstance(last, dict):
            for res in last.get("results") or []:
                if isinstance(res, dict) and res.get("component") == "engine":
                    note = str(res.get("note") or "").strip()
        if not note:
            note = str(report.get("notice") or "").strip()
        if "backend" in report and report["backend"] is None:
            names = []
            try:
                from hero_control import engine_component as ec
                names = [a.get("name", "") for a in ec.windows_display_adapters()] if os.name == "nt" else []
            except Exception:
                pass
            return no_gpu_words(names)
        if not note or note.startswith("No engine for this PC was found"):
            note = "There is no engine for this computer's graphics card in the update source."
        return note

    def resolved_vision(self) -> str:
        s = self.s
        if s.vision is None:
            row = next((r for r in self.catalog.rows() if (r.family, r.model) == (s.family, s.model)), None)
            s.vision = self.catalog.picture_default(bool(row.images) if row is not None else False)
        return s.vision

    def vision_word(self) -> str:
        s = self.s
        self.resolved_vision()
        if s.vision == "off":
            return "no"
        return "yes" if s.vision == "on" else s.vision

    def check_pictures(self, path: Path) -> None:
        s = self.s
        if s.vision == "off":
            return
        try:
            desc = self.catalog.hero.describe_config(path)
        except Exception:
            return
        if (desc or {}).get("images") in (None, "off"):
            note = ("Pictures could not be switched on: this engine does not carry the picture reader, or this model cannot read pictures, "
                    "so it will answer text only.")
            self.notices.append(note)
            self.emit("model", note, 100, level="warn")

    def setup_args(self) -> list[str]:
        cat, s = self.catalog, self.s
        fam, model = s.family, s.model
        args = ["--yes", "--no-start", "--family", str(fam), "--model", str(model)]
        ctx = s.context
        if ctx:
            args += ["--context", str(ctx)]
        args += ["--vision", self.vision_word()]
        if s.kv:
            args += ["--kv", s.kv]
        if fam in ("qwen", "coder"):
            args += ["--experimental-speed-projection", "off"]
        mtp_word = modelstate.mtp_choice(s.mtp, s.drafting)
        if mtp_word in ("on", "off") and fam in modelstate.HELPER_FAMILIES:
            args += ["--mtp", mtp_word]
        data = s.data_dir or self.existing_data_dir()
        if data:
            args += ["--data-dir", str(data)]
            if self.move_data and s.data_dir:
                args.append("--move-data")
            if s.data_dir:
                args.append("--set-default-data-dir")
        if s.model_path:
            p = Path(s.model_path)
            args += ["--gguf-dir", str(p if p.is_dir() else p.parent)]
        if self.feed:
            args += ["--feed", str(self.feed)]
        if s.gpu_roles:
            args += ["--gpu-roles", ",".join(f"{k}={v}" for k, v in sorted(s.gpu_roles.items(), key=lambda kv: int(kv[0])))]
        elif s.gpus:
            args += ["--gpus", ",".join(str(g) for g in s.gpus)] if len(s.gpus) > 1 else ["--gpu", str(s.gpus[0])]
        else:
            args += self.installed_card_args()
        if sys.platform == "darwin":
            keep = {"--yes", "--no-start", "--family", "--model", "--context", "--vision", "--data-dir", "--gguf-dir", "--move-data",
                    "--set-default-data-dir", "--feed"}
            flags = ("--yes", "--no-start", "--move-data", "--set-default-data-dir")
            out, i = [], 0
            while i < len(args):
                if args[i] in keep:
                    out.append(args[i])
                    if args[i] not in flags and i + 1 < len(args):
                        out.append(args[i + 1])
                    i += 2 if args[i] not in flags else 1
                else:
                    i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
            args = out
        return args

    def installed_card_args(self) -> list[str]:
        try:
            path, _desc = self.installed_state()
            base = read_config(path) if path is not None else None
            if not isinstance(base, dict):
                return []
            roles = base.get("gpu_roles")
            if isinstance(roles, dict) and roles:
                return ["--gpu-roles", ",".join(f"{k}={v}" for k, v in sorted(roles.items(), key=lambda kv: int(kv[0])))]
            cards = installed_cards(base)
            if cards:
                return ["--gpus", ",".join(str(g) for g in cards)] if len(cards) > 1 else ["--gpu", str(cards[0])]
        except Exception:
            pass
        return []

    def installed_state(self) -> tuple[Path | None, dict | None]:
        tag = self.catalog.tag_of(self.s.family, self.s.model)
        path = self.catalog.installed_config(tag)
        if path is None:
            return None, None
        desc = self.catalog.hero.describe_config(path)
        return path, desc

    def installed_serves_request(self, path: Path) -> bool:
        s = self.s
        if not (s.model_path or s.data_dir):
            return True
        try:
            cfg = read_config(path)
            args = [str(a) for a in cfg.get("args") or []]
            if s.model_path:
                want = Path(s.model_path).expanduser().resolve()
                folder = want if want.is_dir() else want.parent
                ggufs = [Path(a) for a in args if a.lower().endswith(".gguf")]
                if not ggufs or not all(_inside(g.resolve(), folder) for g in ggufs):
                    return False
                if s.data_dir:
                    packs = [Path(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--pack"]
                    return all(_inside(pk.resolve(), Path(s.data_dir).expanduser().resolve()) for pk in packs)
                return True
            from hero_control import discovery
            found = discovery.footprint(cfg, path).data_dir
            return found is not None and os.path.normcase(str(Path(found).resolve())) == os.path.normcase(str(Path(s.data_dir).expanduser().resolve()))
        except Exception:
            return False

    def existing_data_dir(self) -> Path | None:
        s = self.s
        try:
            if s.model_path:
                from hero_control import discovery
                first = next(iter(sorted(Path(s.model_path).glob("*.gguf"))), None) if Path(s.model_path).is_dir() else Path(s.model_path)
                found = discovery.prepared_beside(first)["data_dir"] if first else None
                return Path(found) if found else None
            if s.family and s.model:
                path = self.catalog.installed_config(self.catalog.tag_of(s.family, s.model))
                if path is not None:
                    from hero_control import discovery
                    found = discovery.footprint(read_config(path), path).data_dir
                    if found is not None:
                        return found
            found, source = self.catalog.data_dir_choice()
            return found if source != "default" else None
        except Exception:
            return None

    def model_state(self):
        from hero_cli.launch import modelstate
        s = self.s
        self.resolved_vision()
        path, desc = (None, None)
        if s.family and s.model and not s.model_path:
            path, desc = self.installed_state()
        return modelstate.assess(self.catalog, s.family, s.model, vision=s.vision, model_path=s.model_path, data_dir=s.data_dir,
                                 config=path, desc=desc, mtp=s.mtp, drafting=s.drafting)

    def download_gb(self) -> float:
        s = self.s
        if not (s.family and s.model) and not s.model_path:
            return 0.0
        try:
            return float(self.model_state().remaining_gb)
        except Exception:
            return 0.0

    def start_wait(self) -> int:
        gb = 0.0
        try:
            row = next((r for r in self.catalog.rows() if r.family == self.s.family and r.model == self.s.model), None)
            gb = float(getattr(row, "download_gb", 0) or 0)
        except Exception:
            gb = 0.0
        return int(min(runtime_max_wait(), max(600, 600 + (gb - 40.0) * 8.0)))

    def download_question(self) -> tuple[str, str]:
        return self.model_state().question()

    HEARTBEAT_S = 30.0

    def _read_lines(self, p: subprocess.Popen):
        import queue
        q: queue.Queue = queue.Queue()

        def pump() -> None:
            try:
                for ln in p.stdout:
                    q.put(ln)
            finally:
                q.put(_END)
        threading.Thread(target=pump, daemon=True).start()
        while True:
            try:
                ln = q.get(timeout=min(1.0, max(0.05, self.HEARTBEAT_S / 2)))
            except queue.Empty:
                yield None
                continue
            if ln is _END:
                return
            yield ln

    def progress_job(self) -> dict:
        s, cat = self.s, self.catalog
        data = Path(s.data_dir) if s.data_dir else (self.existing_data_dir() or cat.data_dir())
        models_dir = data / "models"
        job = {"folder": str(cat.model_folder(data, s.family, s.model)),
               "total_gb": float(next((r.download_gb for r in cat.rows() if r.family == s.family and r.model == s.model), 0) or 0)}
        try:
            setup_module = cat.hero.setup_module()
            if setup_module is not None and not s.model_path:
                job["files"] = cat.mcp.expected_files(setup_module, str(s.family), str(s.model), models_dir, self.vision_word() != "no")
                first = next((f for f in job["files"] if f.get("role") == "model"), None)
                if first:
                    job["folder"] = str(Path(first["path"]).parent)
        except Exception:
            pass
        return job

    def ensure_model(self) -> Path:
        s, cat = self.s, self.catalog
        self.check_own_files()
        self.resolved_vision()
        if not (s.family and s.model):
            raise LaunchError("No model was chosen.", "Choose a model, or use --model NAME (hero launch --help lists them).", 2)
        path, desc = self.installed_state()
        if path is not None and desc is not None and desc_matches(desc, s) and not files_present(read_config(path)):
            if self.installed_serves_request(path):
                self.emit("model", f"{s.family} {s.model} is already installed with these choices.", 100)
                return path
            self.emit("model", "The model already installed here is somewhere else than the folder you gave, so HERO uses the folder you gave "
                               "and points this launch at it.", 0)
        title = f"{s.family} {s.model}"
        if sys.platform == "darwin" and not (cat.src / "hero_control" / "mac_fit.py").is_file():
            adopted = self.adopt_prepared_files("no Mac model installer in this Terminal")
            if adopted is not None:
                return adopted
        self.emit("model", f"Preparing {title} from your model files…" if s.model_path else
                  f"Getting {title} ready (a download may be large; it continues where it stopped if interrupted)…", 0)
        argv = [self.python, str(cat.src / "setup.py"), *self.setup_args()]
        env = self._env()
        env.update(HERO_CONTROL_INSTALL="1", HERO_INSTALL_DIR=str(cat.root), PYTHONNOUSERSITE="1")
        env.pop("HERO_NEED_ENGINE", None)
        if self.engine_problem:
            env["HERO_ALLOW_NO_ENGINE"] = "1"
        else:
            env["HERO_NEED_ENGINE"] = "1"
        for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(k, None)
        env["PYTHONPATH"] = str(cat.src)
        p = self._spawn(argv, env=env, cwd=str(cat.src))
        lines: list[str] = []
        already: bool | None = None
        job = self.progress_job()
        step_seen, step_since, quiet_since, said = None, time.monotonic(), time.monotonic(), None
        for line in self._read_lines(p):
            if self.cancel.is_set():
                self._stop_children()
                raise Cancelled()
            if line is None:
                if said and said[1] != "download" and time.monotonic() - quiet_since >= self.HEARTBEAT_S:
                    quiet_since = time.monotonic()
                    self.emit("model", f"{said[0]} (still working, {_elapsed(time.monotonic() - step_since)} so far)", None, step=step_seen)
                continue
            quiet_since = time.monotonic()
            line = line.rstrip()
            if not line:
                continue
            lines.append(line)
            lines[:] = lines[-1500:]
            prog = cat.mcp.install_progress(lines)
            prog = cat.mcp.combined_progress(prog, job)
            dl, phase, label = prog.get("download"), prog.get("phase"), prog.get("label")
            if prog.get("step") != step_seen:
                step_seen, step_since = prog.get("step"), time.monotonic()
            if label and not dl:
                said = (label, phase)
            else:
                said = None
            if dl and dl.get("total_gb", 0) >= 0.05 and not (s.model_path and phase == "download"):
                if phase == "download" and already is None:
                    already = float(dl["percent"]) >= 99.5
                text = download_text(dl, bool(already) and phase == "download", label)
                self.emit("model", text, float(dl["percent"]), step=prog.get("step"))
            elif label:
                self.emit("model", label, None, step=prog.get("step"))
            elif prog.get("step"):
                self.emit("model", f"Setup step {prog['step']}", None, step=prog.get("step"))
        code = p.wait()
        if code != 0:
            err = ""
            for line in reversed(lines):
                if line.strip().startswith("[X]"):
                    err = line.strip()[3:].strip()
                    break
            hint = ""
            if err:
                for i, line in enumerate(lines):
                    if err in line and i + 1 < len(lines) and lines[i + 1].startswith("       "):
                        hint = lines[i + 1].strip()
            adopted = self.adopt_prepared_files(err)
            if adopted is not None:
                return adopted
            raise setup_failure(lines, err, hint, self.keep_setup_output(lines), bool(s.model_path))
        path, _desc = self.installed_state()
        if path is None:
            raise LaunchError("Setup finished but no run config was written for this model.",
                              "Run `hero launch` again; if it repeats, the setup output above says why.", 6)
        self.emit("model", f"{title} is ready.", 100)
        self.say_reused_data(path)
        self.check_pictures(path)
        return path

    def say_reused_data(self, path: Path) -> None:
        s = self.s
        if not (s.model_path and s.data_dir):
            return
        try:
            args = [str(a) for a in read_config(path).get("args") or []]
            want = Path(s.data_dir).expanduser().resolve()
            elsewhere = []
            for flag, label in (("--pack", "the prepared pack"), ("--mtp", "the draft layer")):
                if flag in args and args.index(flag) + 1 < len(args):
                    value = args[args.index(flag) + 1]
                    if value.isdigit():
                        continue
                    place = Path(value).expanduser().resolve()
                    if not _inside(place, want):
                        elsewhere.append((label, place))
            if elsewhere:
                folders = sorted({str(pl.parent.parent if pl.parent.name in ("packs", "mtp") else pl.parent) for _l, pl in elsewhere})
                text = (f"{' and '.join(l for l, _p in elsewhere).capitalize()} {'is' if len(elsewhere) == 1 else 'are'} read from "
                        f"{', '.join(folders)}, not from {want}; nothing was copied.")
                self.notices.append(text)
                self.emit("model", text, 100)
        except (OSError, ValueError):
            pass

    def keep_setup_output(self, lines: list[str]) -> str | None:
        try:
            folder = launch_dir()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{self.name}.setup.log"
            path.write_text("\n".join(lines[-400:]) + "\n", encoding="utf-8", errors="replace")
            return str(path)
        except (OSError, ValueError):
            return None

    def adopt_prepared_files(self, setup_error: str) -> Path | None:
        from hero_cli.launch import adopt
        from hero_control import engine_component
        s, cat = self.s, self.catalog
        if not adopt.setup_cannot_handle_this_card(setup_error):
            return None
        _models, families, _ctx, _src = cat.tables()
        fam = families.get(s.family or "", {})
        tag = cat.tag_of(s.family, s.model)
        data_dir = Path(s.data_dir) if s.data_dir else cat.data_dir()
        model_dir = Path(s.model_path) if s.model_path else data_dir / "models" / (fam.get("tag", "") + s.model)
        if model_dir.is_file():
            model_dir = model_dir.parent
        try:
            backend = engine_component.detect_backend()[0]
        except Exception:
            backend = None
        cfg, problems = adopt.plan(family=s.family, model=s.model, model_dir=model_dir, data_dir=data_dir, src=cat.src,
                                   context=s.context or 32768, kv=s.kv, model_name=f"{fam.get('name', s.family)}-{s.model.lower()}", family_def=fam,
                                   log=cat.root / f"hero-{tag}.log", backend=backend,
                                   vram_gb=float(cat.computer().main_vram_gb or 0), notes=self.notices, pack_name=tag.lower())
        if cfg is None:
            raise LaunchError("The installer cannot set up this graphics card yet, and the files HERO would need to write the settings itself are not all there: "
                              + "; ".join(problems) + ".",
                              "Use model files that were prepared on this computer already (folder + pack), or install on a computer with an NVIDIA or AMD card.", 5)
        path = cat.root / f"hero-{tag}.json"
        adopt.write(path, cfg)
        self.notices.append("The downloader built into this Terminal sets up NVIDIA and AMD cards only (Intel Arc cards have a separate installer), so HERO wrote the "
                            f"run settings itself from the prepared model files already on this computer ({path.name}). Nothing was downloaded.")
        self.emit("model", f"Used your prepared model files and wrote the run settings ({path.name}); this card is not one the built-in downloader sets up.", 100, level="warn")
        return path

    def check_own_files(self) -> None:
        if self.s.model_path and not self._own_checked:
            self.resolve_own_files()
            self._own_checked = True

    def resolve_own_files(self) -> None:
        from hero_control import models
        s = self.s
        problem = models.own_path_problem(s.model_path)
        if problem:
            raise LaunchError(problem[0], problem[1], 2)
        given = bool(s.family and s.model)
        try:
            plan = models.plan_import(models.absolute(s.model_path))
        except Exception as e:
            if given:
                return
            raise LaunchError(f"These model files cannot be used: {e}.", "Pick the folder with every shard of one model, or a .gguf file of it.", 5) from None
        if given:
            sel = plan.get("candidate_selection") or {}
            if sel.get("family") and sel.get("model") and (sel["family"], sel["model"]) != (s.family, s.model):
                words = (f"These files look like {sel['family']} {sel['model']} (by the file headers), not {s.family} {s.model}. "
                         f"Setup will look for {s.family} {s.model} files in that folder and may stop; to use these files, leave out --family and --model.")
                self.identity_notes.append(words)
                self.notices.append(words)
            hold = [h for h in plan.get("folder_holds") or [] if (h.get("family"), h.get("model")) == (s.family, s.model)]
            if len(hold) == 1 and hold[0].get("folder"):
                s.model_path = hold[0]["folder"]
            elif not plan.get("issues"):
                s.model_path = models.import_target(s.model_path, plan)
            return
        sel = plan.get("candidate_selection") or {}
        fam, model = sel.get("family"), sel.get("model")
        if not (fam and model) or plan.get("issues"):
            issues = models.problem_words(plan.get("issues") or [], missing=plan.get("missing_shards")) or "they are not a model HERO knows"
            more = " " + next((m for m in plan.get("messages") or [] if "holds" in m), "")
            raise LaunchError(f"These files cannot be used as they are ({issues}).{more.rstrip()}",
                              "Choose the matching model in the list, or check that every shard is in the folder.", 5)
        s.family, s.model = fam, model
        s.model_path = models.import_target(s.model_path, plan)
        self.emit("model", f"These files are {fam} {model}.", None)

    def drafting_inputs(self, cfg: dict) -> dict:
        from hero_control import drafting, engine_component
        try:
            archs = list(engine_component.cuda_archs_present()) + list(engine_component.hip_archs_present())
        except Exception:
            archs = []
        mode = self.s.drafting if self.s.drafting is not None else cfg.get("drafting")
        return {"mode": mode, "klass": drafting.card_class(archs), "model_name": cfg.get("model_name"), "family": self.s.family,
                "data_dir": drafting.data_dir_of(cfg.get("args") or []) or (Path(self.s.data_dir) if self.s.data_dir else None)}

    def ensure_drafter(self, base_path: Path) -> None:
        from hero_control import drafting, drafting_fetch
        try:
            want = self.drafting_inputs(read_config(base_path))
            if want["data_dir"] is None or not drafting.needs_pack(**want):
                return
            self.emit("model", "Downloading the DFlash2 drafter (1.2 GB, once)…", 0)

            def show(step: str, done: int, total: int) -> None:
                self.check_cancel()
                self.emit("model", f"{step} {done / 1e9:.2f} of {total / 1e9:.2f} GB" if total > 1 and done < total else step,
                          100.0 * done / total if total > 0 else None)
            drafting_fetch.ensure(want["data_dir"], progress=show, cancel=self.cancel)
        except Cancelled:
            raise
        except Exception as e:
            text = f"{e} The model starts with the MTP instead." if isinstance(e, drafting_fetch.DraftingError) else \
                "The DFlash2 drafter could not be downloaded. The model starts with the MTP instead."
            self.notices.append(text)
            self.emit("model", text, None, level="warn")

    def build_config(self, base_path: Path) -> Path:
        from hero_control import tune_knobs
        base = read_config(base_path)
        cfg = derive_config(base, self.s, bool_flags=tune_knobs.BOOL_FLAGS,
                            log=str(launch_dir() / f"{self.name}.engine.log"), gpus=cards_for_launch(self.s, self.catalog, base=base))
        wait = self.start_wait()
        if wait > 600 and not cfg.get("engine_ready_s"):
            cfg["engine_ready_s"] = wait + 60
        out = launch_dir() / f"{self.name}.json"
        write_private(out, cfg)
        self.config_path = out
        return out

    def ensure_profile(self, config: Path) -> None:
        from hero_control import profiles
        name = self.profile
        parallel = self.s.parallel if self.s.parallel else self.catalog_parallel()
        sets = [f"host={acc.host_for(self.s.access)}", f"port={int(self.s.port)}"] + ([f"parallel={parallel}"] if parallel else [])
        try:
            current, _rev = profiles.load(name)
        except profiles.ProfileError:
            profiles.create(name, str(config))
        else:
            if current.get("source_config") != str(config.resolve()):
                proposed, rev = profiles.propose_source(name, str(config))
                profiles.save(name, proposed, expected_revision=rev)
        cur, rev = profiles.load(name)
        want = {k: v for k, v in (profiles.parse_assignment(x) for x in sets)}
        if cur.get("overrides") != want:
            profiles.save(name, {**cur, "overrides": want}, expected_revision=rev)

    def catalog_parallel(self) -> int | None:
        try:
            comp = self.catalog.computer()
            return S.fit_parallel(comp.main_vram_gb) if comp.usable_gpus else None
        except Exception:
            return None

    def tune(self) -> None:
        s = self.s
        if s.tune == "skip":
            return
        from hero_control import presets
        if not self.retune:
            if s.tuned_preset:
                try:
                    presets.find(s.tuned_preset)
                    self.emit("tune", "This preset is already tuned for this computer. Add --retune to measure again.", 100)
                    return
                except presets.PresetError:
                    pass
            elif s.tuned_at:
                self.emit("tune", f"Already tuned on {s.tuned_at}: this computer runs best with the standard settings. Nothing to do; add --retune to measure again.", 100)
                return
            stored = self.stored_tuning()
            if stored:
                s.tuned_preset, s.tuned_at = stored["id"], stored["date"]
                self.emit("tune", f"This model was already tuned for this computer on {stored['date']} ('{stored['name']}'), so that result is used "
                                  "and nothing is measured again. Add --retune to measure again.", 100)
                return
        mode = "thorough" if s.tune == "thorough" else "quick"
        status_file = launch_dir() / f"{self.name}.tune.json"
        try:
            status_file.unlink()
        except OSError:
            pass
        argv = self._cli("tune", "auto", self.profile, "--mode", mode, "--output", "json", "--status-file", str(status_file),
                         "--name", (s.name or self.name))
        if s.tune_allow_small:
            argv.append("--allow-small-differences")
        self.stop_own_server_for_tuning()
        self.emit("tune", "Tuning for the best speed. Close other heavy programs while it measures.", 0)
        p = self._spawn(argv)
        out_lines: list[str] = []
        reader = threading.Thread(target=lambda: out_lines.extend(p.stdout.readlines()), daemon=True)
        reader.start()
        while p.poll() is None:
            if self.cancel.is_set():
                self._stop_children()
                raise Cancelled()
            st = _read_json(status_file)
            if st:
                done, planned = st.get("runs_done") or 0, st.get("runs_planned") or 0
                pct = (100.0 * done / planned) if planned else None
                left = st.get("minutes_left")
                self.emit("tune", st.get("message") or "Measuring…", pct, speeds=st.get("speeds") or [],
                          round=(done, planned), minutes_left=left)
            time.sleep(1.0)
        reader.join(timeout=3)
        result = None
        for line in reversed(out_lines):
            try:
                result = json.loads(line).get("result")
                break
            except (ValueError, AttributeError):
                continue
        self.tune_result = result
        word, sentence = tune_words(result, p.returncode)
        self.tune_word = word
        preset = (result or {}).get("preset") or {}
        if preset.get("id"):
            s.tuned_preset, s.tuned_at = preset["id"], time.strftime("%Y-%m-%d")
        elif result and result.get("outcome") == "default_confirmed":
            s.tuned_at = time.strftime("%Y-%m-%d")
        self.emit("tune", f"Tuning result: {word}. {sentence}", 100, level="info" if word in ("faster", "already fastest") else "warn", word=word)

    restart_after = True

    def stop_own_server_for_tuning(self) -> None:
        from hero_control import runtime
        from hero_control.profiles import ProfileError
        self.stop_others()
        try:
            serving = runtime.status(self.profile).get("state") in ("ready", "starting")
        except Exception:
            return
        if not serving:
            return
        self.emit("tune", "Stopping the model to measure; it starts again afterwards." if self.restart_after
                  else "Stopping the model to measure.", 0)
        try:
            runtime.stop(self.profile, timeout=120)
        except ProfileError as e:
            raise LaunchError(f"The running model could not be stopped to measure: {e}.", "Run `hero launch --stop` first, then measure again.", 6) from None

    def stored_tuning(self) -> dict | None:
        if self.config_path is None:
            return None
        from hero_control import presets
        try:
            _cfg, info = presets.overlay(read_config(self.config_path))
            if not info.get("applied") or not info.get("preset"):
                return None
            made = str(presets.load(info["preset"]["id"]).get("created") or "")[:10]
            return {"id": info["preset"]["id"], "name": info["preset"]["name"], "date": made or time.strftime("%Y-%m-%d")}
        except Exception:
            return None

    tune_word: str | None = None

    CHOICE_SKIP = ("schema", "name", "tuned_preset", "tuned_at", "last_used", "created", "api_key")

    def choices(self) -> dict:
        import hashlib
        d = {k: v for k, v in self.s.to_dict(with_key=False).items() if k not in self.CHOICE_SKIP}
        d["key"] = hashlib.sha256(("none" if self.s.no_key and not self.s.api_key else self.s.api_key or "").encode("utf-8")).hexdigest()[:16]
        return json.loads(json.dumps(d, sort_keys=True))

    def _choices_file(self, profile: str | None = None) -> Path:
        return launch_dir() / f"{(profile or self.profile)[7:]}.choices.json"

    def save_choices(self) -> None:
        try:
            write_private(self._choices_file(), self.choices())
        except OSError:
            pass

    def _saved_choices(self, profile: str) -> dict | None:
        try:
            return json.loads(self._choices_file(profile).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def serving_launches(self) -> list[dict]:
        from hero_control import profiles, runtime
        out = []
        try:
            listing = profiles.list_profiles()
        except Exception:
            return out
        for row in listing:
            pid = row["id"]
            if not pid.startswith("launch-"):
                continue
            try:
                if runtime.status(pid).get("state") not in ("ready", "starting"):
                    continue
                prof, _rev = profiles.load(pid)
            except Exception:
                continue
            port = int((prof.get("overrides") or {}).get("port", S.DEFAULT_PORT))
            out.append({"profile": pid, "name": pid[7:], "port": port, "choices": self._saved_choices(pid)})
        return out

    def running_phrase(self, row: dict) -> str:
        c = row.get("choices") or {}
        title = None
        try:
            title = next((r.title for r in self.catalog.rows() if r.family == c.get("family") and r.model == c.get("model")), None)
        except Exception:
            title = None
        title = title or ("Your model files" if c.get("model_path") else row["name"])
        return f"{title} is running on port {row['port']}" + (f" with {S.context_label(c['context'])}" if c.get("context") else "")

    @staticmethod
    def describe_running(row: dict) -> str:
        c = row.get("choices") or {}
        bits = []
        if c.get("context"):
            bits.append(f"context {S.context_label(c['context'])}")
        if c.get("vision"):
            bits.append(f"pictures {c['vision']}")
        if c.get("access"):
            bits.append(f"access {S.ACCESS_WORDS.get(c['access'], c['access'])}")
        return f"{row['name']} is serving on port {row['port']}" + (f" ({', '.join(bits)})" if bits else "")

    def check_serving(self) -> "Result | None":
        running = self.serving_launches()
        if not running:
            self.checked()
            return None
        own = next((r for r in running if r["profile"] == self.profile), None)
        same_port = [r for r in running if r["profile"] != self.profile and r["port"] == int(self.s.port)]
        beside = [r for r in running if r["profile"] != self.profile and r["port"] != int(self.s.port)]
        if own and not self.retune and not same_port and own["choices"] == self.choices() and own["port"] == int(self.s.port):
            self.checked()
            self.config_path = launch_dir() / f"{self.name}.json"
            urls = acc.urls_for(self.s, tunnel_url=(acc.tunnel_info(self.profile) or {}).get("url"))
            self.emit("done", "Already serving these choices; nothing was restarted.", 100, urls=urls)
            return Result(self.profile, urls, self.s.api_key, None, self.notices, str(self.config_path), reused=True)
        for r in beside:
            self.notices.append(f"{r['name']} is already loaded on port {r['port']}. Two models at once may not fit in the graphics memory; "
                                "the new one can fail to start. Stop the first with `hero launch --stop` if it does.")
        blocking = ([own] if own and not self.retune else []) + same_port
        if not blocking:
            self.checked()
            return None
        what = "; ".join(self.describe_running(r) for r in blocking)
        if not self.restart:
            if self.confirm_restart is not None:
                if not self.confirm_restart(f"{self.running_phrase(blocking[0])}. Restart it with these settings?", "Answers in progress stop."):
                    raise LaunchError("Left as it is: the running model keeps serving.", "", 130)
            else:
                raise LaunchError(f"A model is already running: {what}. These choices are different.",
                                  "Add --restart to stop it and start these, or run `hero launch --stop` first.", 6)
        self._stop_first = [r["profile"] for r in same_port]
        self.checked()
        return None

    def checked(self) -> None:
        cb, self.after_check = self.after_check, None
        if cb is not None:
            cb()

    def stop_others(self) -> None:
        from hero_control import runtime
        from hero_control.profiles import ProfileError
        for pid in self._stop_first:
            self.emit("start", f"Stopping {pid[7:]} so the new choices can use port {int(self.s.port)}…", None)
            try:
                runtime.stop(pid, timeout=120)
                acc.stop_tunnel(pid)
            except ProfileError as e:
                raise LaunchError(f"The running server {pid[7:]} could not be stopped: {e}.", "Run `hero launch --stop` first.", 6) from None
        self._stop_first = []

    def start(self) -> None:
        from hero_control import runtime
        from hero_control.profiles import ProfileError
        name = self.profile
        self.stop_others()
        st = runtime.status(name)
        if st.get("state") in ("ready", "starting"):
            self.emit("start", "A server for this preset is already running; restarting it with these choices…")
            try:
                runtime.stop(name, timeout=120)
            except ProfileError as e:
                raise LaunchError(f"The running server could not be stopped: {e}.", "Run `hero launch --stop` first.", 6) from None
        self.check_port_free()
        self._marks = self.log_marks()
        self.emit("start", "Starting the engine and loading the model. The first start can take a few minutes.", None)
        done = threading.Event()
        box: dict[str, Any] = {}

        def go() -> None:
            try:
                box["r"] = runtime.start(name, wait=self.start_wait())
            except Exception as e:
                box["e"] = e
            finally:
                done.set()

        threading.Thread(target=go, daemon=True).start()
        t0 = time.monotonic()
        while not done.wait(1.0):
            if self.cancel.is_set():
                try:
                    runtime.stop(name, timeout=60)
                except Exception:
                    pass
                raise Cancelled()
            self.emit("start", f"Loading the model… {int(time.monotonic() - t0)} s", None)
        if "e" in box:
            self.end_failed_start()
            raise LaunchError(f"The server could not start: {box['e']}", _log_hint(self.config_path), 6)
        r = box["r"]
        if not r.get("ok"):
            text, nxt = explain_engine_exit(r, self.config_path, marks=self._marks, server_log=self.server_log_path())
            self.end_failed_start()
            raise LaunchError(text, nxt, 6)
        self.emit("start", "The model is loaded and answering.", 100)
        self.report_drafting()

    _marks: dict | None = None

    def server_log_path(self) -> Path | None:
        try:
            from hero_control import runtime
            return runtime.runtime_dir() / f"{self.profile}.server.log"
        except Exception:
            return None

    def log_marks(self) -> dict:
        marks = {}
        paths = [self.server_log_path()]
        try:
            paths.append(Path(read_config(self.config_path).get("log"))) if self.config_path else None
        except (OSError, ValueError, TypeError):
            pass
        for path in paths:
            try:
                marks[str(path)] = Path(path).stat().st_size if path else 0
            except OSError:
                if path:
                    marks[str(path)] = 0
        return marks

    def check_port_free(self) -> None:
        import socket
        port = int(self.s.port)
        busy = False
        for host in ("127.0.0.1",):
            try:
                with socket.create_connection((host, port), timeout=1.0):
                    busy = True
            except OSError:
                pass
        if not busy:
            return
        raise LaunchError(f"Port {port} is already in use by another program.",
                          f"Close it, or start with a different port (for example --port {port + 1}).", 6)

    def end_failed_start(self) -> None:
        from hero_control import runtime
        try:
            runtime.stop(self.profile, timeout=30)
        except Exception:
            pass
        try:
            runtime.cleanup(self.profile)
        except Exception:
            pass

    def report_drafting(self) -> None:
        try:
            import urllib.request
            headers = {"Authorization": f"Bearer {self.s.api_key}"} if self.s.api_key else {}
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{int(self.s.port)}/metrics", headers=headers), timeout=4) as resp:
                info = (json.loads(resp.read().decode("utf-8", "replace")).get("engine") or {})
        except Exception:
            return
        note = str(info.get("drafting_note") or "")
        if note:
            self.notices.append(note)
            self.emit("start", note, None)

    def open_access(self) -> str | None:
        s = self.s
        missing = acc.missing_helper(s.access)
        tunnel = None
        if s.access == "cloudflare":
            if missing:
                self.notices.append(missing + " The server is running on this computer meanwhile.")
                self.emit("access", missing, level="warn")
            else:
                self.emit("access", "Opening a Cloudflare quick tunnel…")
                tunnel, msg = acc.start_tunnel(self.profile, int(s.port))
                if tunnel is None:
                    self.notices.append(msg)
                self.emit("access", msg, level="info" if tunnel else "warn", url=tunnel)
        elif missing:
            self.notices.append(missing)
            self.emit("access", missing, level="warn")
        else:
            self.emit("access", "Ready: " + ", ".join(acc.urls_for(s)), 100)
        return tunnel

    def row(self):
        s = self.s
        return next((r for r in self.catalog.rows() if (r.family, r.model) == (s.family, s.model)), None)

    def download_plan(self) -> dict:
        from hero_control import engine_component
        from hero_control.discovery import MMPROJ_GB, MTP_FETCH_GB
        s = self.s
        st = self.model_state()
        parts = [{"kind": p.kind, "label": p.label, "gb": round(p.gb, 1)} for p in st.parts if p.gb >= 0.05]
        row = self.row()
        helpers = s.family in modelstate.HELPER_FAMILIES
        wants_pictures = s.vision not in (None, "off") and row is not None and bool(row.images)
        if helpers and (st.own_files or not st.installed):
            have = {p["kind"] for p in parts}
            try:
                data = Path(st.folder) if st.folder else (Path(s.data_dir) if s.data_dir else (self.existing_data_dir() or self.catalog.data_dir()))
                if modelstate.mtp_choice(s.mtp, s.drafting) != "off" and "mtp" not in have and not (data / "mtp" / "rt" / "experts.bin").is_file():
                    parts.append({"kind": "mtp", "label": "the draft layer", "gb": MTP_FETCH_GB})
                places = [data / "models", data / "Models"]
                if s.model_path:
                    own = Path(s.model_path)
                    places += [own if own.is_dir() else own.parent, (own if own.is_dir() else own.parent).parent]
                has_reader = any(list(d.glob("mmproj*.gguf")) for d in places if d.is_dir())
                if wants_pictures and "mmproj" not in have and not has_reader:
                    parts.append({"kind": "mmproj", "label": "the picture reader", "gb": MMPROJ_GB})
            except OSError:
                pass
        try:
            from hero_control import drafting
            _b, _cfg = self.installed_state()
            want = self.drafting_inputs(_cfg or {})
            want["data_dir"] = want["data_dir"] or self.existing_data_dir() or self.catalog.data_dir()
            if drafting.needs_pack(**want):
                parts.append({"kind": "dflash2", "label": "the DFlash2 drafter", "gb": drafting.DOWNLOAD_GB})
        except Exception:
            pass
        gap = self.ready_pack_gap() if st.own_files else None
        if gap:
            parts = [p for p in parts if p["kind"] != "weights"] + [{"kind": "weights", "label": "the ready-made pack", "gb": gap["gb"]}]
        gb = round(sum(p["gb"] for p in parts), 1)
        engine, here = True, []
        try:
            report = engine_component.status(Path(self.components_dir) if self.components_dir else None)
            engine = bool(report.get("usable"))
            here = [str(i.get("version")) for i in report.get("installed") or [] if i.get("version")]
        except Exception:
            pass
        if gb < 0.05:
            text = ("Nothing to download: your model files are used where they are." if st.own_files
                    else "Nothing to download: the model is already on this computer.")
        else:
            names = [f"{p['label']} ({p['gb']:.1f} GB)" for p in parts]
            what = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            text = f"About {gb:.1f} GB to download: {what}."
            if st.on_disk_gb >= 1:
                text += f" {st.on_disk_gb:.0f} GB of the model is already in its folder."
            if st.own_files:
                text += " Your model files are used where they are."
            if gap:
                text += (f" This is a ready-made pack, and setup takes it from its own folder ({gap['folder']}), not from where your files are. "
                         "Copy or link your pack there to use it as it is" +
                         (f"; only {gap['free_gb']:.0f} GB are free on that drive, so choose a bigger drive with --data-dir" if gap.get("free_gb") is not None and gap["free_gb"] < gap["gb"] else "") + ".")
            if any(p["kind"] == "mmproj" for p in parts):
                text += " To skip the picture reader (the model then answers text only), add --vision off; or put its mmproj file next to your model files."
            if any(p["kind"] == "mtp" for p in parts):
                text += " To skip the draft layer (a little slower, less memory), add --mtp off."
            if any(p["kind"] == "dflash2" for p in parts):
                text += " To skip the DFlash2 drafter, add --drafting mtp."
        if not engine and here:
            text += (f" An engine ({', '.join(here[:3])}) is installed, but it did not pass HERO's check on this computer, so HERO looks for a working one "
                     "first. `hero components engine` says why.")
        elif not engine:
            text += " The engine for your graphics card is downloaded first (from the update source; its size is shown when it starts)."
        return {"gb": gb, "parts": parts, "engine_missing": not engine and not here, "engine_usable": engine, "own_files": st.own_files, "text": text}

    def ready_pack_gap(self) -> dict | None:
        s = self.s
        try:
            mod = self.catalog.hero.setup_module()
            _m, families, _c, _src = self.catalog.tables()
            if mod is None or not (families.get(s.family or "") or {}).get("ready") or not hasattr(mod, "ready_needed"):
                return None
            data = Path(s.data_dir) if s.data_dir else (self.existing_data_dir() or self.catalog.data_dir())
            models_dir = data / "models"
            need = 0
            for f in mod.ready_needed(s.model, models_dir):
                if not mod.ready_verified(mod.ready_where(models_dir, f), f[5]):
                    need += int(f[4])
            if need <= 0:
                return None
            probe = next((q for q in (models_dir, *models_dir.parents) if q.exists()), None)
            free = self.catalog.disk_free(probe) if probe is not None else None
            return {"gb": round(need / 1e9, 1), "folder": str(models_dir), "free_gb": free}
        except Exception:
            return None

    def preflight_words(self) -> list[str]:
        out: list[str] = list(self.identity_notes)
        try:
            from hero_control import engine_component as ec
            report = ec.status(Path(self.components_dir) if self.components_dir else None)
            if report.get("usable"):
                stale = self.stale_engine(report["engine"].get("version"))
                if stale:
                    out.append(stale + " Starting will look for a newer one first; `hero update` does the same.")
        except Exception:
            pass
        try:
            out += install_isolation_words(self.catalog, self.s.data_dir)
        except Exception:
            pass
        return out

    def plan(self) -> dict:
        s = self.s
        self.check_own_files()
        warns = [n.line() for n in (*S.check_access(s),)]
        warns += self.preflight_words()
        row = self.row()
        try:
            self.resolved_vision()
        except Exception:
            pass
        try:
            download = self.download_plan()
        except Exception:
            download = {"gb": None, "parts": [], "engine_missing": None, "own_files": bool(s.model_path),
                        "text": "How much would be downloaded could not be worked out here."}
        title = row.title if row is not None else (f"{s.family} {s.model}" if s.model else None)
        model = {"title": title, "family": s.family, "model": s.model, "model_gb": row.download_gb if row is not None else None,
                 "own_files": bool(s.model_path), "folder": s.model_path}
        out = {"profile": self.profile, "settings": s.to_dict(with_key=False), "warnings": warns,
               "flags": S.flags_text(s), "steps": list(STAGES), "model": model, "download": download, "drafting": self.drafting_plan_line()}
        return out

    def drafting_plan_line(self) -> str:
        from hero_control import drafting
        try:
            base, cfg = self.installed_state()
            want = self.drafting_inputs(cfg or {})
            return drafting.summary_line(drafting.decide(want["mode"], klass=want["klass"], model_name=want["model_name"], family=want["family"],
                                                        data_dir=want["data_dir"]))
        except Exception:
            return ""

    def run(self, *, start: bool = True) -> Result:
        self.restart_after = start
        try:
            self.check_own_files()
            if start:
                reused = self.check_serving()
                if reused is not None:
                    return reused
            self.ensure_engine()
            self.check_cancel()
            base = self.ensure_model()
            self.check_cancel()
            self.ensure_drafter(base)
            self.check_cancel()
            self.emit("config", "Writing this launch's settings…")
            cfg = self.build_config(base)
            self.ensure_profile(cfg)
            self.emit("config", "Settings are saved.", 100)
            if self.engine_problem:
                text = no_engine_final(self.engine_problem, self.s.name or self.name)
                self.emit("done", text, 100, level="warn")
                return Result(self.profile, [], self.s.api_key, None, self.notices + [text], str(cfg), serving=False,
                              engine_problem=self.engine_problem, final_text=text)
            self.tune()
            self.check_cancel()
            if not start:
                return Result(self.profile, [], self.s.api_key, self.tune_word, self.notices, str(cfg))
            self.start()
            self.save_choices()
            tunnel = self.open_access()
            urls = acc.urls_for(self.s, tunnel_url=tunnel)
            res = Result(self.profile, urls, self.s.api_key, self.tune_word, self.notices, str(cfg), tunnel)
            self.emit("done", "HERO is serving.", 100, urls=urls)
            return res
        except Cancelled:
            self._stop_children()
            raise
        except LaunchError:
            self._stop_children()
            raise

    def stop(self) -> dict:
        from hero_control import runtime
        out = runtime.stop(self.profile, timeout=180)
        acc.stop_tunnel(self.profile)
        return out


from hero_control.models import ISSUE_WORDS, plain_issue


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


CAUSE_LINE = re.compile(r"error|exception|failed|cannot|can't|could not|no device|not found|out of memory|unsupported|abort|invalid|missing|"
                        r"no kernel|illegal|denied|refus", re.I)
HSA_START = re.compile(r"hsa_exception|HSA_STATUS_ERROR", re.I)
HSA_START_NEXT = ("The graphics card was not ready yet; wait a few seconds and run it again. If it keeps happening, restart the PC "
                  "and report the log.")
KNOWN_CAUSES = (
    (re.compile(r"no device of requested type|device not found|no (gpu|sycl|level.zero) device|permission denied.*(dri|render)", re.I),
     "The engine could not open the graphics card. On Linux the account must be allowed to use it: add it to the render group "
     "(`sudo usermod -aG render $USER`), log in again and start it again."),
    (re.compile(r"out of memory|not enough (gpu |video |free )?memory|cudaerrormemory|allocation failed", re.I),
     "The card or memory ran out. Close other programs that use the card, or choose a smaller context (`--context 16k`) and start again."),
    (re.compile(r"tqk\d|no kernel|unsupported (quant|type|model)|unknown (quant|tensor) type", re.I),
     "This engine is too old for this model. Update it with `hero update` and start again."),
    (re.compile(r"dll|libcu|cannot open shared object|0xc0000135", re.I),
     "A library the engine needs is missing. Update the engine (`hero update`) or install the graphics driver again."),
)


def _lines_since(path: str | os.PathLike | None, mark: int | None, limit: int = 65536) -> list[str]:
    if not path:
        return []
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            start = 0 if (mark is None or mark > size) else mark
            stream.seek(max(start, size - limit))
            data = stream.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [x.rstrip() for x in data.splitlines() if x.strip()]


def engine_log_tail(config: Path | None, limit: int = 65536, since: dict | None = None) -> tuple[list[str], str | None]:
    log = None
    if config:
        try:
            log = read_config(config).get("log")
        except (OSError, ValueError):
            log = None
    if not log:
        return [], None
    if since is not None:
        return _lines_since(log, since.get(str(log)), limit), str(log)
    try:
        with open(log, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            data = stream.read().decode("utf-8", "replace")
    except OSError:
        return [], str(log)
    return [x.rstrip() for x in data.splitlines() if x.strip()], str(log)


def explain_engine_exit(result: dict, config: Path | None, marks: dict | None = None, server_log: Path | None = None) -> tuple[str, str]:
    server_lines = _lines_since(server_log, (marks or {}).get(str(server_log))) if (server_log and marks is not None) else []
    for x in server_lines:
        busy = re.search(r"port (\d+) is already in use", x)
        if busy:
            return (f"Port {busy.group(1)} is already in use by another program.",
                    f"Close it, or start with a different port (for example --port {int(busy.group(1)) + 1}). The server's log: {server_log}")
    lines, log = engine_log_tail(config, since=marks)
    if marks is not None and not lines:
        own = [x for x in server_lines if re.search(r"server\.py: error:|error:", x, re.I)]
        if own:
            lines, log = own, str(server_log)
    lines = lines or [x.strip() for x in str(result.get("log_tail") or "").split(" | ") if x.strip()]
    cause = next((x for x in reversed(lines) if CAUSE_LINE.search(x) and not x.lstrip().startswith(("hero generate: ", "hero serve: expert"))), None)
    cause = (cause or (lines[-1] if lines else "")).strip()
    cause = re.sub(r"^(\[hero\]\s*)?(\d{4}-\d\d-\d\d[ T][\d:.]+\s*)?", "", cause)[:240]
    state, why = result.get("state"), result.get("error") or result.get("message")
    if why == "startup_wait_expired":
        stage = "The model did not finish loading in time"
    elif why == "server_exited" or result.get("engine_exit_code") is not None:
        code = result.get("engine_exit_code")
        stage = "The engine stopped while it was loading the model" + (f" (exit code {code})" if code not in (None, 0) else "")
    else:
        stage = f"The server did not become ready ({state}: {why or 'see the engine log'})"
    hsa = HSA_START.search(" ".join(lines + [str(why or "")]))
    if hsa:
        real = next((x for x in reversed(lines) if any(p.search(x) for p, _ in KNOWN_CAUSES)), None)
        if real:
            hsa = None
            cause = re.sub(r"^(\[hero\]\s*)?(\d{4}-\d\d-\d\d[ T][\d:.]+\s*)?", "", real.strip())[:240]
        else:
            cause = ""
    text = stage + (f": {cause}" if cause else ".")
    if not text.endswith((".", "!")):
        text += "."
    step = HSA_START_NEXT if hsa else next((words for pattern, words in KNOWN_CAUSES if pattern.search(" ".join([cause, str(why or "")]))), "Run it again; if it repeats, report the log.")
    return text, step + (f" The engine's log: {log}" if log else " The engine's log has the reason (hero logs, or the log named in the run config).")


def _log_hint(config: Path | None) -> str:
    log = None
    if config:
        try:
            log = read_config(config).get("log")
        except (OSError, ValueError):
            log = None
    return f"The engine's log has the reason: {log}" if log else "The engine's log has the reason (hero logs, or the log named in the run config)."
