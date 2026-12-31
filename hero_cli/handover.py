from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ENV_GUARD = "HERO_HANDOVER"
ENV_OFF = "HERO_NO_HANDOVER"
ENV_CHECKOUT = "HERO_HANDOVER_IN_CHECKOUT"


def running_from_checkout() -> bool:
    return (Path(__file__).resolve().parents[1] / ".git").exists()
_FOLDER = re.compile(r"^[\w.+-]+$")
_VERSION = re.compile(r"^[0-9]+(\.[0-9]+){1,3}(-[0-9A-Za-z][0-9A-Za-z.]*)?$")


def components_dir(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    if environ.get("HERO_COMPONENTS_DIR"):
        return Path(environ["HERO_COMPONENTS_DIR"])
    home = Path.home()
    if os.name == "nt":
        return Path(environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")) / "HERO" / "components"
    return Path(environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")) / "hero" / "components"


def version_key(text) -> tuple[int, ...] | None:
    if not isinstance(text, str) or not _VERSION.fullmatch(text.strip()):
        return None
    base, dash, _pre = text.strip().partition("-")
    parts = [int(p) for p in base.split(".")]
    return tuple(parts + [0] * (4 - len(parts))) + ((0, _pre_rank(_pre)) if dash else (1, ()))


def _pre_rank(pre: str) -> tuple:
    order = {"alpha": 0, "a": 0, "beta": 1, "b": 1, "rc": 2}
    m = re.match(r"([A-Za-z]*)\.?([0-9]*)", pre)
    word, number = (m.group(1).lower(), int(m.group(2) or 0)) if m else ("", 0)
    return (order.get(word, 3), number)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bundled_python(folder: Path) -> Path:
    return folder / "python" / "python.exe" if os.name == "nt" else folder / "python" / "bin" / "python3"


def find_target(running: str, environ=None, root: Path | None = None):
    root = components_dir(environ) if root is None else Path(root)
    base = root / "control"
    try:
        pointer = _read_json(base / "active.json")
    except (OSError, ValueError):
        return None, None, None
    if not isinstance(pointer, dict):
        return None, None, None
    name = pointer.get("folder")
    if not isinstance(name, str) or not _FOLDER.fullmatch(name) or name in (".", ".."):
        return None, None, "its pointer names a folder outside the control folder"
    folder = base / name
    try:
        if folder.resolve().parent != base.resolve():
            return None, None, "its pointer names a folder outside the control folder"
    except OSError:
        return None, None, None
    version = None
    for source in ("VERSION", "BUNDLE.json"):
        try:
            if source == "VERSION":
                version = (folder / source).read_text(encoding="utf-8-sig").strip()
            else:
                version = _read_json(folder / source).get("version")
        except (OSError, ValueError, AttributeError):
            continue
        if version_key(version):
            break
        version = None
    if version is None:
        version = pointer.get("version")
    have, want = version_key(running), version_key(version)
    if have is None:
        return None, None, None
    if want is None:
        return (None, None, f"its version ({version!r}) cannot be read") if version else (None, None, None)
    if want <= have:
        return None, None, None
    if not (bundled_python(folder).is_file() and (folder / "hero.py").is_file() and (folder / "hero_control").is_dir()):
        return None, version, f"{folder} is missing its interpreter or entry point"
    return folder, version, None


def _child_env(environ) -> dict:
    env = dict(environ)
    env[ENV_GUARD] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    return env


def maybe_hand_over(argv, environ=None, root=None, running=None, execv=None, run=None, warn=None) -> int | None:
    environ = os.environ if environ is None else environ
    if environ.get(ENV_GUARD) or environ.get(ENV_OFF):
        return None
    if root is None and not environ.get(ENV_CHECKOUT) and running_from_checkout():
        return None
    if running is None:
        import hero_cli
        running = hero_cli.version()
    warn = warn or (lambda text: sys.stderr.write(text + "\n"))
    try:
        folder, version, problem = find_target(running, environ, root)
    except Exception:
        return None
    if problem:
        what = f"Control {version}" if version else "Control"
        warn(f"hero: a newer {what} was installed but {problem}; running {running} instead. Run `hero update` again to repair it.")
        return None
    if folder is None:
        return None
    python, entry = str(bundled_python(folder)), str(folder / "hero.py")
    command = [python, entry, *argv]
    env = _child_env(environ)
    if os.name != "nt":
        try:
            (execv or os.execve)(python, command, env)
        except OSError as exc:
            warn(f"hero: could not start the updated Control {version} ({exc.strerror or exc}); running {running} instead.")
        return None
    try:
        return (run or subprocess.call)(command, env=env, cwd=os.getcwd())
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        warn(f"hero: could not start the updated Control {version} ({exc.strerror or exc}); running {running} instead.")
        return None


OLD_LAUNCHER_TEXT = "This Terminal cannot switch to the new Control by itself. Run the HERO install command once more to update it."
OLD_LAUNCHER_EXIT = 7
_STAGE_FOLDER = ".s"


def refuse_old_updater(argv, environ=None, tree=None) -> int | None:
    environ = os.environ if environ is None else environ
    if list(argv) != ["--version"] or environ.get("HERO_NO_ACQUIRE") != "1" or environ.get(ENV_GUARD):
        return None
    tree = Path(__file__).resolve().parents[1] if tree is None else Path(tree)
    if tree.parent.name != _STAGE_FOLDER:
        return None
    sys.stdout.write(OLD_LAUNCHER_TEXT + "\n")
    return OLD_LAUNCHER_EXIT
