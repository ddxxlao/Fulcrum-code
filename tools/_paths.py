from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]


def _install_dirs() -> list[Path]:
    out: list[Path] = []
    raw = os.environ.get("HERO_INSTALL_DIR")
    if raw:
        out.append(Path(raw).expanduser())
    try:
        if str(ENGINE) not in sys.path:
            sys.path.append(str(ENGINE))
        from hero_control import discovery
        out.append(discovery.app_install_dir())
        out += [pl.path for pl in discovery.places(here=ENGINE)]
    except Exception:
        pass
    return out


def gguf_py() -> str:
    cands = [os.environ.get("HERO_GGUF_PY"), ENGINE / "third_party" / "llama.cpp" / "gguf-py",
             ENGINE.parents[min(1, len(ENGINE.parents) - 1)] / ".ref" / "llama.cpp" / "gguf-py"]
    cands += [d / "third_party" / "llama.cpp" / "gguf-py" for d in _install_dirs()]
    for c in cands:
        if c and (Path(c) / "gguf").is_dir():
            return str(c)
    sys.exit("llama.cpp's gguf-py was not found. Set HERO_GGUF_PY to the gguf-py folder of any llama.cpp checkout "
             "(<llama.cpp>/gguf-py), or run setup.py once (it downloads llama.cpp into third_party/ of the install "
             "folder; in the desktop app or the Terminal package that folder is HERO_INSTALL_DIR, which this tool also "
             "looks in)")


def add_gguf_py() -> None:
    p = gguf_py()
    if p not in sys.path:
        sys.path.insert(0, p)
