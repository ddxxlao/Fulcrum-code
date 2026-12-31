from __future__ import annotations

import calendar
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from hero_control import atomic

DEFAULT_CHUNK = 32 << 20


class _NoRange(Exception):
    pass


class _DiskError(Exception):
    pass


class _PieceFailed(Exception):
    pass


class _Changed(Exception):
    pass


_CONTENT_RANGE = re.compile(r"\s*bytes (\d+)-(\d+)/(\d+)\s*$")


def _etag(headers) -> str | None:
    raw = (headers.get("ETag") or "").strip()
    if raw[:2] in ("W/", "w/"):
        raw = raw[2:]
    return raw.strip('"') or None


def _check_ranged(r, pos: int, end: int, total: int, etag: str | None):
    if r.status != 206:
        raise _NoRange(f"HTTP {r.status}")
    m = _CONTENT_RANGE.match(r.headers.get("Content-Range") or "")
    if not m or (int(m.group(1)), int(m.group(2)), int(m.group(3))) != (pos, end, total):
        raise _NoRange(f"Content-Range {(r.headers.get('Content-Range') or '')!r} for bytes {pos}-{end}/{total}")
    cl = (r.headers.get("Content-Length") or "").strip()
    if cl and cl.isdigit() and int(cl) != end - pos + 1:
        raise OSError(f"Content-Length {cl} for {end - pos + 1} bytes asked")
    got = _etag(r.headers)
    if etag and got and got != etag:
        raise OSError("the server answered with another version of the file")


def _write_all(f, pos: int, data):
    view = memoryview(data)
    f.seek(pos)
    done_n = 0
    while done_n < len(view):
        n = f.write(view[done_n:])
        if not n:
            raise OSError("the disk took no more bytes")
        done_n += n


def _read_exact(f, pos: int, n: int) -> bytes:
    f.seek(pos)
    parts = []
    while n > 0:
        b = f.read(n)
        if not b:
            break
        parts.append(b)
        n -= len(b)
    return b"".join(parts)


def _url_ttl(url: str):
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    try:
        if "Expires" in q:
            ttl = float(q["Expires"][0]) - time.time()
        elif "X-Amz-Expires" in q and "X-Amz-Date" in q:
            t0 = calendar.timegm(time.strptime(q["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ"))
            ttl = t0 + float(q["X-Amz-Expires"][0]) - time.time()
        else:
            return None
    except (ValueError, OverflowError):
        return None
    return ttl if 0 < ttl < 30 * 86400 else None


class _Source:

    def __init__(self, url: str, total: int, open_url):
        self.open_url = open_url
        self.url, self.total = url, total
        self.final, self.deadline = None, None
        self.etag = None
        self.lock = threading.Lock()

    def resolve(self, stale=None) -> str:
        with self.lock:
            if stale is not None and self.final is not None and self.final != stale:
                return self.final
            req = urllib.request.Request(self.url, headers={"User-Agent": "hero-setup", "Range": "bytes=0-0"})
            with self.open_url(req, timeout=60) as r:
                cr = (r.headers.get("Content-Range") or "").strip()
                if r.status != 206 or cr != f"bytes 0-0/{self.total}":
                    raise _NoRange(f"HTTP {r.status}, Content-Range {cr!r}")
                tag = _etag(r.headers)
                if self.etag and tag and tag != self.etag:
                    raise _Changed(f"the file on the server changed while it was downloaded ({self.etag[:12]} -> {tag[:12]})")
                self.etag = self.etag or tag
                r.read(1)
                final = r.geturl() or self.url
            ttl = _url_ttl(final)
            self.final = final
            self.deadline = time.monotonic() + max(ttl - 120, 0) if ttl else None
            return final

    def get(self) -> str:
        with self.lock:
            cur, expired = self.final, self.deadline is not None and time.monotonic() >= self.deadline
        return self.resolve(stale=cur) if cur is None or expired else cur


class _Pieces:

    def __init__(self, total: int, done: set, conns: int = 1, chunk: int = DEFAULT_CHUNK):
        self.chunk = chunk
        self.total, self.n, self.conns = total, -(-total // self.chunk), conns
        self.done, self.flight = set(done), {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.abort_round = threading.Event()
        self.fatal, self.errors = None, []

    def size(self, i: int) -> int:
        return min((i + 1) * self.chunk, self.total) - i * self.chunk

    def add(self, i: int, n: int):
        with self.lock:
            self.flight[i] = self.flight.get(i, 0) + n

    def finish(self, i: int):
        with self.lock:
            self.flight.pop(i, None)
            self.done.add(i)

    def have(self) -> int:
        with self.lock:
            return sum(self.size(i) for i in self.done) + sum(self.flight.values())

    def snapshot(self) -> set:
        with self.lock:
            return set(self.done)


    def save(self, part: Path) -> bool:
        return _save_pieces(part, self.total, self.snapshot(), self.chunk)


def _ranges(done) -> list:
    out = []
    for i in sorted(done):
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def _prefix_bytes(done: set, total: int, chunk: int) -> int:
    i = 0
    while i in done:
        i += 1
    return min(i * chunk, total)


def _load_pieces(part: Path, total: int, chunk: int) -> set:
    side = part.with_name(part.name + ".chunks")
    n = -(-total // chunk)
    try:
        size = part.stat().st_size if part.is_file() else None
    except OSError:
        size = None
    if side.is_file():
        try:
            data = json.loads(side.read_text(encoding="utf-8"))
            if data.get("v") == 1 and data.get("total") == total and data.get("chunk") == chunk and size is not None:
                done = {i for a, b in data["done"] for i in range(int(a), min(int(b), n))}
                return {i for i in done if min((i + 1) * chunk, total) <= size}
        except (OSError, ValueError, TypeError, KeyError):
            pass
        side.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
        return set()
    if size is None:
        return set()
    if size > total:
        part.unlink(missing_ok=True)
        return set()
    return set(range(n)) if size >= total else set(range(size // chunk))


def _save_pieces(part: Path, total: int, done: set, chunk: int) -> bool:
    try:
        with open(part, "r+b") as g:
            os.fsync(g.fileno())
        side = part.with_name(part.name + ".chunks")
        tmp = side.with_name(side.name + ".tmp")
        tmp.write_text(json.dumps({"v": 1, "total": total, "chunk": chunk, "done": _ranges(done)}), encoding="utf-8")
        with open(tmp, "r+b") as g:
            os.fsync(g.fileno())
        atomic.replace(tmp, side)
        return True
    except OSError:
        return False


def _claim_part(part: Path, url: str, etag: str | None = None):
    src = part.with_name(part.name + ".src")
    try:
        old = json.loads(src.read_text(encoding="utf-8")) if src.is_file() else None
    except (OSError, ValueError):
        old = {}
    if old is not None:
        same = isinstance(old, dict) and old.get("url") == url and not (old.get("etag") and etag and old.get("etag") != etag)
        if not same:
            part.unlink(missing_ok=True)
            part.with_name(part.name + ".chunks").unlink(missing_ok=True)
            src.unlink(missing_ok=True)
            old = None
    if old is None or (etag and not old.get("etag")):
        try:
            src.write_text(json.dumps({"url": url, "etag": etag}), encoding="utf-8")
        except OSError:
            pass


def _single_ready(part: Path, chunk: int):
    side = part.with_name(part.name + ".chunks")
    if not side.is_file():
        return
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
        keep = _prefix_bytes({i for a, b in data["done"] for i in range(int(a), int(b))}, int(data["total"]), chunk)
        if data.get("chunk") != chunk:
            keep = 0
    except (OSError, ValueError, TypeError, KeyError):
        keep = 0
    try:
        if part.is_file():
            with open(part, "r+b") as g:
                g.truncate(min(keep, part.stat().st_size))
    except OSError:
        part.unlink(missing_ok=True)
    side.unlink(missing_ok=True)


class StallNote:

    AFTER = 120.0

    def __init__(self, now: float = 0.0):
        self.have, self.since, self.said = -1, now, 0.0

    def check(self, have: int, total: int, now: float) -> str | None:
        if have != self.have:
            self.have, self.since, self.said = have, now, 0.0
            return None
        idle = now - self.since
        if idle < self.AFTER or now - self.said < 60:
            return None
        self.said = now
        return (f"no data for {int(idle // 60)} min at {100 * have // max(1, total)}%: the connection is stuck. It keeps trying; to stop, press Ctrl+C, "
                "and run the same command again: the download continues where it stopped")
