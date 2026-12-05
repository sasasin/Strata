#!/usr/bin/env python3
"""Time `strata launch --preset Q38FN --no-tui` until the OpenAI API answers a real completion.

Stops whatever runs, optionally evicts the model files from the page cache (posix_fadvise DONTNEED, no root
needed for files we own; pages mapped by a live process stay), starts the launch, stamps every new line of the
engine log with the seconds since the start, and polls /v1/chat/completions (max_tokens 1) until it answers 200.

Usage: startup.py LABEL [--cold] [--env K=V ...] [--keep] [-- launch args]
Writes results/startup/LABEL.json and LABEL.log (the stamped log lines).
"""
import ctypes
import json
import mmap
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = Path.home() / ".local/state/strata/launch/q38fn.engine.log"
SERVER_LOG = Path.home() / ".local/state/strata/runtime/launch-q38fn.server.log"
URL = "http://127.0.0.1:8080/v1/chat/completions"
PRESET = "Q38FN"
DATA = Path.home() / ".local/share/strata/Strata-data"
FILES = sorted((DATA / "models/unsloth-UD-IQ2_XS").glob("*.gguf")) + sorted((DATA / "packs/unsloth-ud-iq2_xs").rglob("*")) \
    + sorted((DATA / "mtp/rt").rglob("*"))

libc = ctypes.CDLL("libc.so.6", use_errno=True)


def cached_bytes(p: Path) -> int:
    """Bytes of p in the page cache (mincore over a read-only mapping)."""
    size = p.stat().st_size
    if size == 0:
        return 0
    fd = os.open(p, os.O_RDONLY)
    try:
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        pages = (size + 4095) // 4096
        vec = (ctypes.c_ubyte * pages)()
        libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec)
        libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
        return sum(b & 1 for b in vec) * 4096
    finally:
        os.close(fd)


def evict(p: Path) -> None:
    fd = os.open(p, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def cache_state() -> dict:
    tot = cached = 0
    for f in FILES:
        if f.is_file():
            tot += f.stat().st_size
            cached += cached_bytes(f)
    return {"files_gib": round(tot / 2**30, 2), "cached_gib": round(cached / 2**30, 2)}


def try_ask() -> int:
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1,
                       "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        return 0


def main() -> None:
    args = sys.argv[1:]
    label = args.pop(0)
    largs: list[str] = []
    if "--" in args:
        i = args.index("--")
        largs, args = args[i + 1:], args[:i]
    env: dict[str, str] = {}
    cold = keep = False
    while args:
        a = args.pop(0)
        if a == "--cold":
            cold = True
        elif a == "--keep":
            keep = True
        elif a == "--env":
            k, v = args.pop(0).split("=", 1)
            env[k] = v
    out = HERE / "results" / "startup"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["strata", "launch", "--stop", "--preset", PRESET], capture_output=True)
    time.sleep(5)
    if cold:
        for f in FILES:
            if f.is_file():
                evict(f)
    pre = cache_state()
    mem = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.split(":")[0] in ("MemAvailable", "Cached", "MemFree")}
    off = LOG.stat().st_size if LOG.exists() else 0
    soff = SERVER_LOG.stat().st_size if SERVER_LOG.exists() else 0
    lines: list[tuple[float, str]] = []
    t0 = time.monotonic()
    stop = threading.Event()

    def tail(path: Path, start: int, prefix: str) -> None:
        pos = start
        buf = b""
        while not stop.is_set():
            try:
                with open(path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
            except FileNotFoundError:
                chunk = b""
            if chunk:
                pos += len(chunk)
                buf += chunk
                *done, buf = buf.split(b"\n")
                now = time.monotonic() - t0
                for d in done:
                    lines.append((now, prefix + d.decode("utf8", "replace")))
            time.sleep(0.05)

    th = threading.Thread(target=tail, args=(LOG, off, ""), daemon=True)
    th.start()
    th2 = threading.Thread(target=tail, args=(SERVER_LOG, soff, "[server] "), daemon=True)
    th2.start()
    full = {**os.environ, **env}
    proc = subprocess.Popen(["strata", "launch", "--preset", PRESET, "--no-tui", "--drafting", "auto", *largs],
                            env=full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    launch_lines: list[str] = []

    def read_launch() -> None:
        for l in proc.stdout:
            lines.append((time.monotonic() - t0, "[launch] " + l.rstrip()))
            launch_lines.append(l)

    lt = threading.Thread(target=read_launch, daemon=True)
    lt.start()
    t_return = None
    t_ready = None
    t_first_ok = None
    launch_out = ""
    while time.monotonic() - t0 < 1800:
        if t_return is None and proc.poll() is not None:
            t_return = time.monotonic() - t0
            if proc.returncode != 0:
                break
        st = try_ask()
        if st == 200:
            t_first_ok = time.monotonic() - t0
            break
        if st and t_ready is None:
            t_ready = time.monotonic() - t0   # the HTTP side answers (503 while loading)
        time.sleep(0.2)
    if t_return is None:
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            pass
        t_return = time.monotonic() - t0
    time.sleep(1)
    lt.join(timeout=5)
    launch_out = "".join(launch_lines)
    stop.set()
    th.join()
    th2.join()
    res = {"label": label, "cold": cold, "env": env, "largs": largs, "cache_before": pre, "mem_before_mib": mem,
           "http_up_s": t_ready, "launch_return_s": round(t_return, 2), "first_completion_s": t_first_ok,
           "launch_rc": proc.returncode}
    lines.sort(key=lambda x: x[0])
    (out / f"{label}.log").write_text("".join(f"{t:8.2f} {l}\n" for t, l in lines) + "\n--- launch output\n" + launch_out)
    (out / f"{label}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not keep:
        subprocess.run(["strata", "launch", "--stop", "--preset", PRESET], capture_output=True)


if __name__ == "__main__":
    main()
