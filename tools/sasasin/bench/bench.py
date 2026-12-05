#!/usr/bin/env python3
"""Decode and prefill benchmark for the sasasin-linux-x86_64-hip-rdna4 engine on the Q38FN preset.

Starts `strata launch --preset Q38FN` with the given environment and launch arguments (stopping whatever runs first),
then measures:

* decode: 3 prompts x 3 runs, 256 tokens, temperature 0, after a 64-token warm-up. tok/s, ms per verify window and
  draft acceptance come from the engine log ("N generated in X ms ..."). The summary uses runs 2-3 of each prompt.
* prefill: N requests of an 18K-token prompt (prompt_18k.txt with a random 24-letter prefix, so no prefix cache), with
  the STRATA_PREFILL_TIMING phase line. The summary uses requests 3..N.
* --base K (thousands of tokens, e.g. 128): the prefill requests are coding-agent turns on top of a long cached
  context.  The conversation starts with [user: about K*1000 tokens of source code (engine/src/program/generate.cpp at
  commit 5afb1205e), assistant: a short reply] and each request adds [user: the 18K prompt with a random prefix]; the
  next request keeps that turn, adds a short assistant reply and a new 18K turn.  The server checkpoints at each
  prompt's last turn boundary, so a request reuses the conversation up to the previous turn and reads about 18K: the
  context grows by about 18K a request (one warm-up request first).  Each row records the context, reused and freshly
  read tokens; tok/s is the fresh tokens over the read time.
* --profile adds STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1 and prints the GPU stage table (ms per window,
  averaged over the decode runs). The profile stamps cost time: compare profiles with profiles, speed with speed.
* --greedy saves the temperature-0 answers (token ids are not exposed, the text is) for a later compare.

The engine's first start after a new build has come up in the slow prefill state twice; --starts 2 restarts once
before measuring.

Usage: bench.py LABEL [--env K=V ...] [--prefill N] [--base K] [--no-decode] [--profile] [--starts 2] [-- launch args]
Results: tools/sasasin/bench/results/LABEL.json (one JSON object) and a one-line summary on stdout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = Path.home() / ".local/state/strata/launch/q38fn.engine.log"
URL = "http://127.0.0.1:8080/v1/chat/completions"
PRESET = "Q38FN"
PROMPTS = {
    "code": "Write a Python class implementing a lock-free single-producer single-consumer ring buffer. Include careful comments on memory ordering and wrap-around handling.",
    "prose": "Explain in technical detail how a modern out-of-order CPU handles a branch misprediction, from the fetch stage to the retirement of the mispredicted instructions.",
    "agent": "You are a coding agent. Give a step-by-step plan to add pagination to a REST API endpoint that returns a large collection, including the database query changes, the response schema, and the tests to write.",
}


def ask(text, n: int, timeout: int = 1800) -> dict:
    msgs = text if isinstance(text, list) else [{"role": "user", "content": text}]
    body = json.dumps({"model": "x", "messages": msgs, "max_tokens": n,
                       "temperature": 0, "stream": False}).encode()
    for attempt in range(60):   # 503 while the engine is still loading or restarting (#267): wait and ask again
        req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code != 503 or attempt == 59:
                raise
            time.sleep(10)
    raise RuntimeError("unreachable")


def log_size() -> int:
    return LOG.stat().st_size if LOG.exists() else 0


def log_since(off: int) -> str:
    with open(LOG, "rb") as f:
        f.seek(off)
        return f.read().decode("utf8", "replace")


def engine_pid() -> str:
    out = subprocess.run(["pgrep", "-x", "strata-host"], capture_output=True, text=True).stdout.split()
    return out[0] if out else ""


def evicted_ms(pid: str) -> int:
    tot = 0
    for p in glob.glob(f"/sys/class/kfd/kfd/proc/{pid}/stats_*/evicted_ms"):
        try:
            tot += int(open(p).read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return tot


def start(env: dict, largs: list[str]) -> str:
    subprocess.run(["strata", "launch", "--stop", "--preset", PRESET], capture_output=True)
    time.sleep(10)
    off = log_size()
    full = {**os.environ, "STRATA_PREFILL_TIMING": "1", **env}   # env may set STRATA_PREFILL_TIMING=2
    r = subprocess.run(["timeout", "1500", "strata", "launch", "--preset", PRESET, "--no-tui", "--drafting", "auto", *largs],
                       env=full, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"launch failed ({r.returncode}): {r.stdout[-2000:]}{r.stderr[-2000:]}")
    return log_since(off)


def decode(greedy_out: list | None, profile: bool) -> tuple[list[dict], str]:
    pid = engine_pid()
    ask(PROMPTS["code"], 64)
    rows, prof_text = [], ""
    for name, p in PROMPTS.items():
        for i in range(3):
            off, e0 = log_size(), evicted_ms(pid)
            d = ask(p, 256)
            time.sleep(0.3)
            txt = log_since(off)
            m = re.search(r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)", txt)
            if not m:
                continue
            n_gen, acc = int(m.group(1)), int(m.group(4))
            win = max(1, n_gen - acc)
            rows.append(dict(p=name, i=i + 1, tps=float(m.group(3)), ms=int(m.group(2)), tokens=n_gen, acc=acc,
                             drafts=int(m.group(5)), win=win, ms_win=round(int(m.group(2)) / win, 3),
                             evict_ms=evicted_ms(pid) - e0))
            if profile:
                prof_text += txt
            if greedy_out is not None and i == 0:
                msg = d["choices"][0]["message"]
                greedy_out.append({"p": name, "reasoning": msg.get("reasoning_content") or "", "content": msg.get("content") or ""})
    return rows, prof_text


def gpu_stages(text: str) -> dict:
    """The mean of each 'decode GPU stages' entry over the lines in text: {"GDN layers: q8+qkv/q-idx gemv": ms, ...}."""
    acc: dict[str, list[float]] = {}
    for line in text.splitlines():
        if "decode GPU stages (ms/window):" not in line:
            continue
        body = line.split("decode GPU stages (ms/window):", 1)[1]
        for part, side in ((body.split("|")[0], "GDN"), (body.split("|")[1] if "|" in body else "", "QSA")):
            part = re.sub(r"^\s*(GDN|QSA) layers:", "", part)
            for name, val in re.findall(r"([A-Za-z0-9+/()\-. ]+?)\s+([\d.]+)(?=\s|$)", part):
                acc.setdefault(f"{side} {name.strip()}", []).append(float(val))
        t = re.search(r"total ([\d.]+) ms/window", line)
        if t:
            acc.setdefault("total", []).append(float(t.group(1)))
    return {k: round(statistics.mean(v), 3) for k, v in acc.items()}


def timing_lines(text: str) -> list[str]:
    return [l.split("strata decode timing:", 1)[1].strip() for l in text.splitlines() if "strata decode timing:" in l]


BASE_COMMIT = "5afb1205e"
CHARS_PER_TOKEN = 3.45   # generate.cpp with this tokenizer, measured (128K asked: 118K at 3.2; the row records the real count)


def long_context(k: int) -> list[dict]:
    src = subprocess.run(["git", "-C", str(HERE), "show", f"{BASE_COMMIT}:engine/src/program/generate.cpp"],
                         capture_output=True, text=True, check=True).stdout
    text = src[: int(k * 1000 * CHARS_PER_TOKEN)]
    return [{"role": "user", "content": "Read this source file; I will ask about it next.\n\n" + text},
            {"role": "assistant", "content": "I have read it. What would you like to know?"}]


def prefill(n: int, base_k: int = 0) -> list[dict]:
    base = (HERE / "prompt_18k.txt").read_text()
    hist = long_context(base_k) if base_k else None
    def turn() -> dict:
        return {"role": "user", "content": "".join(random.choices(string.ascii_lowercase, k=24)) + " " + base}
    if hist:   # the warm-up: reads the long context and checkpoints at the last turn boundary
        off = log_size()
        hist.append(turn())
        ask(hist, 1)
        time.sleep(0.5)
        m = re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms", log_since(off))
        print("warm-up:", m[-1] if m else "?", flush=True)
    hw = glob.glob("/sys/class/drm/card1/device/hwmon/hwmon*")
    pid = engine_pid()
    samples, stop = [], [False]

    def sampler():
        while not stop[0]:
            try:
                samples.append((time.time(), int(open(f"{hw[0]}/freq1_input").read()) // 1000000,
                                int(open(f"{hw[0]}/power1_average").read()) // 1000000))
            except (OSError, ValueError, IndexError):
                pass
            time.sleep(0.2)
    threading.Thread(target=sampler, daemon=True).start()
    rows = []
    for i in range(n):
        text = "".join(random.choices(string.ascii_lowercase, k=24)) + " " + base
        if hist:
            hist += [{"role": "assistant", "content": "Done. Next?"}, {"role": "user", "content": text}]
            text = hist
        off, e0, t0 = log_size(), evicted_ms(pid), time.time()
        ask(text, 1)
        t1 = time.time()
        time.sleep(0.5)
        txt = log_since(off)
        g = re.search(r"gemm gate/up (\d+)", txt)
        tps = re.search(r"read in (\d+) ms \(([\d.]+) tok/s\)", txt)
        ru = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in", txt)
        phases = re.search(r"strata prefill timing: \d+ tokens, GPU timeline (\d+) ms.*?: (.*)", txt)
        clk = sorted(s[1] for s in samples if t0 <= s[0] <= t1 and s[1] > 900)
        rows.append(dict(i=i + 1, tps=float(tps.group(2)) if tps else -1, gemm=int(g.group(1)) if g else -1,
                         gpu_ms=int(phases.group(1)) if phases else -1, sclk=clk[len(clk) // 2] if clk else -1,
                         evict_ms=evicted_ms(pid) - e0, ctx=int(ru.group(1)) if ru else -1,
                         reused=int(ru.group(2)) if ru else -1, fresh=int(ru.group(3)) if ru else -1,
                         phases=dict((k.strip(), int(v)) for k, v in re.findall(r"([a-z+/:,. ]+?) (\d+) \(", phases.group(2))) if phases else {}))
        time.sleep(1.5)
    stop[0] = True
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--env", action="append", default=[], help="K=V for the engine (repeat)")
    ap.add_argument("--prefill", type=int, default=6)
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--starts", type=int, default=1)
    ap.add_argument("--base", type=int, default=0, help="prefill on top of a cached context of about BASE thousand tokens")
    ap.add_argument("largs", nargs="*")
    a = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in a.env)
    if a.profile:
        env.setdefault("STRATA_DECODE_TIMING", "1")
        env.setdefault("STRATA_VERIFY_PROFILE", "1")
    for _ in range(a.starts):
        boot = start(env, a.largs)
    eng = re.search(r"engine started: (\S+)", boot)
    res = dict(label=a.label, base_k=a.base, env=env, largs=a.largs, at=time.strftime("%F %T"), engine=eng.group(1) if eng else "",
               chunk=(re.search(r"prompt chunk auto: (\d+)", boot) or [None, None])[1],
               restarted="never finished on the GPU" in boot,
               vram_free_mib=int((re.search(r"(\d+) MiB of VRAM free with everything loaded", boot) or [0, -1])[1]))
    greedy: list | None = [] if a.greedy else None
    if not a.no_decode:
        rows, prof = decode(greedy, a.profile)
        later = [r for r in rows if r["i"] > 1]
        res["decode"] = rows
        res["dec_tps"] = statistics.median(r["tps"] for r in later)
        res["dec_ms_win"] = statistics.median(r["ms_win"] for r in later)
        res["dec_acc"] = round(sum(r["acc"] for r in later) / max(1, sum(r["drafts"] for r in later)), 3)
        if a.profile:
            res["stages"] = gpu_stages(prof)
            res["timing"] = timing_lines(prof)
    if a.prefill:
        rows = prefill(a.prefill, a.base)
        later = [r for r in rows if r["i"] > 2] or rows
        res["prefill"] = rows
        res["pf_tps"] = statistics.median(r["tps"] for r in later)
        res["pf_gemm"] = statistics.median(r["gemm"] for r in later)
    if greedy is not None:
        res["greedy"] = greedy
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"{a.label}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res.get(k) for k in ("label", "engine", "chunk", "restarted", "vram_free_mib", "dec_tps", "dec_ms_win", "dec_acc", "pf_tps", "pf_gemm")}))
    if a.profile and "stages" in res:
        for k, v in res["stages"].items():
            print(f"  {k:40s} {v:7.3f}")


if __name__ == "__main__":
    main()
