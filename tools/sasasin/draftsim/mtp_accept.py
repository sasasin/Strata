#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["regex", "numpy"]
# ///
"""MTP acceptance of several runtime packs on the same forced text (step 2 of the MTP acceptance study).

The text is a draft trace's (collect.py): every request's prompt is read as usual and the decode is forced to the trace's
tokens (STRATA_FOLLOW_DIR), so every arm meets the same tokens and only the drafts differ.  The engine is started directly
(the Q38FN preset's model, int8 KV) with the same expert slots for every arm; the running engine is stopped.

    uv run tools/sasasin/draftsim/mtp_accept.py run TRACE OUT_DIR --engine VER_OR_DIR --arm NAME=MTP_DIR [--arm ...]
    uv run tools/sasasin/draftsim/mtp_accept.py compare OUT_DIR REF_NAME NAME...
    uv run tools/sasasin/draftsim/mtp_accept.py speed TRACE OUT_DIR --engine VER --arm NAME=MTP_DIR@SLOTS [--rounds 3]

compare: acceptance by depth, tokens a window, and the change against REF with a 95% interval (requests resampled).  The
windows of two arms start at different places, so the pairing is by request, not by position.
speed: decode tok/s on the same forced text without the trace (it slows the draft), arms alternating, a new start each.  Give
each arm its own --expert-cache value (@SLOTS) so that all of them use the same VRAM: a larger draft layer takes it from the
experts.
TRACE and OUT_DIR hold this PC's own prompts: keep them in bench/results/ (git-ignored).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
sys.path.insert(0, str(HERE))
import kl_decode as KD  # noqa: E402
import sim  # noqa: E402

D = KD.D


def key(ids: list[int]) -> str:   # generate.cpp's prompt_key (FNV-1a 64 over the ids)
    h = 1469598103934665603
    for t in ids:
        h = ((h ^ t) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def run_arm(name: str, mtp: str, reqs: list[dict], a, e: Path, ctl: Path, slots: int, trace_on: bool = True) -> list[tuple[int, float]]:
    out = a.out.resolve()
    trace = out / f"{name}.trace.txt"
    trace.unlink(missing_ok=True)
    env = dict(os.environ, HSA_USERPTR_FOR_PAGED_MEM="0", GPU_PINNED_MIN_XFER_SIZE="1048576", STRATA_SASASIN_OPTIN="1",
               STRATA_VERIFY_DEVICE_HITS="1", STRATA_FOLLOW_DIR=str(out / "follow"))
    if trace_on:
        env.update(STRATA_SASASIN_DRAFT_TRACE=str(trace), STRATA_MTP_TOP2="1")
    env["LD_LIBRARY_PATH"] = f"{e}:" + env.get("LD_LIBRARY_PATH", "")
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    longest = max(len(r["prompt"]) + len(r["g"]) for r in reqs)
    args = [str(e / "strata"), "--serve", "--pack", f"{D}/Strata-data/packs/unsloth-ud-iq2_xs", "--native",
            f"{D}/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
            "--expert-profile", f"{ctl}/data/expert-profile.bin", "--mtp", mtp, "--mtp-draft-vocab", a.vocab,
            "--rope-scaling", "yarn", "--rope-scale", "4", "--adapt-async", "0", "--adapt-every", "100000", "--aux-cpus", "auto",
            "--mmap-experts", "--resident-budget-gib", "30", "--spec", str(a.spec), "--spec-min-p", "0", "--suffix-draft", "0",
            "--vram-reserve-mib", "3072", "--expert-cache", str(slots), "--pcie-frac", "0", "--conversation-cache-mib", "0",
            "--kv", "int8", "--prefill", "512", "--max-context", str(longest + 1024)]
    err = open(out / f"{name}.stderr.txt", "w")
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, cwd=ctl, env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        sys.exit(f"{name}: the engine ended before READY; see {name}.stderr.txt")
    t0, done_ms = time.time(), []
    for i, r in enumerate(reqs):
        p.stdin.write(f"GEN {len(r['g'])} " + ",".join(map(str, r["prompt"])) + "\n")
        p.stdin.flush()
        done = next((x.strip() for x in p.stdout if x.startswith(("DONE", "ERR"))), "EOF")
        if not done.startswith("DONE") or "nonfinite" in done:
            p.kill()
            sys.exit(f"{name}: request {i}: {done}")
        f = done.split()
        done_ms.append((int(f[1]), float(f[4])))
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=600)
    print(f"{name}: {len(reqs)} requests, {time.time() - t0:.0f} s", flush=True)
    for line in open(out / f"{name}.stderr.txt", errors="replace"):
        if "draft layer loaded" in line or ("expert cache " in line and " slots, " in line):
            print("  " + line.strip()[:200])
    return done_ms


def speed(a, reqs: list[dict], e: Path, ctl: Path) -> int:
    rates: dict[str, list[float]] = {}
    for k in range(a.rounds):
        for arm in a.arm if k % 2 == 0 else a.arm[::-1]:
            n, _, d = arm.partition("=")
            d, _, slots = d.partition("@")
            ms = run_arm(f"speed_{n}_{k}", d, reqs, a, e, ctl, int(slots or a.slots), False)
            rates.setdefault(n, []).append(1000 * sum(x[0] for x in ms) / sum(x[1] for x in ms))
            print(f"{n} round {k}: {rates[n][-1]:.2f} tok/s", flush=True)
    ref = next(iter(rates))
    for n, v in rates.items():
        print(f"{n:10s} mean {np.mean(v):.2f} tok/s ({min(v):.2f}..{max(v):.2f}), {100 * (np.mean(v) / np.mean(rates[ref]) - 1):+.2f}% against {ref}")
    return 0


def stats(out: Path, name: str, width: int) -> tuple[np.ndarray, list[dict]]:
    """per request: windows, tokens, then tested and accepted by depth 1..5 (full-width MTP windows only)"""
    reqs, rows = sim.load(out / f"{name}.trace.txt"), []
    for r in reqs:
        v = np.zeros(12)
        for w in r["win"]:
            if w["sfx"] or w["T"] != width:
                continue
            v[0] += 1
            v[1] += w["a"] + 1
            for d in range(1, min(w["T"], w["a"] + 2)):
                v[1 + d] += 1
                v[6 + d] += d <= w["a"]
        rows.append(v)
    return np.array(rows), reqs


def compare(a) -> int:
    names = [a.ref, *a.names]
    data = {n: stats(a.out, n, a.spec) for n in names}
    base = data[a.ref]
    for n in names[1:]:
        same = sum(x["prompt"] == y["prompt"] and x["g"][:64] == y["g"][:64] for x, y in zip(base[1], data[n][1]))
        print(f"{n}: the forced text is the reference's in {same} of {len(base[1])} requests")
    f = lambda v: (v[1] / v[0], *(v[6 + d] / max(v[1 + d], 1) for d in range(1, a.spec)))   # noqa: E731
    rng = np.random.default_rng(1)
    pick = rng.integers(0, len(base[0]), (4000, len(base[0])))
    print(f"{'arm':10s} {'windows':>8s} {'tokens/window':>14s}  acceptance by depth")
    for n in names:
        v = data[n][0].sum(0)
        print(f"{n:10s} {int(v[0]):8d} {f(v)[0]:14.3f}  " + " ".join(f"{x:.4f}" for x in f(v)[1:]))
    for n in names[1:]:
        A, B = base[0], data[n][0]
        d = np.array([np.array(f(B[i].sum(0))) - np.array(f(A[i].sum(0))) for i in pick])
        rel = np.array([f(B[i].sum(0))[0] / f(A[i].sum(0))[0] - 1 for i in pick])
        pt = np.array(f(B.sum(0))) - np.array(f(A.sum(0)))
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        print(f"{n} - {a.ref}: tokens/window {100 * (f(B.sum(0))[0] / f(A.sum(0))[0] - 1):+.2f}% "
              f"({100 * np.percentile(rel, 2.5):+.2f}..{100 * np.percentile(rel, 97.5):+.2f}); acceptance points " +
              ", ".join(f"depth {k}: {100 * pt[k]:+.2f} ({100 * lo[k]:+.2f}..{100 * hi[k]:+.2f})" for k in range(1, a.spec)))
    return 0


def run_args(q: argparse.ArgumentParser) -> None:
    q.add_argument("trace", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("--engine", required=True)
    q.add_argument("--arm", action="append", required=True, help="NAME=MTP_DIR")
    q.add_argument("--vocab", default=f"{D}/Strata-data/mtp/draft_vocab_ja_en_code.bin")
    q.add_argument("--slots", type=int, default=7000)
    q.add_argument("--spec", type=int, default=3)
    q.add_argument("--limit", type=int, default=0, help="only the first N requests")
    q.add_argument("--env", action="append", default=[])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    sp = sub.add_parser("speed")
    sp.add_argument("--rounds", type=int, default=3)
    for q in (r, sp):
        run_args(q)
    c = sub.add_parser("compare")
    c.add_argument("out", type=Path)
    c.add_argument("ref")
    c.add_argument("names", nargs="+")
    c.add_argument("--spec", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "compare":
        return compare(a)
    reqs = [x for x in sim.load(a.trace) if len(x["win"]) >= 5]
    reqs = reqs[: a.limit] if a.limit else reqs
    (a.out / "follow").mkdir(parents=True, exist_ok=True)
    for x in reqs:
        (a.out / "follow" / f"{key(x['prompt'])}.txt").write_text(",".join(map(str, x["g"])) + "\n")
    subprocess.run(["strata", "launch", "--stop", "--preset", "Q38FN"], capture_output=True)
    e, ctl = KD.engine_dir(a.engine), KD.control_dir()
    if a.cmd == "speed":
        return speed(a, reqs, Path(e), Path(ctl))
    for arm in a.arm:
        n, _, d = arm.partition("=")
        run_arm(n, d, reqs, a, Path(e), Path(ctl), a.slots)
    return 0


if __name__ == "__main__":
    sys.exit(main())
