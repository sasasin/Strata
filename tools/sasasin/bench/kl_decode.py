#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["regex", "numpy"]
# ///
"""Decode-window KL of the Q38FN preset: every token of terminal/data/quant_quality/v1 (5 x 1,000 tokens) is read
through the verify windows (teacher-forced, quant_quality.py run), and the runs are compared position by position.
First-token KL (kl_first.py) sees only the prompt path; this sees the decode kernels (HC, GEMV, experts, attention).

Run it with uv (the tokenizer of --base needs the `regex` module, which the script header declares):

    uv run tools/sasasin/bench/kl_decode.py run LABEL --engine VER_OR_DIR [--env K=V ...] [--slots 8700] [--kv int8] [--spec 3] [--base 128]
    uv run tools/sasasin/bench/kl_decode.py compare REF RUN [RUN ...]      (labels or .tsv paths)

Fixed so that a restart is byte-identical: --expert-cache 8700 (a byte budget of 8700 largest blobs = 11015 slots on
the R9700, about the everyday launch's 10800-11040; a budget above the free VRAM gives a slot count that moves with
the free VRAM, and 66 slots fewer alone is KL 0.0017), no adaptation, no prompt cache, the preset's own --kv int8
(quant_quality.py's fp16 is overridden).  `compare` prints the verdict against the decode opt-in criterion
(tools/sasasin/README.md): mean KL <= 0.002, KL p99 <= 0.03, at most 5 top-1 flips where the reference's top two are
more than 0.5 nat apart, perplexity within 0.5%.  A bitwise switch must give a byte-identical file.

--spec N: windows of N tokens (the preset's 3; the engine needs N >= 2 for this pack).
--step 1: 1-token windows on the preset's graphs (--spec 3 captures the 1-, 2- and 3-token windows; --spec 1 does not
start).  One request per token, each reusing the session the last one left: its one new token is read by the first
decode window, without drafts, whose logits STRATA_DUMP_FIRST_LOGITS writes; the rows are made from them here.
--base K: every segment is a new part after the same K*1024-token context (bench.py --base's text: generate.cpp at
5afb1205e, tokenized once into results/kl_decode/base<K>.ids.json).  The context is read batched once and
checkpointed 512 tokens before its end (512-token chunks; the end of a prompt itself is not checkpointed); each
segment restores that checkpoint and the last 512 context tokens and the segment are read through the windows (only
the segment's rows are kept), with the preset's --kv-resident 32768 (the K/V past it and the QSA selection are in play).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
QQ = REPO / "terminal" / "tools" / "quant_quality.py"
OUT = HERE / "results" / "kl_decode"
D = pathlib.Path.home() / ".local" / "share" / "strata"
LIMITS = {"kl": 0.002, "kl_p99": 0.03, "flips": 5, "ppl": 0.005}
MARGIN = 0.5
TOPK = 64
CK = 512   # --base: the checkpoint this many tokens before the context's end (a prompt's own end is not checkpointed)


def engine_dir(v: str) -> pathlib.Path:
    p = pathlib.Path(v)
    if p.is_dir():
        return p
    hits = sorted((D / "components" / "engine").glob(f"{v}*"))
    if len(hits) != 1:
        sys.exit(f"--engine {v}: {len(hits)} matches under {D / 'components' / 'engine'}")
    return hits[0]


def control_dir() -> pathlib.Path:
    """The Terminal's folder in use (`strata update` moves it); its expert-profile.bin is the one the preset starts with."""
    c = D / "components" / "control"
    p = c / json.loads((c / "active.json").read_text())["folder"]
    if not (p / "data" / "expert-profile.bin").is_file():
        sys.exit(f"no data/expert-profile.bin in {p}")
    return p


def cmd_run(a) -> int:
    e = engine_dir(a.engine)
    ctl = control_dir()
    OUT.mkdir(parents=True, exist_ok=True)
    wrap = OUT / "engine.sh"
    wrap.write_text('#!/bin/bash\n# the preset\'s K/V over quant_quality.py\'s fixed --kv fp16 (the last --kv wins)\n'
                    f'exec "$KLD_ENGINE/strata" "$@" --kv "$KLD_KV"\n')
    wrap.chmod(0o755)
    args = ["--pack", f"{D}/Strata-data/packs/unsloth-ud-iq2_xs",
            "--native", f"{D}/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
            "--expert-profile", f"{ctl}/data/expert-profile.bin", "--mtp", f"{D}/Strata-data/mtp/rt",
            "--rope-scaling", "yarn", "--rope-scale", "4", "--adapt-async", "0", "--aux-cpus", "auto", "--mmap-experts",
            "--resident-budget-gib", "30", "--spec", str(a.spec), "--spec-min-p", "0", "--vram-reserve-mib", "5120"]
    cfg = {"exe": str(wrap), "args": args, "cwd": str(ctl), "lib_dirs": [str(e)],
           "env": {"HSA_USERPTR_FOR_PAGED_MEM": "0", "GPU_PINNED_MIN_XFER_SIZE": "1048576"}}
    (OUT / f"{a.label}.config.json").write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ, KLD_ENGINE=str(e), KLD_KV=a.kv)
    subprocess.run(["strata", "launch", "--stop", "--preset", "Q38FN"], capture_output=True)
    if a.base or a.step:
        return run_base(a, cfg, env)
    cmd = [sys.executable, "-I", str(QQ), "run", "--config", str(OUT / f"{a.label}.config.json"),
           "--out", str(OUT / f"{a.label}.tsv"), "--gpu-experts", str(a.slots)]
    if not any(x.startswith("STRATA_SASASIN_OPTIN=") for x in a.env or []):
        cmd += ["--env", "STRATA_SASASIN_OPTIN=0"]
    for kv in a.env or []:
        cmd += ["--env", kv]
    r = subprocess.run(cmd, env=env)
    for line in open(OUT / f"{a.label}.tsv.stderr.txt", errors="replace"):
        if "expert cache " in line and " slots, " in line:
            print(a.label, line.strip())
            break
    return r.returncode


def base_ids(k: int) -> list[int]:
    f = OUT / f"base{k}.ids.json"
    if f.exists():
        return json.loads(f.read_text())
    sys.path.insert(0, str(QQ.parent))
    import strata_tokenizer as ST  # noqa: E402
    tp = D / "Strata-data" / "packs" / "unsloth-ud-iq2_xs" / "tokenizer"
    vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tok = ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((tp / "token_type.json").read_text()))
    src = subprocess.run(["git", "-C", str(HERE), "show", "5afb1205e:engine/src/program/generate.cpp"],
                         capture_output=True, text=True, check=True).stdout
    n = k * 1024
    ids = tok.encode(src[: int(n * 3.6)])
    if len(ids) < n:
        sys.exit(f"base: only {len(ids)} tokens")
    f.write_text(json.dumps(ids[:n]))
    return ids[:n]


def run_base(a, cfg: dict, env: dict) -> int:
    """--base / --step: the engine's own stdin protocol, as quant_quality.py run."""
    st = json.load(open(REPO / "terminal" / "data" / "quant_quality" / "v1" / "set.ids.json"))
    pre = base_ids(a.base) if a.base else []
    L, seg = len(pre), st["seg_tokens"]
    out = OUT / f"{a.label}.tsv"
    if out.exists():
        out.unlink()
    env = dict(env, **cfg["env"], STRATA_LOGPOS=str(out), STRATA_LOGPOS_TOPK="64", STRATA_ROUTE_TAIL_SKIP="0",
               STRATA_PREFILL_CPU_SHARE="0", STRATA_PCIE_FRAC_DEFAULT="old")
    env["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [env.get("LD_LIBRARY_PATH", "")])
    envs = list(a.env or [])
    if not any(x.startswith("STRATA_SASASIN_OPTIN=") for x in envs):
        envs.append("STRATA_SASASIN_OPTIN=0")
    for kv in envs:
        k, _, v = kv.partition("=")
        env[k] = v
    args = [cfg["exe"], "--serve", *cfg["args"], "--expert-cache", str(a.slots), "--adapt-every", "100000",
            "--pcie-frac", "0", "--suffix-draft", "0", "--prompt-cache", "6", "--prompt-cache-every", str(L - CK if L else 0),
            "--conversation-cache-mib", "0", "--kv-resident", "32768", "--max-context", str(L + seg + 512),
            "--short-read", str(seg + CK + 64), "--prefill", str(CK)]
    dump = OUT / f"{a.label}.first"
    if a.step:
        env["STRATA_DUMP_FIRST_LOGITS"] = str(dump)
        env.pop("STRATA_LOGPOS", None)
    err = open(str(out) + ".stderr.txt", "w")
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                         cwd=cfg["cwd"], env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        sys.exit(f"the engine ended before READY; see {out}.stderr.txt")

    def gen(ids: list[int]) -> str:
        p.stdin.write("GEN 1 " + ",".join(map(str, ids)) + "\n")
        p.stdin.flush()
        for line in p.stdout:
            if line.startswith(("DONE", "ERR")):
                return line.strip()
        return "EOF"

    def lines() -> int:
        return sum(1 for _ in open(out)) if out.exists() else 0

    import time
    if pre:
        t0 = time.time()
        r = gen(pre)
        print(f"context {L} tokens: {r[:60]} ({time.time() - t0:.0f} s)", flush=True)
    segs = []
    for s in st["segments"]:
        n0, t0 = lines(), time.time()
        ids = s["ids"]
        if a.step:   # one request per token: the first decode window's logits after ids[:k] are the row of position k - 1
            with open(out, "a") as fo:
                for k in range(1, len(ids)):
                    r = gen(pre + ids[:k])
                    if not r.startswith("DONE"):
                        break
                    fo.write(logit_row(dump, L + k - 1, ids[k]))
        else:
            r = gen(pre + ids)
        n1 = lines()
        print(f"{s['name']}: {n1 - n0} positions, {time.time() - t0:.1f} s ({r[:40]})", flush=True)
        if not r.startswith("DONE") or n1 - n0 < len(s["ids"]) // 2 or n1 - n0 > len(s["ids"]) + CK:
            p.kill()
            sys.exit(f"{s['name']}: {n1 - n0} positions scored (the context was not reused?); see {out}.stderr.txt")
        segs.append({"name": s["name"], "first_line": n0, "end_line": n1})
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=600)
    except subprocess.TimeoutExpired:
        p.kill()
    # keep the rows after the context (the windows also read the CK tokens after the checkpoint)
    rows = open(out).read().splitlines()
    kept, segs2 = [], []
    for sg in segs:
        n0 = len(kept)
        kept += [x for x in rows[sg["first_line"]:sg["end_line"]] if int(x.split("\t", 1)[0]) >= L]
        segs2.append({"name": sg["name"], "first_line": n0, "end_line": len(kept)})
    out.write_text("".join(x + "\n" for x in kept))
    pathlib.Path(str(out) + ".seg.json").write_text(json.dumps({"segments": segs2, "args": args, "env": envs}, indent=1))
    for line in open(str(out) + ".stderr.txt", errors="replace"):
        if "expert cache " in line and " slots, " in line:
            print(a.label, line.strip())
            break
    return 0


_dump_n = [0]


def logit_row(dump: pathlib.Path, pos: int, target: int) -> str:
    """One STRATA_LOGPOS-format row from the next STRATA_DUMP_FIRST_LOGITS file (deleted after it is read)."""
    import numpy as np
    f = pathlib.Path(f"{dump}.{_dump_n[0]}")
    _dump_n[0] += 1
    x = np.fromfile(f, dtype=np.float32).astype(np.float64)
    f.unlink()
    x -= x.max()
    lp = x - np.log(np.exp(x).sum())
    top = np.argsort(-lp)[:TOPK]
    am = int(top[0])
    cols = [pos, target, f"{lp[target]:.9f}", am, f"{lp[am]:.9f}", int(am == target), f"{lp[248046]:.9f}", f"{lp[target]:.9f}"]
    return "\t".join(map(str, cols + [f"{int(i)}:{lp[i]:.9f}" for i in top])) + "\n"


def path_of(x: str) -> str:
    return x if x.endswith(".tsv") else str(OUT / f"{x}.tsv")


def flips(ref: str, run: str) -> tuple[int, int]:
    def argmax_rows(p):
        out = []
        for line in open(p):
            f = line.rstrip("\n").split("\t")
            out.append((int(f[3]), float(f[8].split(":")[1]) - float(f[9].split(":")[1])))
        return out
    r, x = argmax_rows(ref), argmax_rows(run)
    if len(r) != len(x):
        sys.exit(f"{run}: {len(x)} rows, the reference has {len(r)}")
    n = sum(1 for _, m in r if m > MARGIN)
    return sum(1 for (t, m), (u, _) in zip(r, x) if m > MARGIN and t != u), n


def cmd_compare(a) -> int:
    sys.path.insert(0, str(QQ.parent))
    import quant_quality as Q  # noqa: E402
    ref = path_of(a.ref)
    R = Q.read_run(ref)
    print(f"reference: {ref}")
    print(f"{'run':24s} {'top1':>7s} {'KL':>8s} {'p99':>7s} {'flips>0.5':>10s} {'PPL':>11s}  verdict")
    for x in a.runs:
        p = path_of(x)
        if open(p, "rb").read() == open(ref, "rb").read():
            print(f"{pathlib.Path(p).stem:24s} byte-identical")
            continue
        v = Q.compare(R, Q.read_run(p))["all"]
        f, n = flips(ref, p)
        dppl = v["ppl"] / v["ppl_ref"] - 1
        ok = v["kl"] <= LIMITS["kl"] and v["kl_p99"] <= LIMITS["kl_p99"] and f <= LIMITS["flips"] and abs(dppl) <= LIMITS["ppl"]
        print(f"{pathlib.Path(p).stem:24s} {100 * v['top1']:6.2f}% {v['kl']:8.5f} {v['kl_p99']:7.4f} {f:4d}/{n:<5d} "
              f"{v['ppl']:.3f} {100 * dppl:+.2f}%  {'within' if ok else 'OUTSIDE'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("label")
    p.add_argument("--engine", required=True, help="an engine version prefix under components/engine, or a folder")
    p.add_argument("--env", action="append")
    p.add_argument("--slots", type=int, default=8700)
    p.add_argument("--kv", default="int8")
    p.add_argument("--spec", type=int, default=3)
    p.add_argument("--step", type=int, default=0, choices=(0, 1), help="1: 1-token windows, one request per token")
    p.add_argument("--base", type=int, default=0, help="K: the segments after a K*1024-token context")
    p = sub.add_parser("compare")
    p.add_argument("ref")
    p.add_argument("runs", nargs="+")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
