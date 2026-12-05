#!/usr/bin/env python3
"""First-token KL of the prompt path: the logits after each prompt (serve's STRATA_DUMP_FIRST_LOGITS), one engine start per
configuration, the same prompts in the same order.

    kl_first.py run LABEL [--env K=V ...] [-- launch args]   # results/kl_LABEL/first.<n>
    kl_first.py compare REF LABEL [LABEL ...]                # KL(REF || LABEL), top-1, per prompt and mean
    kl_first.py run LABEL --base 128 ...                     # each prompt a new turn on a ~128K-token context (bench.py
                                                             # --base's conversation): the long-context paths (the
                                                             # matrix-core QSA scorer past 28,672 tokens) are read

The prompts are slices of prompt_18k.txt (no random prefix: each start parks nothing it reuses, and the slices do not
share a prefix): the whole text (18K tokens), three ~6K slices, two ~3K slices (below the 4096-token gate of the gfx12
upmix) and a short one.  Chunk 16384 and no conversation spill, as bench.py's prefill runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import math
from array import array

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402


def prompts() -> list[str]:
    t = (HERE / "prompt_18k.txt").read_text()
    n = len(t)
    out = [t]
    for i in range(3):
        out.append(t[i * n // 3:(i + 1) * n // 3])
    out.append(t[n // 2:n // 2 + n // 6])
    out.append(t[n // 6:n // 6 + n // 6])
    out.append(t[:2000])
    return out


def run(label: str, env: dict, largs: list[str], base_k: int = 0) -> None:
    d = HERE / "results" / f"kl_{label}"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("first.*"):
        f.unlink()
    env = dict(env, STRATA_DUMP_FIRST_LOGITS=str(d / "first"), STRATA_GFX12_CHUNK=env.get("STRATA_GFX12_CHUNK", "16"))
    # --base: the GPU expert cache's size follows the free memory at each start (10715..10756 experts here), and which
    # experts sit on the GPU moves the bits: it is fixed; and the conversation cache is off (each prompt parked a 130K
    # conversation, 8.9 GB for four: the RAM ran out, the driver paused the GPU and the engine restarted mid-run)
    fixed = ["--set", "expert-cache=10700", "--set", "conversation-cache-mib=0"] if base_k else []
    boot = bench.start(env, ["--set", "conversation-spill-mib=0", *fixed, *largs])
    eng = [l for l in boot.splitlines() if "engine started" in l]
    hist = bench.long_context(base_k) if base_k else []
    meta = dict(label=label, base_k=base_k, env=env, largs=largs, at=time.strftime("%F %T"), engine=eng[-1] if eng else "")
    for i, p in enumerate(prompts()):
        off = bench.log_size()
        bench.ask(hist + [{"role": "user", "content": p}] if hist else p, 1)
        time.sleep(0.5)
        m = [l for l in bench.log_since(off).splitlines() if "read in" in l]
        print(i, m[-1].split("strata serve:")[-1].strip()[:110] if m else "?", flush=True)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))


def load(label: str) -> list[list[float]]:
    d = HERE / "results" / f"kl_{label}"
    files = sorted(d.glob("first.*"), key=lambda f: int(f.suffix[1:]))
    out = []
    for f in files:
        a = array("f")
        a.frombytes(f.read_bytes())
        out.append(list(a))
    return out


def lsm(x: list[float]) -> list[float]:
    m = max(x)
    z = m + math.log(math.fsum(math.exp(v - m) for v in x))
    return [v - z for v in x]


def compare(ref: str, labels: list[str]) -> None:
    a = [lsm(x) for x in load(ref)]
    for lab in labels:
        b = [lsm(y) for y in load(lab)]
        if len(b) != len(a):   # a run without the startup request's dump: the files no longer pair up by prompt
            print(f"WARNING: {ref} has {len(a)} dumps, {lab} {len(b)}: the pairs are shifted; run {lab} again")
        kls, same = [], 0
        for px, py in zip(a, b):
            kls.append(math.fsum(math.exp(p) * (p - q) for p, q in zip(px, py)))
            same += int(px.index(max(px)) == py.index(max(py)))
        print(f"{ref} || {lab}: prompts {len(kls)}, same top-1 {same}/{len(kls)}, mean KL {sum(kls) / len(kls):.5f}, "
              f"max {max(kls):.5f}, per prompt {' '.join(f'{k:.4f}' for k in kls)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "compare"])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--base", type=int, default=0)
    a, rest = ap.parse_known_args()
    if a.mode == "run":
        run(a.names[0], dict(kv.split("=", 1) for kv in a.env), [x for x in rest if x != "--"] + a.names[1:], a.base)
    else:
        compare(a.names[0], a.names[1:])


if __name__ == "__main__":
    main()
