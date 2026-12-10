#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Where the MTP's drafts miss, and how sure the verifier was there (step 1 of the MTP acceptance study).

Joins a draft trace (collect.py) with the verifier's top-64 on the same text (target_probs.py) and prints:
  1. acceptance by depth, by request kind and by the truth's token class
  2. the misses by the verifier's own top-1 probability: where it was sure, a better drafter has something to learn;
     where it was split, the text itself is hard to predict
  3. what share of the misses the draft vocabulary cannot reach
  4. tokens a window (width 3) if the drafter reached given hit rates in the bins of 2

A "tested" draft is one whose earlier drafts in the window were right (depth <= accepted + 1).

    uv run tools/sasasin/draftsim/miss.py TRACE TARGET.tsv [--tokenizer DIR] [--vocab FILE ...]

Request kinds are collect.py's order: pi-first (1..20), pi-long (the next ones with a prompt over 4,000 tokens), fixed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim  # noqa: E402

D = Path.home() / ".local" / "share" / "strata" / "Strata-data"
BINS = [0.0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001]


def byte_decoder() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def classes(tok_dir: Path) -> dict[int, str]:
    dec, out = byte_decoder(), {}
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    for t, i in vocab.items():
        if all(c in dec for c in t):
            s = bytes(dec[c] for c in t).decode("utf-8", "replace")
        else:
            s = t
        b = s.strip()
        if t.startswith("<|") or t.startswith("<think") or t.startswith("</think"):
            k = "special"
        elif not b:
            k = "space/newline"
        elif any(ord(c) > 0x2E7F for c in b) or "�" in b:
            k = "japanese/cjk"
        elif b.isdigit():
            k = "digit"
        elif b[0].isalpha() and s[0] == " ":
            k = "word start"
        elif b[0].isalpha():
            k = "word inside / no space"
        else:
            k = "punctuation/symbol"
        out[i] = k
    return out


def kind(i: int, prompt: int) -> str:
    return "pi-long" if prompt > 4000 else "pi-first" if i <= 20 else "fixed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--tokenizer", type=Path, default=D / "packs" / "unsloth-ud-iq2_xs" / "tokenizer")
    ap.add_argument("--vocab", type=Path, action="append", default=[])
    a = ap.parse_args()
    reqs = sim.load(a.trace)
    # the probabilities column (sim.load does not keep it): the W lines of the kept requests, in order
    raw = []
    for line in open(a.trace):
        if line.startswith("P"):
            raw.append([])
        elif line.startswith("W") and raw:
            f = line.rstrip("\n").split("|")
            if len(f) >= 4 and line.endswith("\n"):
                T = int(f[0].split()[1])
                if len(f[1].split()) == T and len(f[2].split()) == T:
                    raw[-1].append([float(x) for x in f[4].split()] if len(f) > 4 else [])
    raw = [x for x in raw if x]
    if len(raw) != len(reqs) or any(len(x) != len(r["win"]) for x, r in zip(raw, reqs)):
        sys.exit("the probabilities column does not line up with the windows")
    cls = classes(a.tokenizer)
    meta = {m["name"]: m for m in json.loads(a.target.with_suffix(".meta.json").read_text())}
    seg = {s["name"]: s for s in json.loads(Path(str(a.target) + ".seg.json").read_text())["segments"]}
    rows_all = open(a.target).read().splitlines()
    recs = []
    agree = [0, 0]
    for i, r in enumerate(reqs):
        s = seg.get(f"r{i}")
        if s is None:
            continue
        P = len(r["prompt"])
        assert meta[f"r{i}"]["prompt"] == P
        T1 = {}
        for x in rows_all[s["first_line"]:s["end_line"]]:
            f = x.split("\t")
            pos = int(f[0])
            if pos >= P - 1:
                T1[pos] = f
        k = kind(i, P)
        for w, st, pr in zip(r["win"], r["starts"], raw[i]):
            for d in range(1, min(w["T"], w["a"] + 2)):
                if st + d >= len(r["g"]) or w["sfx"]:
                    continue
                truth = r["g"][st + d]
                row = T1.get(P + st + d - 1)
                if row is None or int(row[1]) != truth:
                    continue
                top = [(int(t), float(v)) for t, v in (c.split(":") for c in row[8:])]
                am, p1 = top[0][0], float(np.exp(top[0][1]))
                p2 = float(np.exp(top[1][1]))
                agree[0] += am == truth
                agree[1] += 1
                drafted = w["w"][d]
                pd = next((float(np.exp(v)) for t, v in top if t == drafted), 0.0)
                rk = w["ranks"][d - 1] if d - 1 < len(w["ranks"]) else []
                recs.append(dict(kind=k, d=d, hit=d <= w["a"], truth=truth, drafted=drafted, p1=p1, gap=p1 - p2, pd=pd,
                                 q=pr[d - 1] if d - 1 < len(pr) else float("nan"),
                                 mrank=(2 + rk.index(truth)) if truth in rk else 9, req=i))
    n, miss = len(recs), [r for r in recs if not r["hit"]]
    print(f"tested drafts {n}, misses {len(miss)} ({len(miss) / n:.3f}); the verifier's argmax on the re-read text is the "
          f"committed token in {agree[0] / agree[1]:.3f}")

    def table(title, key, order=None):
        g = defaultdict(list)
        for r in recs:
            g[key(r)].append(r)
        print(f"\n{title}\n{'':26s} {'tested':>7s} {'share':>6s} {'hit':>6s} {'of misses':>10s} {'mean verify p1':>15s}")
        for k in order or sorted(g, key=lambda x: -len(g[x])):
            v = g.get(k, [])
            if v:
                m = sum(not r["hit"] for r in v)
                print(f"{str(k):26s} {len(v):7d} {len(v) / n:6.3f} {1 - m / len(v):6.3f} {m / len(miss):10.3f} {np.mean([r['p1'] for r in v]):15.3f}")
    table("by depth", lambda r: r["d"], sorted({r["d"] for r in recs}))
    table("by request kind", lambda r: r["kind"])
    table("by the truth's token class", lambda r: cls.get(r["truth"], "?"))
    b = lambda p: next(j for j in range(len(BINS) - 1) if p < BINS[j + 1])   # noqa: E731
    name = lambda j: f"verify p1 {BINS[j]:.2f}-{min(BINS[j + 1], 1):.2f}"    # noqa: E731
    table("by the verifier's top-1 probability", lambda r: name(b(r["p1"])), [name(j) for j in range(len(BINS) - 1)])
    print("\nthe drafted (wrong) token in the verifier's view, at the misses")
    for lo, hi in ((0, 1e-9), (1e-9, 0.05), (0.05, 0.2), (0.2, 0.4), (0.4, 1.1)):
        c = sum(lo <= r["pd"] < hi for r in miss)
        print(f"  verify p(drafted) {lo:.2f}-{hi:.2f}: {c / len(miss):.3f}")
    near = sum(r["p1"] - r["pd"] < 0.1 for r in miss)
    print(f"  verify p1 - p(drafted) < 0.1 (a near tie): {near / len(miss):.3f}")
    print("  the truth's rank in the MTP: " + ", ".join(f"{k if k < 9 else '5+'}: {sum(r['mrank'] == k for r in miss) / len(miss):.3f}" for k in (2, 3, 4, 9)))
    drafts = {r["drafted"] for r in recs}
    for f in a.vocab:
        v = set(np.fromfile(f, dtype=np.int32).tolist())
        out = sum(r["truth"] not in v for r in miss)
        print(f"\nvocabulary {f.name}: {len(v)} tokens; drafted tokens outside it {len(drafts - v)} (0 = this vocabulary may be the "
              f"trace's); misses whose truth is outside it {out / len(miss):.3f}")
    # tokens a window at width 3 (two drafts)
    h = {d: [r for r in recs if r["d"] == d] for d in (1, 2)}

    def toks(rate):
        p = [np.mean([rate(r) for r in h[d]]) for d in (1, 2)]
        return 1 + p[0] + p[0] * p[1], p
    base, pb = toks(lambda r: float(r["hit"]))
    print(f"\nwidth 3: {base:.3f} tokens a window now (hit {pb[0]:.3f}, {pb[1]:.3f})")
    for label, cut in (("verify p1 >= 0.99", 0.99), (">= 0.9", 0.9), (">= 0.7", 0.7), (">= 0.5", 0.5)):
        for frac in (0.25, 0.5, 1.0):
            t, p = toks(lambda r: 1.0 if r["hit"] else (frac if r["p1"] >= cut else 0.0))
            print(f"  {int(100 * frac):3d}% of the misses with {label:18s} fixed: hit {p[0]:.3f}, {p[1]:.3f} -> {t:.3f} tokens ({100 * (t / base - 1):+.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
