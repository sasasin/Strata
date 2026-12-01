#!/usr/bin/env python3
"""Offline draft simulator: replay other drafters on a trace from collect.py (no model, seconds).

The trace holds, per decode window, the MTP's drafts (window[1..]), the verify's argmax (outv), how many drafts were
accepted, and the MTP's runner-up at each depth.  The greedy text G is the concatenation of the committed tokens, so a
drafter's proposal at a window start p is scored by its longest prefix equal to G[p+1..].  Each strategy is scored on the
same window starts (a counterfactual per window: committed tokens = 1 + accepted drafts); the verify cost of a strategy
comes from the window's node count (cost.json from costfit, or --verify-ms / --node-ms).

CPU drafters (no weights):
  ctx   the context's own repeat (prompt + text so far): the longest earlier match of the last >= 2..3 tokens
  ds    a datastore of this PC's past model output (vocab/corpus/*_assistant.txt): the longest suffix (up to 8 tokens)
        seen in the datastore, its most frequent continuation, greedy, k tokens

Usage: sim.py TRACE_DIR [--ds] [--no-pi-ds] [--k 4]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(trace: Path):
    reqs = []
    for line in open(trace):
        f = line.split("|")
        head = f[0].split()
        if head[0] == "P":
            reqs.append({"prompt": [int(x) for x in head[2:]], "win": []})
        elif head[0] == "W" and reqs:
            T, a, sfx, first, tm = (int(x) for x in head[1:6])
            ms = float(head[6]) if len(head) > 6 else None
            if len(f) < 4 or not line.endswith("\n"):
                continue   # a line the engine had not flushed yet
            w = [int(x) for x in f[1].split()]
            o = [int(x) for x in f[2].split()]
            if len(w) != T or len(o) != T:
                continue
            ranks = [[int(y) for y in x.split(",")] for x in f[3].split()]   # per depth: ranks 2, 3, 4
            t2 = [r[0] for r in ranks]
            reqs[-1]["win"].append(dict(T=T, a=a, sfx=sfx, first=first, tm=tm, ms=ms, w=w, o=o, t2=t2, ranks=ranks))
    for r in reqs:   # the greedy text: each window commits w[0..a]; the next window starts at o[a]
        g, starts = [], []
        for x in r["win"]:
            starts.append(len(g))
            g += x["w"][: x["a"] + 1]
        if r["win"]:
            last = r["win"][-1]
            g.append(last["o"][last["a"]])
        r["g"], r["starts"] = g, starts
    return [r for r in reqs if r["win"]]


def match_len(prop, g, p):
    n = 0
    while n < len(prop) and p + 1 + n < len(g) and prop[n] == g[p + 1 + n]:
        n += 1
    return n


class CtxDrafter:
    """The context's own repeat, like spec/suffix_drafter (min match 3, up to 64), plus a 2-token fallback."""

    def __init__(self, min_match=3):
        self.min_match = min_match

    def propose(self, hist, k):
        n = len(hist)
        if n < 4:
            return []
        best_len, best_end = 0, -1
        last = hist[-1]
        for p in range(n - 2, -1, -1):   # newest first
            if hist[p] != last:
                continue
            L = 0
            while L < 64 and p - L >= 0 and hist[p - L] == hist[n - 1 - L]:
                L += 1
            if L > best_len:
                best_len, best_end = L, p
                if L >= 64:
                    break
        if best_len < self.min_match:
            return []
        return hist[best_end + 1: best_end + 1 + k]


class DsDrafter:
    """A datastore of past output: for each suffix length n (nmax down to nmin), the most frequent next token and its
    count, in sorted numpy tables of 64-bit suffix hashes.  Greedy chain of k tokens."""

    M = 0x9E3779B97F4A7C15

    def __init__(self, seqs, nmax=6, nmin=2):
        import numpy as np
        self.nmax, self.nmin = nmax, nmin
        toks = np.concatenate([np.asarray(s + [-1], dtype=np.int64) for s in seqs if s])
        self.tabs = {}
        for n in range(nmin, nmax + 1):
            h = np.zeros(len(toks) - n, dtype=np.uint64)
            ok = np.ones(len(toks) - n, dtype=bool)
            for j in range(n):
                col = toks[j:len(toks) - n + j]
                ok &= col >= 0
                h = (h * np.uint64(self.M)) ^ (col.astype(np.uint64) + np.uint64(0x632BE59BD9B4E019))
            nxt = toks[n:]
            ok &= nxt >= 0
            h, nxt = h[ok], nxt[ok]
            o = np.lexsort((nxt, h))
            h, nxt = h[o], nxt[o]
            brk = np.ones(len(h), dtype=bool)
            brk[1:] = (h[1:] != h[:-1]) | (nxt[1:] != nxt[:-1])
            idx = np.flatnonzero(brk)
            cnt = np.diff(np.append(idx, len(h)))
            kh, kn = h[idx], nxt[idx]
            o = np.lexsort((-cnt, kh))   # per key, the largest count first
            kh, kn, cnt = kh[o], kn[o], cnt[o]
            first = np.ones(len(kh), dtype=bool)
            first[1:] = kh[1:] != kh[:-1]
            tot = np.add.reduceat(cnt, np.flatnonzero(first))
            self.tabs[n] = (kh[first], kn[first].astype(np.int32), cnt[first].astype(np.int32), tot.astype(np.int32))

    def _hash(self, ctx):
        h = 0
        for t in ctx:
            h = ((h * self.M) & 0xFFFFFFFFFFFFFFFF) ^ ((t + 0x632BE59BD9B4E019) & 0xFFFFFFFFFFFFFFFF)
        return h

    def next(self, hist):
        import numpy as np
        for n in range(self.nmax, self.nmin - 1, -1):
            if len(hist) < n:
                continue
            kh, kn, cnt, tot = self.tabs[n]
            h = np.uint64(self._hash(hist[-n:]))
            i = int(np.searchsorted(kh, h))
            if i < len(kh) and kh[i] == h:
                return int(kn[i]), n, int(cnt[i]), int(tot[i])
        return None

    def propose(self, hist, k, min_n=3, min_count=2):
        out, h = [], list(hist[-self.nmax:])
        for _ in range(k):
            r = self.next(h)
            if r is None or r[1] < min_n or r[2] < min_count:
                break
            out.append(r[0])
            h = (h + [r[0]])[-self.nmax:]
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--ds", action="store_true", help="also the datastore drafter (tokenizes the corpora: ~1 min, cached)")
    ap.add_argument("--no-pi-ds", action="store_true", help="leave the Pi logs out of the datastore (they hold earlier answers to the same requests)")
    ap.add_argument("--k", type=int, default=4, help="CPU draft length")
    a = ap.parse_args()
    reqs = load(Path(a.trace_dir) / "trace.txt")
    ctx = CtxDrafter()
    ds = None
    if a.ds:
        cache = HERE / ("ds_nopi.pkl" if a.no_pi_ds else "ds.pkl")
        if cache.exists():
            ds = pickle.loads(cache.read_bytes())
        else:
            sys.path.insert(0, str(HERE.parents[2] / "terminal/tools"))
            import strata_tokenizer as ST
            G = Path.home() / ".local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf"
            tok = ST.Tokenizer.from_gguf(str(G))
            seqs = []
            for f in sorted((HERE.parent / "vocab/corpus").glob("*_assistant.txt")):
                if a.no_pi_ds and f.name.startswith("pi_"):
                    continue
                for piece in f.read_text(encoding="utf-8").split("\x1e"):
                    seqs.append(tok.encode(piece))
            ds = DsDrafter(seqs)
            cache.write_bytes(pickle.dumps(ds))

    S = Counter()      # strategy -> committed tokens summed over windows
    nodes = Counter()  # strategy -> verify nodes (tokens in the window) summed
    nwin = 0
    depth_rej, depth_t2 = Counter(), Counter()
    cpu_first_alt = Counter()
    for r in reqs:
        g, P = r["g"], r["prompt"]
        for x, p in zip(r["win"], r["starts"]):
            if x["first"] or x["sfx"]:
                continue   # the MTP windows only (the first window has no drafts; suffix windows are the existing CPU path)
            mtp = x["w"][1:x["tm"]]
            a_m = match_len(mtp, g, p)
            if a_m != min(x["a"], len(mtp)):
                continue   # the output cap or a stop cut the window short
            nwin += 1
            hist = P + g[: p + 1]
            c = ctx.propose(hist, a.k)
            a_c = match_len(c, g, p)
            d = ds.propose(hist, a.k) if ds else []
            a_d = match_len(d, g, p)
            t2hit = a_m < len(mtp) and a_m < len(x["t2"]) and x["t2"][a_m] == g[p + 1 + a_m] if p + 1 + a_m < len(g) else False
            if a_m < len(mtp):
                depth_rej[a_m] += 1
                depth_t2[a_m] += t2hit
            L = len(mtp)

            def add(name, acc, n):
                S[name] += 1 + acc
                nodes[name] += 1 + n

            add("mtp chain (now)", a_m, L)
            add("mtp + runner-up at depth 0", a_m + (1 if a_m == 0 and t2hit else 0), L + 1)
            add("mtp + runner-up at depths 0-1", a_m + (1 if a_m <= 1 and t2hit else 0), L + 2)
            add("mtp + runner-up at all depths", a_m + (1 if t2hit else 0), L + L)
            rk = x["ranks"][a_m] if a_m < len(mtp) and a_m < len(x["ranks"]) else []
            in_rk = p + 1 + a_m < len(g) and g[p + 1 + a_m] in rk
            add("mtp + ranks 2-4 at all depths", a_m + (1 if in_rk else 0), L + 3 * L)
            add("mtp + ranks 2-4 at depth 0", a_m + (1 if in_rk and a_m == 0 else 0), L + 3)
            # a CPU chain as a second branch from the root (only when it differs from the MTP's first draft)
            alt_c = c if c and c[0] != (mtp[0] if mtp else None) else []
            add("mtp | ctx branch", max(a_m, match_len(alt_c, g, p)), L + len(alt_c))
            # the CPU continues the MTP chain when all of it is accepted (lookup-chain), from ctx then ds
            ext_hist = hist + mtp
            e_c = ctx.propose(ext_hist, a.k) if a_m == L else []
            add("mtp + ctx extension", a_m + (match_len(e_c, g, p + L) if a_m == L else 0), L + len(ctx.propose(ext_hist, a.k)))
            if ds:
                alt_d = d if d and d[0] != (mtp[0] if mtp else None) else []
                add("mtp | ds branch", max(a_m, match_len(alt_d, g, p)), L + len(alt_d))
                alt_cd = alt_c or alt_d
                add("mtp | (ctx or ds) branch", max(a_m, match_len(alt_cd, g, p)), L + len(alt_cd))
                e = ds.propose(ext_hist, a.k)
                add("mtp + ds extension", a_m + (match_len(e, g, p + L) if a_m == L else 0), L + len(e))
                # runner-up at the rejected depth, and the CPU continues that branch (ctx, else ds)
                best = a_m
                if t2hit:
                    bh = hist + mtp[:a_m] + [x["t2"][a_m]]
                    cont = ctx.propose(bh, a.k) or ds.propose(bh, a.k)
                    best = a_m + 1 + match_len(cont, g, p + a_m + 1)
                add("mtp + runner-up(all) + CPU tail", best, L + L + a.k)
                add("oracle: best of mtp, ctx, ds", max(a_m, a_c, a_d), L)
            cpu_first_alt["ctx proposes"] += bool(c)
            cpu_first_alt["ds proposes"] += bool(d)
    print(f"{len(reqs)} requests, {nwin} MTP windows")
    print("rejected at depth / runner-up was right:", {k: f"{depth_t2[k]}/{depth_rej[k]}" for k in sorted(depth_rej)})
    print(dict(cpu_first_alt))
    base = S["mtp chain (now)"] / nwin
    print(f"{'strategy':40s} tok/window   gain   nodes/window")
    for k, v in S.items():
        print(f"{k:40s} {v / nwin:8.3f}  {v / nwin / base - 1:+6.1%}   {nodes[k] / nwin:6.2f}")
    ms = [x["ms"] for r in reqs for x in r["win"] if x["ms"] is not None and not x["first"]]
    by_t = defaultdict(list)
    for r in reqs:
        for x in r["win"]:
            if x["ms"] is not None and not x["first"]:
                by_t[x["T"]].append(x["ms"])
    import statistics as st
    print("verify ms by window width:", {t: (len(v), round(st.median(v), 2)) for t, v in sorted(by_t.items())})


if __name__ == "__main__":
    main()
