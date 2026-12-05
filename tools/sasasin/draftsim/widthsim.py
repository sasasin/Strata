#!/usr/bin/env python3
"""Window-width rules on a draft trace (collect.py with --set spec=6 --set suffix-draft=0, so every window drafted 5).

A rule decides, draft by draft, whether the window takes one more draft (and whether the MTP runs one more step).  The
committed tokens of a window of width W are 1 + min(accepted, W - 1), the accepted count of the full chain from the
greedy text.  The time of a window comes from fixed-width runs on this PC (vocab_ab.py width1, 2026-12-02):

    verify ms     T=3 18.75, 4 20.98, 5 22.87, 6 24.96, 8 30.84  (about +2.0 ms a row: each token brings its own experts)
    draft ms      0.4 + 0.75 a step (2 steps 1.90, 3 2.65, 4 3.40, 5 4.15, 7 5.59)
    the rest      about 1.0 ms a window

The MTP step that drafted the first draft the rule refuses has been paid for (its probability decides), so a rule that
stops after k drafts costs k + 1 steps (k when the chain ran to its end).

Rules: fixed width; per-draft threshold (the draft's own probability, as --spec-min-p); cumulative threshold (the product
of the probabilities, the chance the whole prefix survives); and the CPU's agreement (ctx: the context's own repeat
proposes the same token) as a second signal.

Usage: widthsim.py TRACE_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim import CtxDrafter, match_len  # noqa: E402

VERIFY = {1: 14.5, 2: 16.6, 3: 18.75, 4: 20.98, 5: 22.87, 6: 24.96, 7: 27.9, 8: 30.84}
REST = 1.0


def draft_ms(steps: int) -> float:
    return 0.0 if steps <= 0 else 0.4 + 0.75 * steps


def load(trace: Path):
    reqs = []
    for line in open(trace):
        f = line.rstrip("\n").split("|")
        head = f[0].split()
        if head[0] == "P":
            reqs.append({"prompt": [int(x) for x in head[2:]], "win": []})
        elif head[0] == "W" and reqs and line.endswith("\n") and len(f) >= 5:
            T, a, sfx, first, tm = (int(x) for x in head[1:6])
            w = [int(x) for x in f[1].split()]
            o = [int(x) for x in f[2].split()]
            pr = [float(x) for x in f[4].split()]
            if len(w) != T or len(o) != T:
                continue
            reqs[-1]["win"].append(dict(T=T, a=a, sfx=sfx, first=first, tm=tm, w=w, o=o, pr=pr))
    for r in reqs:
        g, starts = [], []
        for x in r["win"]:
            starts.append(len(g))
            g += x["w"][: x["a"] + 1]
        if r["win"]:
            last = r["win"][-1]
            g.append(last["o"][last["a"]])
        r["g"], r["starts"] = g, starts
    return [r for r in reqs if r["win"]]


def main() -> None:
    reqs = load(Path(sys.argv[1]) / "trace.txt")
    ctx = CtxDrafter()
    rows = []   # per MTP window: (accepted of the full chain, the probabilities, CPU agreement per depth)
    for r in reqs:
        g, P = r["g"], r["prompt"]
        for x, p in zip(r["win"], r["starts"]):
            if x["first"] or x["sfx"]:
                continue
            mtp = x["w"][1:x["tm"]]
            a = match_len(mtp, g, p)
            if a != min(x["a"], len(mtp)) or len(x["pr"]) < len(mtp):
                continue
            hist = P + g[: p + 1]
            agree = []
            for j in range(len(mtp)):
                c = ctx.propose(hist + mtp[:j], 1)
                agree.append(bool(c) and c[0] == mtp[j])
            rows.append((a, x["pr"][: len(mtp)], agree, len(mtp)))
    D = max(r[3] for r in rows)
    print(f"{len(rows)} MTP windows, {D} drafts each")
    # calibration: the chance draft j is right given its prefix was, by its probability
    import collections
    cal = collections.defaultdict(lambda: [0, 0])
    for a, pr, ag, n in rows:
        for j in range(n):
            if a < j:
                break
            b = min(9, int(pr[j] * 10))
            cal[b][0] += 1
            cal[b][1] += a > j
    print("draft probability -> accepted (given the prefix was):",
          {f"{b / 10:.1f}": f"{v[1] / v[0]:.2f} ({v[0]})" for b, v in sorted(cal.items())})

    def score(rule):
        tok = ms = 0.0
        for a, pr, ag, n in rows:
            k = 0
            while k < n and rule(k, pr, ag):
                k += 1
            steps = min(n, k + 1)
            tok += 1 + min(a, k)
            ms += VERIFY[k + 1] + draft_ms(steps) + REST
        return tok / len(rows), ms / len(rows), tok / ms * 1000

    res = []
    for W in range(2, D + 2):
        res.append((f"fixed width {W}", *score(lambda k, pr, ag, W=W: k < W - 1)))
    for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        res.append((f"per-draft p >= {th}", *score(lambda k, pr, ag, th=th: pr[k] >= th)))
    import math
    for th in (0.1, 0.2, 0.3, 0.4, 0.5):
        res.append((f"cumulative p >= {th}", *score(lambda k, pr, ag, th=th: math.prod(pr[: k + 1]) >= th)))
    for th in (0.2, 0.3, 0.4):
        res.append((f"cumulative p >= {th} or CPU agrees", *score(lambda k, pr, ag, th=th: math.prod(pr[: k + 1]) >= th or ag[k])))
        res.append((f"cumulative p >= {th}, first draft always", *score(lambda k, pr, ag, th=th: k == 0 or math.prod(pr[: k + 1]) >= th)))
    for cap in (3, 4, 5):
        for th in (0.2, 0.3, 0.4):
            res.append((f"cumulative p >= {th}, at most width {cap}", *score(lambda k, pr, ag, th=th, cap=cap: k < cap - 1 and math.prod(pr[: k + 1]) >= th)))
    base = [r for r in res if r[0] == "fixed width 4"][0][3]
    print(f"{'rule':42s} tok/win  ms/win  tok/s   vs width 4")
    for name, t, m, s in res:
        print(f"{name:42s} {t:6.3f}  {m:6.2f}  {s:6.1f}  {s / base - 1:+6.1%}")


if __name__ == "__main__":
    main()
