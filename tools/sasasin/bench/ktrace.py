#!/usr/bin/env python3
"""Summarize a rocprofv3 --kernel-trace CSV of a decoding engine.

Usage: ktrace.py <..._kernel_trace.csv> [--top 40] [--from-ns T0 --to-ns T1]

Prints, over the busiest stretch of back-to-back kernels (the decode windows):
* the wall span, the summed kernel time (busy) and the idle time between kernels, per queue and overall;
* the gap distribution between consecutive kernels on the same queue (the launch / dependency cost of a node);
* the kernels by total time: count, total ms, mean us, share of busy.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--from-ns", type=int, default=0)
    ap.add_argument("--to-ns", type=int, default=0)
    ap.add_argument("--min-dur-us", type=float, default=0.0)
    a = ap.parse_args()
    rows = []
    with open(a.csv, newline="") as f:
        for r in csv.DictReader(f):
            s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            if a.from_ns and s < a.from_ns:
                continue
            if a.to_ns and e > a.to_ns:
                continue
            q = r.get("Queue_Id") or r.get("Stream_Id") or "0"
            name = r.get("Kernel_Name") or r.get("Kernel_Name_Short") or "?"
            rows.append((s, e, q, name))
    rows.sort()
    if not rows:
        print("no kernels")
        return
    span = (rows[-1][1] - rows[0][0]) / 1e6
    busy_union = 0
    cur_s, cur_e = rows[0][0], rows[0][1]
    for s, e, _, _ in rows[1:]:
        if s > cur_e:
            busy_union += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy_union += cur_e - cur_s
    total = sum(e - s for s, e, _, _ in rows)
    print(f"kernels {len(rows)}  span {span:.1f} ms  GPU busy (union) {busy_union / 1e6:.1f} ms ({100 * busy_union / 1e6 / span:.1f}%)  "
          f"summed kernel time {total / 1e6:.1f} ms")
    byq = defaultdict(list)
    for s, e, q, n in rows:
        byq[q].append((s, e))
    for q, lst in sorted(byq.items(), key=lambda x: -len(x[1])):
        gaps = [max(0, lst[i + 1][0] - lst[i][1]) / 1e3 for i in range(len(lst) - 1)]
        small = [g for g in gaps if g < 200]
        if not gaps:
            continue
        print(f"queue {q}: {len(lst)} kernels, busy {sum(e - s for s, e in lst) / 1e6:.1f} ms, gaps<200us: n={len(small)} "
              f"sum {sum(small) / 1e3:.1f} ms median {statistics.median(small) if small else 0:.2f} us "
              f"p90 {sorted(small)[int(0.9 * len(small))] if small else 0:.2f} us")
    agg = defaultdict(lambda: [0, 0])
    for s, e, _, n in rows:
        agg[n][0] += 1
        agg[n][1] += e - s
    print(f"\n{'count':>7} {'total ms':>9} {'mean us':>8} {'share':>6}  kernel")
    for n, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[: a.top]:
        print(f"{c:7d} {t / 1e6:9.2f} {t / c / 1e3:8.2f} {100 * t / total:5.1f}%  {n[:150]}")


if __name__ == "__main__":
    main()
