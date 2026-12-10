#!/usr/bin/env python3
"""Kernel time by kernel name in a prefill trace (trace_prefill.sh). Prints the busiest queue's span, the sum of kernel
time, and the top kernels with count, total ms, share and mean us.
Usage: pfsum.py run_kernel_trace.csv [TOP]"""
import collections, csv, re, sys

rows = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Queue_Id"], r["Kernel_Name"],
               r.get("Grid_Size_X", ""), r.get("Workgroup_Size_X", ""))
              for r in csv.DictReader(open(sys.argv[1])))
top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
byq = collections.Counter()
for r in rows:
    byq[r[2]] += r[1] - r[0]
for q, ns in byq.most_common():
    ql = [r for r in rows if r[2] == q]
    print(f"queue {q}: {len(ql)} kernels, busy {ns / 1e6:.1f} ms, span {(ql[-1][1] - ql[0][0]) / 1e6:.1f} ms")
tot = sum(byq.values())
agg = collections.defaultdict(lambda: [0, 0])
for r in rows:
    name = re.sub(r"\(.*", "", r[3].replace("(anonymous namespace)", "anon"))[:120]
    agg[name][0] += 1
    agg[name][1] += r[1] - r[0]
print(f"all kernels {tot / 1e6:.1f} ms")
for name, (n, ns) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:top]:
    print(f"{ns / 1e6:9.1f} ms {100 * ns / tot:5.1f}% {n:6d} x {ns / n / 1e3:9.1f} us  {name}")
