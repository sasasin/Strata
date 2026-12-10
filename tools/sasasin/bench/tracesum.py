"""Per-token GPU cost of traced decodes (trace_decode.sh dirs).  The profiler adds about 1.7 us to every dispatch, so the
gaps it shows are not the real ones; compare the kernel count and the compute-kernel time (the spin waits on the host -
wait_*, the fused-wait row copy - excluded: they last as long as the host takes, which varies with the misses).
Usage: tracesum.py DIR... [--tokens 256] [--gap-us 2.0]  (the estimate: compute + waits + count x real gap)"""
import csv, sys, collections
args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = dict(zip(sys.argv[1::2], sys.argv[2::2]))
tokens = int(opt.get("--tokens", 256)); real_gap = float(opt.get("--gap-us", 2.0))
WAIT = ("wait_", "copy_rows_from_mapped", "copy_or_zero_from_mapped")
print(f"{'config':24s} {'kern/tok':>8s} {'compute':>9s} {'waits':>8s} {'est. real':>10s}  (us per token)")
for d in args:
    rows = sorted(((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Queue_Id"], r["Kernel_Name"]) for r in csv.DictReader(open(d + "/run_kernel_trace.csv"))))
    q = collections.Counter(r[2] for r in rows).most_common(1)[0][0]
    ql = [r for r in rows if r[2] == q]
    comp = sum(r[1] - r[0] for r in ql if not any(w in r[3] for w in WAIT)) / 1e3 / tokens
    wait = sum(r[1] - r[0] for r in ql if any(w in r[3] for w in WAIT)) / 1e3 / tokens
    n = len(ql) / tokens
    print(f"{d.rstrip('/').split('/')[-1].replace('trace_',''):24s} {n:8.1f} {comp:9.1f} {wait:8.1f} {comp + wait + n * real_gap:10.1f}")
