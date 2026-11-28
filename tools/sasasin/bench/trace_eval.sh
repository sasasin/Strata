#!/bin/bash
# Per-window GPU cost of a configuration from a kernel trace (much steadier than tok/s across engine starts):
# restart Q38FN with ROCP_TOOL_ATTACH=1 and the given environment, warm up, trace one 256-token answer
# (trace_decode.sh, root tmux session `srv`), and print kernels / kernel time / gaps per verify window.
# Usage: trace_eval.sh LABEL [ENV=VAL ...] [-- launch-args]      results: results/trace_LABEL.txt
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
label=$1; shift
envs=(); largs=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; largs=("$@"); break; fi
  envs+=("$1"); shift
done
OUT=$HERE/results/trace_$label
mkdir -p "$HERE/results"
strata launch --stop --preset Q38FN > /dev/null 2>&1 || true
sleep 10
env ROCP_TOOL_ATTACH=1 "${envs[@]}" timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto "${largs[@]}" > /dev/null 2>&1
python3 -I - <<'EOF'
import json, urllib.request
for n in (64, 256):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": "Write a Python class implementing a lock-free ring buffer."}], "max_tokens": n, "temperature": 0}).encode()
    urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=600).read()
EOF
"$HERE/trace_decode.sh" "$OUT" 8000 > /dev/null
python3 -I - "$OUT/run_kernel_trace.csv" "$label" "${envs[*]} ${largs[*]}" <<'EOF' | tee "$HERE/results/trace_$label.txt"
import csv, sys, collections, re
rows = sorted(((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Queue_Id"], r["Kernel_Name"]) for r in csv.DictReader(open(sys.argv[1]))))
# the decode windows: from the first to the last verify-layer kernel of the 256-token answer (prompt kernels excluded)
q = collections.Counter(r[2] for r in rows)
main = q.most_common(1)[0][0]
ql = [r for r in rows if r[2] == main]
per = collections.Counter()
busy = gaps = 0.0
prev = None
for r in ql:
    per[re.sub(r"\(.*", "", r[3].replace("(anonymous namespace)::", "").replace("strata::kernels::", ""))] += 1
    busy += (r[1] - r[0]) / 1e3
    if prev is not None:
        g = (r[0] - prev) / 1e3
        if g < 200: gaps += g
    prev = r[1]
# windows: the combine runs once per layer and window group; 48 layers
comb = sum(v for k, v in per.items() if k.startswith("combine") or "moe_combine" in k)
W = comb / 48 if comb else float("nan")
print(f"{sys.argv[2]}: {sys.argv[3].strip()}")
print(f"  windows ~{W:.0f}, kernels/window {len(ql)/W:.0f}, kernel us/window {busy/W:.0f}, gap us/window {gaps/W:.0f}, total {(busy+gaps)/W:.0f} us")
for k, v in per.most_common(12):
    print(f"    {v/W:6.1f}/win  {k[:90]}")
EOF
