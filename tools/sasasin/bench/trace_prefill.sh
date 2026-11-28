#!/bin/bash
# Kernel trace of a running Q38FN engine while it reads one 18K-token prompt (prompt_18k.txt with a random prefix).
# The engine must have been started with ROCP_TOOL_ATTACH=1. rocprofv3 --pid runs in the root tmux session `srv`.
# Usage: trace_prefill.sh OUTDIR [MSEC]   then: pfsum.py OUTDIR/run_kernel_trace.csv
set -eu
OUT=$(readlink -f "$1"); MS=${2:-15000}
HERE=$(cd "$(dirname "$0")" && pwd)
PID=$(pgrep -x strata-host | head -1)
[ -n "$PID" ] || PID=$(pgrep -f 'components/engine/.*/strata --serve' | head -1)
[ -n "$PID" ] || { echo "no engine running" >&2; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT"
tok=trace_done_$$
tmux send-keys -t srv "/opt/rocm/bin/rocprofv3 --pid $PID --attach-children=false --attach-duration-msec $MS --kernel-trace -f csv -d $OUT -o run > $OUT/rocprof.log 2>&1; chmod -R a+rX $OUT; echo $tok" Enter
sleep 3   # attach
python3 -I - "$HERE/prompt_18k.txt" <<'EOF'
import json, random, string, sys, urllib.request
text = "".join(random.choices(string.ascii_lowercase, k=24)) + " " + open(sys.argv[1]).read()
body = json.dumps({"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0}).encode()
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=600).read()
EOF
for _ in $(seq 300); do tmux capture-pane -pt srv -S -5 | grep -q "^$tok" && break; sleep 1; done
ls "$OUT"
