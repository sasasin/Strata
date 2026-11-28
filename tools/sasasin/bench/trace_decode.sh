#!/bin/bash
# Kernel trace of a running Q38FN engine while it decodes one 256-token answer (no profile stamps: the real timeline).
# rocprofv3 --pid needs ptrace rights: it runs in the root tmux session `srv` (tmux new -s srv; sudo -s).
# Usage: trace_decode.sh OUTDIR [MSEC]   then: ktrace.py OUTDIR/run_kernel_trace.csv
set -eu
OUT=$(readlink -f "$1"); MS=${2:-7000}
HERE=$(cd "$(dirname "$0")" && pwd)
PID=$(pgrep -f 'components/engine/.*/strata --serve' | head -1)
[ -n "$PID" ] || { echo "no engine running" >&2; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT"
tok=trace_done_$$
tmux send-keys -t srv "/opt/rocm/bin/rocprofv3 --pid $PID --attach-children=false --attach-duration-msec $MS --kernel-trace -f csv -d $OUT -o run > $OUT/rocprof.log 2>&1; chmod -R a+rX $OUT; echo $tok" Enter
sleep 3   # attach
python3 -I - <<'EOF'
import json, urllib.request
body = json.dumps({"model": "x", "messages": [{"role": "user", "content": "Explain in technical detail how a modern out-of-order CPU handles a branch misprediction, from the fetch stage to the retirement of the mispredicted instructions."}], "max_tokens": 256, "temperature": 0}).encode()
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=600).read()
EOF
for _ in $(seq 240); do tmux capture-pane -pt srv -S -5 | grep -q "^$tok" && break; sleep 1; done
ls "$OUT"
