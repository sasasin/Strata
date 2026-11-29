#!/bin/bash
# Kernel trace of one 18K agent turn on top of a cached long context (bench.py --base's conversation): a warm-up turn
# reads the context, then rocprofv3 attaches (root tmux session `srv`) for the next turn only.
# The engine must have been started with ROCP_TOOL_ATTACH=1.  Usage: trace_ctx.sh OUTDIR BASE_K [MSEC]
set -eu
OUT=$(readlink -f "$1"); K=$2; MS=${3:-20000}
HERE=$(cd "$(dirname "$0")" && pwd)
PID=$(pgrep -x strata-host | head -1)
[ -n "$PID" ] || { echo "no engine running" >&2; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT"
python3 -I - "$HERE" "$K" "$OUT/conv.json" <<'PY'
import json, random, string, sys
sys.path.insert(0, sys.argv[1]); import bench
h = bench.long_context(int(sys.argv[2]))
base = open(sys.argv[1] + "/prompt_18k.txt").read()
h.append({"role": "user", "content": "".join(random.choices(string.ascii_lowercase, k=24)) + " " + base})
bench.ask(h, 1)
h += [{"role": "assistant", "content": "Done. Next?"}, {"role": "user", "content": "".join(random.choices(string.ascii_lowercase, k=24)) + " " + base}]
json.dump(h, open(sys.argv[3], "w"))
PY
tok=trace_done_$$
tmux send-keys -t srv "/opt/rocm/bin/rocprofv3 --pid $PID --attach-children=false --attach-duration-msec $MS --kernel-trace -f csv -d $OUT -o run > $OUT/rocprof.log 2>&1; chmod -R a+rX $OUT; echo $tok" Enter
sleep 3
python3 -I - "$HERE" "$OUT/conv.json" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1]); import bench
bench.ask(json.load(open(sys.argv[2])), 1)
PY
for _ in $(seq 300); do tmux capture-pane -pt srv -S -5 | grep -q "^$tok" && break; sleep 1; done
ls "$OUT"
