#!/bin/bash
# The four numbers of PR #1 (sasasin/Strata) for the engine and control in use, in about 20 minutes (an hour at most):
# launch to the first answer, the empty-conversation 18K prefill, the 18K on 128K (163K / 181K / 199K), decode.
# Measured on 2026-12-08: about 15-20 minutes.
# Run it after the branch workflow of README.md (rebase, ADD=1 build_engine.sh, parity.sh, control re-applied): it
# measures whatever `strata components` and control/active.json select, with the Q38FN preset (opt-in set on) and the
# same flags as queue_vsorig1.sh (GPU expert cache 8700, no conversation spill).  Fewer repeats than the PR's runs:
#   startup 4 launches, decode + empty 18K 4 launches (bench.py: 9 decode requests and 6 prefill requests a launch),
#   18K on 128K 3 launches (3 requests a launch).  Decode moves about 10% from one launch to the next.
# Each number is the median over launches of bench.py's per-launch median; the min..max of launches is shown beside it.
# At the end the everyday server (Q38FN, --drafting auto) is started again.
# usage: quick1.sh TAG        results: results/quick/TAG.md (the table), results/TAG_*.json, results/startup/TAG_*.json
cd "$(dirname "$0")" || exit 1
TAG=${1:?usage: quick1.sh TAG}
C=$HOME/.local/share/strata/components/control
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
mkdir -p results/quick
T0=$(date +%s)
stamp() { echo "[$(( ($(date +%s) - T0) / 60 )) min] $*"; }
ELOG=$HOME/.local/state/strata/launch/q38fn.engine.log
# a measurement that does not finish in its time (bench.py waits up to 30 min a request) or an engine that crashed
# (a GPU memory fault restarts it until the server gives up) ends the run here, with the engine log's last lines
fail() { echo "FAILED $1"; grep -aE "MEMORY_FAULT|faulting addr|no progress for|stopped [0-9]+ times" "$ELOG" | tail -3 | cut -c1-300
  strata launch --stop --preset Q38FN > /dev/null 2>&1; stamp "QUICK1 $TAG STOPPED"; exit 1; }
crashed() { [ "$(grep -ac "HSA_STATUS_ERROR\|GPU HANG ANALYSIS" "$ELOG")" != "$CRASH0" ]; }

# before: the control's bytecode (Claude Code's shell sets PYTHONDONTWRITEBYTECODE=1, and a control from `strata update`
# ships none: every launch would compile it, ~1 s), and what else holds RAM (Firefox and swap slowed the start before)
CV=$(python3 -c "import json;print(json.load(open('$C/active.json'))['folder'])")
env -u PYTHONDONTWRITEBYTECODE "$C/$CV/python/bin/python3" -m compileall -q -j 8 "$C/$CV" > /dev/null
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 8
{
  echo "control $CV, $(strata --version)"
  strata components engines 2>/dev/null | grep "in use"
  echo "branch $(git -C ../../.. rev-parse --abbrev-ref HEAD) $(git -C ../../.. rev-parse --short HEAD)"
  grep -E "MemAvailable|SwapTotal|SwapFree" /proc/meminfo | tr -s ' ' | paste -sd' '
  echo "largest other processes (RSS MiB):"
  ps -eo rss=,comm= --sort=-rss | head -5 | awk '{printf "  %6d %s\n", $1/1024, $2}'
} | tee results/quick/$TAG.env
CRASH0=$(grep -ac "HSA_STATUS_ERROR\|GPU HANG ANALYSIS" "$ELOG")
# first, one question: a build that answers wrongly (the 2026-12-08 rebase gave two: a GPU memory fault on the first
# long prompt, and every answer an echo of the prompt) stops here instead of producing numbers
stamp "answer check"
timeout 900 strata launch --preset Q38FN --no-tui --drafting auto > /dev/null 2>&1 || fail "launch for the answer check"
curl -s -m 300 http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"x","messages":[{"role":"user","content":"Write a Python function that reverses a string."}],"max_tokens":300,"temperature":0}' \
  | python3 -c "
import json, sys
d = json.load(sys.stdin); m = d['choices'][0]['message']; n = d['usage']['completion_tokens']
ok = n >= 20 and 'def ' in (m.get('content') or '') + (m.get('reasoning_content') or '') and '<|im_start|>' not in (m.get('reasoning_content') or '')
print('  answer:', n, 'tokens,', repr((m.get('content') or '')[:80]))
sys.exit(0 if ok else 1)" && ! crashed || fail "answer check"
stamp "startup x4"
for i in 1 2 3 4; do
  timeout 600 python3 -I startup.py ${TAG}_s$i -- --drafting auto > /dev/null 2>&1 || fail ${TAG}_s$i
  python3 -c "import json;d=json.load(open('results/startup/${TAG}_s$i.json'));print('  ${TAG}_s$i', d['first_completion_s'])" || echo "FAILED ${TAG}_s$i"
done
stamp "decode + empty 18K x4"
for i in 1 2 3 4; do
  timeout 900 python3 -I bench.py ${TAG}_e$i --prefill 6 $L > /dev/null && ! crashed || fail ${TAG}_e$i
  python3 -c "import json;d=json.load(open('results/${TAG}_e$i.json'));print('  ${TAG}_e$i', {k:d.get(k) for k in ('chunk','dec_tps','dec_ms_win','pf_tps')})"
done
stamp "18K on 128K x3"
for i in 1 2 3; do
  timeout 900 python3 -I bench.py ${TAG}_c$i --no-decode --prefill 3 --base 128 $L > /dev/null && ! crashed || fail ${TAG}_c$i
  python3 -c "import json;d=json.load(open('results/${TAG}_c$i.json'));print('  ${TAG}_c$i', [(r['ctx'], r['tps']) for r in d['prefill']])"
done
stamp "summary"
python3 -I quick_summary.py "$TAG" | tee results/quick/$TAG.md
# back to the everyday server
timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto > /dev/null 2>&1; echo "daily server: $(strata launch --status 2>&1 | head -1)"
stamp "QUICK1 $TAG DONE"
