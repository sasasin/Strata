#!/bin/bash
# the original (what `strata update` installed: engine 0.1.73, Control 0.1.75.0) against the daily branch's HEAD
# (engine HEAD, Control 0.1.75.1 with the branch's control files), once each, the Q38FN preset (opt-in set on):
# decode and the empty-conversation 18K, the 18K on 128K (163K / 181K / 199K), launch to the first answer.
# The GPU expert cache is fixed (8700) and the conversation spill is off, as in queue_rebase1.sh.
# usage: queue_vsorig1.sh TAG HEAD_VERSION (the part before -linux-x86_64-hip-local)
cd "$(dirname "$0")"
TAG=$1 HEAD=$2
C=$HOME/.local/share/strata/components/control
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
control() { printf '{"version": "%s", "folder": "%s", "sha256": "%s"}' "$1" "$1" \
  "$(python3 -c "import json;print(json.load(open('$C/active.json'))['sha256'])")" > "$C/active.json.new" && mv "$C/active.json.new" "$C/active.json"; }
use() { strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 8   # `use` is refused while a model runs
  strata components use "$1" > /dev/null 2>&1 || echo "FAILED use $1"; }
side() { case $1 in orig*) control 0.1.75.0; use 0.1.73 ;; *) control 0.1.75.1; use "$HEAD-linux-x86_64-hip-local" ;; esac; }
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc','pf_tps')})" || echo "FAILED $1"; }
for t in orig head; do
  side $t
  python3 -I bench.py ${TAG}_e_$t --prefill 6 --greedy $L > /dev/null; show ${TAG}_e_$t
  python3 -I bench.py ${TAG}_c_$t --no-decode --prefill 3 --base 128 $L > /dev/null; show ${TAG}_c_$t
done
for t in orig1 head1 head2 orig2; do
  side $t
  python3 -I startup.py ${TAG}_s_$t -- --drafting auto > /dev/null 2>&1
  python3 -c "import json;d=json.load(open('results/startup/${TAG}_s_$t.json'));print('${TAG}_s_$t', d['first_completion_s'])"
done
# back to the daily setup: Control 0.1.75.1, the HEAD engine, the everyday preset
side head
timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto > /dev/null 2>&1; echo "daily server: exit $?"
echo QUEUE_VSORIG1 "$TAG" DONE
