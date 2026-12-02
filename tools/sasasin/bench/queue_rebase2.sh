#!/bin/bash
# queue_rebase1.sh's decode once more: 4 starts of each engine (o n n o o n n o), fixed-width windows
# (STRATA_SASASIN_MTP_CUM=0), no prefill; then the daily server on the new engine
# usage: queue_rebase2.sh TAG OLD_VERSION NEW_VERSION
cd "$(dirname "$0")"
TAG=$1 OLD=$2 NEW=$3
use() { strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 8
  strata components use "$1-linux-x86_64-hip-local" > /dev/null 2>&1 || echo "FAILED use $1"; }
for t in old1 new1 new2 old2 old3 new3 new4 old4; do
  case $t in old*) use "$OLD" ;; *) use "$NEW" ;; esac
  python3 -I bench.py ${TAG}_$t --prefill 0 -- --set expert-cache=8700 --set conversation-spill-mib=0 --set STRATA_SASASIN_MTP_CUM=0 > /dev/null
  python3 -c "
import json; d=json.load(open('results/${TAG}_$t.json'))
print('$t', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc')})" || echo "FAILED $t"
done
use "$NEW"
timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto > /dev/null 2>&1; echo "daily server: exit $?"
echo QUEUE_REBASE2 "$TAG" DONE
