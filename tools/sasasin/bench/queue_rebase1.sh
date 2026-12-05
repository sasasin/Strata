#!/bin/bash
# after a rebase onto a new main: the old and the new engine alternately (old new new old), the everyday Q38FN settings,
# the GPU expert cache fixed (11015 slots): decode, the empty-conversation 18K, the 18K on 128K, free VRAM; then the
# decode-window KL (kl_decode.py) of the new engine against the old one with STRATA_SASASIN_OPTIN=0.
# Last: the daily server on the new engine (the everyday preset, nothing overridden).
# usage: queue_rebase1.sh TAG OLD_VERSION NEW_VERSION (the part before -linux-x86_64-hip-local)
cd "$(dirname "$0")"
TAG=$1 OLD=$2 NEW=$3
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
use() { strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 8   # `use` is refused while a model runs
  strata components use "$1-linux-x86_64-hip-local" > /dev/null 2>&1 || echo "FAILED use $1"; }
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc','pf_tps')})" || echo "FAILED $1"; }
for t in old1 new1 new2 old2; do
  case $t in old*) use "$OLD" ;; *) use "$NEW" ;; esac
  S=""; [ $t = new1 ] && S="--starts 2"   # a new build's first start can come up in the slow prefill state
  python3 -I bench.py ${TAG}_e_$t $S --prefill 6 --greedy $L > /dev/null; show ${TAG}_e_$t
  python3 -I bench.py ${TAG}_c_$t --no-decode --prefill 3 --base 128 $L > /dev/null; show ${TAG}_c_$t
done
use "$NEW"
uv run -q kl_decode.py run ${TAG}_old --engine "$OLD" 2>&1 | tail -2
uv run -q kl_decode.py run ${TAG}_new --engine "$NEW" 2>&1 | tail -2
uv run -q kl_decode.py compare ${TAG}_old ${TAG}_new
use "$NEW"
timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto > /dev/null 2>&1; echo "daily server: exit $?"
echo QUEUE_REBASE1 "$TAG" DONE
