#!/bin/bash
# decode A/B on ONE engine: the everyday set with and without an opt-in switch (STRATA_SASASIN_MALL_PF=1 by default),
# alternately, the GPU expert cache fixed (10700 slots); greedy answers saved to compare the text
# usage: queue_decsw1.sh TAG [ROUNDS] [SWITCH=VALUE ...]
cd "$(dirname "$0")"
TAG=$1 R=${2:-3}; shift 2 || true
SW=("$@"); [ ${#SW[@]} -gt 0 ] || SW=(STRATA_SASASIN_MALL_PF=1)
B="python3 -I bench.py"
E="--env STRATA_SASASIN_OPTIN=1"
ON=""; for s in "${SW[@]}"; do ON="$ON --env $s"; done
L="-- --set expert-cache=10700 --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc')})"; }
for i in $(seq $R); do
  if [ $((i % 2)) = 1 ]; then
    $B ${TAG}_off$i $E --prefill 0 --greedy $L > /dev/null; show ${TAG}_off$i
    $B ${TAG}_on$i $E $ON --prefill 0 --greedy $L > /dev/null; show ${TAG}_on$i
  else
    $B ${TAG}_on$i $E $ON --prefill 0 --greedy $L > /dev/null; show ${TAG}_on$i
    $B ${TAG}_off$i $E --prefill 0 --greedy $L > /dev/null; show ${TAG}_off$i
  fi
done
echo QUEUE_DECSW1 $TAG DONE
