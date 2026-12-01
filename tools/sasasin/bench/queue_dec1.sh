#!/bin/bash
# decode A/B of two engines on the Q38FN preset with the everyday set (STRATA_SASASIN_OPTIN=1), alternately, the GPU expert
# cache fixed (10700 slots) so both read the same windows; greedy answers saved to compare the text
# usage: queue_dec1.sh OLD NEW TAG [ROUNDS]
cd "$(dirname "$0")"
OLD=$1 NEW=$2 TAG=$3 R=${4:-2}
B="python3 -I bench.py"
E="--env STRATA_SASASIN_OPTIN=1"
L="-- --set expert-cache=10700 --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc')})"; }
for i in $(seq $R); do
  strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3; strata components use $OLD | tail -1; $B ${TAG}_old$i $E --prefill 0 --greedy $L > /dev/null; show ${TAG}_old$i
  strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3; strata components use $NEW | tail -1; $B ${TAG}_new$i $E --prefill 0 --greedy $L > /dev/null; show ${TAG}_new$i
done
echo QUEUE_DEC1 $TAG DONE
