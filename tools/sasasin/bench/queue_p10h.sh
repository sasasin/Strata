#!/bin/bash
cd "$(dirname "$0")"
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
for t in h1 r1 r2 h2; do
  case $t in h*) E="" ;; r*) E="--env STRATA_PF_ROCR_COPY=1" ;; esac
  python3 -I bench.py p10h_c_$t $E --no-decode --prefill 3 --base 128 $L > /dev/null
  python3 -c "
import json; d=json.load(open('results/p10h_c_$t.json')); print('$t', d['chunk'], d['vram_free_mib'], [(x['ctx'], x['tps'], x['phases'].get('qsa select'), x['phases'].get('wait copy')) for x in d['prefill']])"
done
echo QUEUE_P10H DONE
