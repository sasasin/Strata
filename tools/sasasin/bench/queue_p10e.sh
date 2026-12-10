#!/bin/bash
# prefill10x round 3: the copy events thinned (STRATA_PREFILL_COPY_EVENT_EVERY, STRATA_PREFILL_COPY_WAIT_DEDUPE; same bytes) against
# none, chunk pinned at 16384, no decode before, per-layer timing.
cd "$(dirname "$0")"
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
r=d['prefill'][-1]; ph=r['phases']
print('$1', d['chunk'], [x['tps'] for x in d.get('prefill',[])], 'wait', ph.get('wait copy'), 'gemm', ph.get('gemm gate/up'), 'gpu', r['gpu_ms'])" || echo "FAILED $1"; }
for t in base1 ev8 ev32 base2 ev8b ev32b; do
  case $t in base*) E="" ;; ev8*) E="--env STRATA_PREFILL_COPY_EVENT_EVERY=8 --env STRATA_PREFILL_COPY_WAIT_DEDUPE=1" ;; ev32*) E="--env STRATA_PREFILL_COPY_EVENT_EVERY=32 --env STRATA_PREFILL_COPY_WAIT_DEDUPE=1" ;; esac
  python3 -I bench.py p10e_$t $E --env STRATA_GFX12_CHUNK=16 --env STRATA_PREFILL_TIMING=2 --no-decode --prefill 6 $L > /dev/null; show p10e_$t
  grep "prompt copies:" ~/.local/state/strata/launch/q38fn.engine.log | tail -1 | cut -c1-200
  grep "strata prefill timing: chunk 0" ~/.local/state/strata/launch/q38fn.engine.log | tail -1 | cut -c1-120
done
echo QUEUE_P10E DONE
