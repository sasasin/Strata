#!/bin/bash
# prefill10x round 2: ring 96 vs 256 with the chunk pinned at 16384 (the RAM guard otherwise picks 32768 on some starts),
# with decode before the prefill (bench.py) and without (--no-decode); then STRATA_GFX12_CHUNK_20K=1.
cd "$(dirname "$0")"
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
r=d['prefill'][-1]; ph=r['phases']
print('$1', d['chunk'], {k:d.get(k) for k in ('vram_free_mib','dec_ms_win','pf_tps')}, [x['tps'] for x in d.get('prefill',[])], 'wait', ph.get('wait copy'), 'gemm', ph.get('gemm gate/up'))" || echo "FAILED $1"; }
for t in r96a r256a r256b r96b; do
  case $t in r96*) E="--env STRATA_GFX12_RING_BIG=0" ;; *) E="" ;; esac
  python3 -I bench.py p10b_d_$t $E --env STRATA_GFX12_CHUNK=16 --prefill 6 $L > /dev/null; show p10b_d_$t
  python3 -I bench.py p10b_n_$t $E --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 $L > /dev/null; show p10b_n_$t
done
for t in a b; do
  python3 -I bench.py p10b_c20k_$t --env STRATA_GFX12_CHUNK_20K=1 --no-decode --prefill 6 $L > /dev/null; show p10b_c20k_$t
  grep -E "prompt chunks stay|prompt chunk auto|lend region" ~/.local/state/strata/launch/q38fn.engine.log | tail -3 | cut -c1-220
done
echo QUEUE_P10B DONE
