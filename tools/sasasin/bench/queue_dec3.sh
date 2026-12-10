#!/bin/bash
# queue_dec2.sh's 18K on 128K once more, ON first this time
cd "$(dirname "$0")"
OFF="--env STRATA_SASASIN_ROUTE_V4=0 --env STRATA_GR_Q32_TSUM=0 --env STRATA_SASASIN_SHFUSE=0 --env STRATA_SASASIN_PAIR2=0 --env STRATA_SASASIN_SHQ=0 --env STRATA_SASASIN_GU_GRID=0"
ON="--env STRATA_SASASIN_OPTIN=1"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16"
L="-- --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
for r in d['prefill']: print('$1', r['tps'], r.get('ctx'), r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
for i in c d; do
  $B d2_c_on$i $C $ON --no-decode --prefill 3 --base 128 $L; show d2_c_on$i
  $B d2_c_off$i $C $ON $OFF --no-decode --prefill 3 --base 128 $L; show d2_c_off$i
done
echo QUEUE_DEC3 DONE
