#!/bin/bash
# h11p (STRATA_PF_F16=2) on gfx12: chunk-major LDS + work items from a counter (DYN) - the 18K with the seven opt-ins, the
# engine before (OLD) and after (NEW) alternately, NEW with STRATA_NH_DYN=0 once; the first logits on 128K, OLD against NEW
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
OLD=0.1.70.20261130035049
NEW=${NEW:?the new build version}
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
use() { strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3; strata components use "$1" 2>&1 | tail -1; }
P7="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','pf_tps','pf_gemm')})
for r in d['prefill']: print('$1', r['tps'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('gemm gate/up','combine','qsa attn')})"; }
for r in 1 2; do
  use $OLD; $B h1_old_r$r $P7 --no-decode --prefill 4 $L; show h1_old_r$r
  use $NEW; $B h1_new_r$r $P7 --no-decode --prefill 4 $L; show h1_new_r$r
done
$B h1_new_st $P7 --env STRATA_NH_DYN=0 --no-decode --prefill 4 $L; show h1_new_st
use $OLD; python3 -I kl_first.py run h1kl_old --base 128 $P7
use $NEW; python3 -I kl_first.py run h1kl_new --base 128 $P7
python3 -I kl_first.py compare h1kl_old h1kl_new
use $OLD
echo QUEUE_H11P1 DONE
