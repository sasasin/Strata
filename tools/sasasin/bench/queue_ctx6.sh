#!/bin/bash
# STRATA_TOPK_BATCH=2 (the top-k gathers its candidates into LDS: 4 reads of the scores instead of 6, the same ids) on a cached 128K context
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
for r in d['prefill']: print('$1', r['tps'], r['ctx'], r['fresh'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
$B ctx128_q2tb1 $C $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=1 $L; show ctx128_q2tb1
$B ctx128_q2tb2 $C $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=2 $L; show ctx128_q2tb2
$B ctx128_t6tb2 $C $PE --env STRATA_TOPK_BATCH=2 $L; show ctx128_t6tb2
$B ctx256_q2tb2 --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 256 $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=2 $L; show ctx256_q2tb2
python3 -I kl_first.py run c128_q2tb2 --base 128 $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=2
python3 -I kl_first.py run c128_t6tb2 --base 128 $PE --env STRATA_TOPK_BATCH=2
python3 -I kl_first.py compare c128_t1q2tb c128_q2tb2
python3 -I kl_first.py compare c128_best_a c128_t6tb2
echo QUEUE_CTX6 DONE
