#!/bin/bash
# The selection on a cached 128K context: STRATA_SELECT_TERMS=1 with the multi-tile transposed scorer (STRATA_SELECT_QT=2)
# and the batched top-k loads (STRATA_TOPK_BATCH=1, the same ids); speed, then first-token KL against c128_best_a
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
$B ctx128_t1b $C $PE --env STRATA_SELECT_TERMS=1 $L; show ctx128_t1b
$B ctx128_t1q2 $C $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 $L; show ctx128_t1q2
$B ctx128_t1q2tb $C $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=1 $L; show ctx128_t1q2tb
$B ctx128_t6tb $C $PE --env STRATA_TOPK_BATCH=1 $L; show ctx128_t6tb
python3 -I kl_first.py run c128_t1q2tb --base 128 $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=1
python3 -I kl_first.py compare c128_best_a c128_t1 c128_t1q2tb
python3 -I kl_first.py compare c128_t1 c128_t1q2tb
echo QUEUE_CTX5 DONE
