#!/bin/bash
# STRATA_TOPK_BATCH=2 again on a cached 128K context (queue_ctx6's run came up in the slow state), twice
cd "$(dirname "$0")"
until grep -q "QUEUE_CTX6 DONE" results_queue_ctx6.txt; do sleep 10; done
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
for r in d['prefill']: print('$1', r['tps'], r['ctx'], r['fresh'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
$B ctx128_q2tb2b $C $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=2 $L; show ctx128_q2tb2b
$B ctx128_q2tb2c $C $PE --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2 --env STRATA_TOPK_BATCH=2 $L; show ctx128_q2tb2c
echo QUEUE_CTX7 DONE
