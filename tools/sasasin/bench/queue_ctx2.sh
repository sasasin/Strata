#!/bin/bash
# 18K on top of a cached 128K context (and 256K once): base and the best switches (a growing agent conversation)

cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 4"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
for r in d['prefill']: print('$1', r['tps'], r['ctx'], r['reused'], r['fresh'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up','gdn','hc write')})"; }
$B ctx128_best $C --base 128 $PE $L; show ctx128_best
$B ctx128_base $C --base 128 $L; show ctx128_base
$B ctx256_best $C --base 256 $PE $L; show ctx256_best
$B ctx256_base $C --base 256 $L; show ctx256_base
echo QUEUE_CTX2 DONE
