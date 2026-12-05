#!/bin/bash
# 18K on top of a cached 128K context: the smoke run (does the long context get reused?), best switches
cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
$B ctx128_best_smoke $C --prefill 3 --base 128 $PE $L
python3 -c "
import json; d=json.load(open('results/ctx128_best_smoke.json'))
for r in d['prefill']: print(r['tps'], r['ctx'], r['reused'], r['fresh'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up','gdn','hc write')})"
echo QUEUE_CTX1 DONE
