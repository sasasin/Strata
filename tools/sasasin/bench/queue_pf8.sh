#!/bin/bash
# STRATA_HC_COMBFUSE (the combine inside the hc write: the same bits expected) and STRATA_PF_GEMM_WIDE (128 x 256 gfx12
# WMMA GEMM): build and register, then speed, then first-token logits against best_inj (COMBFUSE should be identical)
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
until grep -q "QUEUE_PF7 DONE" results_queue_pf7.txt; do sleep 10; done
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1"
$B pf8_best $C $PE $L
$B pf8_comb $C $PE --env STRATA_HC_COMBFUSE=1 $L
${EXTRA_GEMM:+$B pf8_comb_wide $C $PE --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=1 $L}
env STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_HC_COMBFUSE=1 STRATA_HC_COMBFUSE_CHECK=6 STRATA_GFX12_CHUNK=16 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
python3 -I -c "
import json,urllib.request
t=open('prompt_18k.txt').read()
b=json.dumps({'model':'x','messages':[{'role':'user','content':t}],'max_tokens':1}).encode()
urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=b,headers={'Content-Type':'application/json'}),timeout=900).read()"
grep "COMBFUSE_CHECK" ~/.local/state/strata/launch/q38fn.engine.log | tail -6
python3 -I kl_first.py run comb $PE --env STRATA_HC_COMBFUSE=1
python3 -I kl_first.py compare base1 base2 best_inj comb
echo QUEUE_PF8 DONE
