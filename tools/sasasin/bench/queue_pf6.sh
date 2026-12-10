#!/bin/bash
# STRATA_HC_INJFUSE: build and register the engine, a check start (the fused inject against the GEMM, and a kernel trace of
# one 18K prompt with the best switches), then speed and first-token KL
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
S=/tmp/claude-1000/-home-sasasin-src-github-com-Niko1221-Strata/b5893f61-29cd-4e37-94c5-f831ab2ae177/scratchpad
until grep -q "QUEUE_PF5 DONE" results_queue_pf5.txt; do sleep 10; done
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
P="STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1"
env $P STRATA_HC_INJFUSE=1 STRATA_HC_INJFUSE_CHECK=6 ROCP_TOOL_ATTACH=1 STRATA_PREFILL_TIMING=1 STRATA_GFX12_CHUNK=16 \
  timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
python3 -I -c "
import json,random,string,urllib.request
t=''.join(random.choices(string.ascii_lowercase,k=24))+' '+open('prompt_18k.txt').read()
b=json.dumps({'model':'x','messages':[{'role':'user','content':t}],'max_tokens':1}).encode()
urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=b,headers={'Content-Type':'application/json'}),timeout=900).read()"
grep "INJFUSE_CHECK" ~/.local/state/strata/launch/q38fn.engine.log | tail -6
./trace_prefill.sh $S/tr_best 15000 > /dev/null
./pfsum.py $S/tr_best/run_kernel_trace.csv 30
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1"
$B pf6_best $C $PE $L
$B pf6_best_inj $C $PE --env STRATA_HC_INJFUSE=1 $L
python3 -I kl_first.py run best_inj $PE --env STRATA_HC_INJFUSE=1
python3 -I kl_first.py compare base1 base2 all_pafast best_inj
echo QUEUE_PF6 DONE
