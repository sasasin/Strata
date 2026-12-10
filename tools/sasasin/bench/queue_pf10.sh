#!/bin/bash
# The COMBFUSE bit check (a fresh start), then kernel traces of one 18K prompt with hipBLASLt and with the 128 x 256 WMMA GEMM
cd "$(dirname "$0")"
S=/tmp/claude-1000/-home-sasasin-src-github-com-Niko1221-Strata/b5893f61-29cd-4e37-94c5-f831ab2ae177/scratchpad
until grep -q "QUEUE_PF9 DONE" results_queue_pf9.txt; do sleep 10; done
P="STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_HC_COMBFUSE=1 STRATA_GFX12_CHUNK=16"
go() {
  strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
  env $P "$@" ROCP_TOOL_ATTACH=1 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
}
go STRATA_HC_COMBFUSE_CHECK=6
python3 -I -c "
import json,random,string,urllib.request
t=''.join(random.choices(string.ascii_lowercase,k=24))+' '+open('prompt_18k.txt').read()
b=json.dumps({'model':'x','messages':[{'role':'user','content':t}],'max_tokens':1}).encode()
urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=b,headers={'Content-Type':'application/json'}),timeout=900).read()"
grep "COMBFUSE_CHECK" ~/.local/state/strata/launch/q38fn.engine.log | tail -6
./trace_prefill.sh $S/tr_blt 15000 > /dev/null
go STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=1
./trace_prefill.sh $S/tr_wide 15000 > /dev/null
./trace_prefill.sh $S/tr_wide 15000 > /dev/null
echo QUEUE_PF10 DONE
