#!/bin/bash
# The ~330 ms of an 18K request outside the prefill timeline: STRATA_TRACE's admission phases (read, windows, checkpoints)
cd "$(dirname "$0")"
until grep -q "QUEUE_PF8 DONE" results_queue_pf8.txt; do sleep 10; done
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
env STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_TRACE=1 STRATA_PREFILL_TIMING=1 STRATA_GFX12_CHUNK=16 \
  timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
for i in 1 2 3; do python3 -I -c "
import json,random,string,urllib.request
t=''.join(random.choices(string.ascii_lowercase,k=24))+' '+open('prompt_18k.txt').read()
b=json.dumps({'model':'x','messages':[{'role':'user','content':t}],'max_tokens':1}).encode()
urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',data=b,headers={'Content-Type':'application/json'}),timeout=900).read()"; done
grep -E "strata trace: admission|read in|prefill timing: [0-9]|prefill timing: host" ~/.local/state/strata/launch/q38fn.engine.log | tail -12 | cut -c1-400
echo QUEUE_PF9 DONE
