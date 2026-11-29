#!/bin/bash
# Kernel traces of an 18K turn on a cached 128K context: the best switches and the base
cd "$(dirname "$0")"
S=/tmp/claude-1000/-home-sasasin-src-github-com-Niko1221-Strata/b5893f61-29cd-4e37-94c5-f831ab2ae177/scratchpad
until grep -q "QUEUE_CTX2 DONE" results_queue_ctx2.txt; do sleep 10; done
P="STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_HC_COMBFUSE=1 STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2"
go() {
  strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
  env "$@" STRATA_GFX12_CHUNK=16 ROCP_TOOL_ATTACH=1 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
}
go $P
./trace_ctx.sh $S/trc_best 128
./pfsum.py $S/trc_best/run_kernel_trace.csv 25
go STRATA_X=0
./trace_ctx.sh $S/trc_base 128
./pfsum.py $S/trc_base/run_kernel_trace.csv 25
echo QUEUE_CTX3 DONE
