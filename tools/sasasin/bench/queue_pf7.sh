#!/bin/bash
# STRATA_PF_GEMM=1 on gfx12 (hip_unsloth 128x128 BK64 WMMA instead of hipBLASLt) on top of the best switches
cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1"
$B pf7_best $C $PE $L
$B pf7_pfgemm $C $PE --env STRATA_PF_GEMM=1 $L
$B pf7_pfgemm_pad $C $PE --env STRATA_PF_GEMM=1 --env STRATA_PF_PAD=1 $L
echo QUEUE_PF7 DONE
