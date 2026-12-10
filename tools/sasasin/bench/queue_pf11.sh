#!/bin/bash
# STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2 (the WMMA GEMMs only on the shapes they win) on top of best + COMBFUSE
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
L="-- --set conversation-spill-mib=0"
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_HC_COMBFUSE=1"
$B pf11_comb $C $PE $L
$B pf11_pick $C $PE --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2 $L
$B pf11_comb2 $C $PE $L
$B pf11_pick2 $C $PE --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2 $L
python3 -I kl_first.py run pick $PE --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2
python3 -I kl_first.py compare base1 base2 comb pick
echo QUEUE_PF11 DONE
