#!/bin/bash
# 11b30003c: base and the four prompt switches (upmix, FP16 experts, FP16 down rows, single-FP16 attention), decode and prefill,
# alternating, twice
cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --prefill 6"
L="-- --set conversation-spill-mib=0"
P="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1"
$B pf5_base_1 $C $L
$B pf5_best_1 $C $P $L
$B pf5_base_2 $C $L
$B pf5_best_2 $C $P $L
echo QUEUE_PF5 DONE
