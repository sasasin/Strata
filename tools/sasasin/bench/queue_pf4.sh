#!/bin/bash
# 4f67d00ce (h11p joins the IQ2_S bytes at the put): the three switches, and with STRATA_PA_FAST=1 (single FP16 q and p in the
# prompt attention); speed, then the first-token KL of the latter against base1 / all (queue_kl1.sh)
cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
L="-- --set conversation-spill-mib=0"
P="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1"
$B pf4_all $C $P $L
$B pf4_all_pafast $C $P --env STRATA_PA_FAST=1 $L
python3 -I kl_first.py run all_pafast $P --env STRATA_PA_FAST=1
python3 -I kl_first.py compare base1 base2 all all_pafast
echo QUEUE_PF4 DONE
