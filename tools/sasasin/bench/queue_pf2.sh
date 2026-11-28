#!/bin/bash
# the gfx12 ports (e99df362e): HC up+mix (STRATA_HC_UPMIX=1), FP16 experts (STRATA_PF_F16=2), FP16 down rows (STRATA_PF_DM16=1)
cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
L="-- --set conversation-spill-mib=0"
$B pf2_base $C $L
$B pf2_all $C --env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 $L
$B pf2_upmix $C --env STRATA_HC_UPMIX=1 $L
$B pf2_f16x $C --env STRATA_PF_F16=2 $L
$B pf2_f16x_dm16 $C --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 $L
echo QUEUE_PF2 DONE
