#!/bin/bash
# prefill opt-ins that change rounding, on the daily engine (chunk 16384 forced, no conversation spill): 18K prefill only
cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
L="-- --set conversation-spill-mib=0"
$B pf1_base $C $L
$B pf1_upmix $C --env STRATA_HC_UPMIX=1 $L
$B pf1_hcdown $C --env STRATA_PF_HCDOWN=1 $L
$B pf1_f16 $C --env STRATA_HIP_PROMPT_F16=1 $L
$B pf1_gdntc $C --env STRATA_GDN_TC=1 $L
echo QUEUE_PF1 DONE
