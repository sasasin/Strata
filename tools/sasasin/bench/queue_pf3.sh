#!/bin/bash
# the hipBLASLt tuning table (terminal/tools/hip/gfx1201-hipblaslt-100500.txt, STRATA_HIPBLASLT_TABLE=on) with and without the ports
cd "$(dirname "$0")"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 --env STRATA_HIPBLASLT_VERBOSE=1"
L="-- --set conversation-spill-mib=0"
P="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1"
$B pf3_table $C --env STRATA_HIPBLASLT_TABLE=on $L
$B pf3_all_table $C $P --env STRATA_HIPBLASLT_TABLE=on $L
echo QUEUE_PF3 DONE
