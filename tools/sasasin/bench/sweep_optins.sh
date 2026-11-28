#!/bin/bash
# existing HIP decode opt-ins, profiled (GPU stage table), on the current engine
cd "$(dirname "$0")"
B="python3 -I bench.py"
$B p_base --profile --prefill 4
$B p_hcq8 --profile --prefill 4 --env STRATA_HC_Q8=1
$B p_fastdec --profile --prefill 4 --env STRATA_HIP_FAST_DEC=1
$B p_grrdna --profile --prefill 4 --env STRATA_GR_RDNA=1
$B p_qfuse --profile --prefill 4 --env STRATA_QFUSE=1
$B p_combo --profile --prefill 4 --env STRATA_HC_Q8=1 --env STRATA_HIP_FAST_DEC=1 --env STRATA_QFUSE=1
echo SWEEP DONE
