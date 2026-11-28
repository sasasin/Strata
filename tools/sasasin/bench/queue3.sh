#!/bin/bash
# fewer kernels: the existing fusing opt-ins, speed runs (no profile stamps)
cd "$(dirname "$0")"
B="python3 -I bench.py"
$B s_base --prefill 0
$B s_lfuse --prefill 0 --env STRATA_LFUSE=1
$B s_qdedup --prefill 0 --env STRATA_VERIFY_QDEDUP=1
$B s_devplan --prefill 0 --env STRATA_VERIFY_DEVICE_PLAN=1
$B s_lfuse_qdedup_devplan --prefill 0 --env STRATA_LFUSE=1 --env STRATA_VERIFY_QDEDUP=1 --env STRATA_VERIFY_DEVICE_PLAN=1
$B s_base2 --prefill 0
echo QUEUE3 DONE
