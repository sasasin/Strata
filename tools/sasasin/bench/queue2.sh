#!/bin/bash
# after sweep1: a quiet GPU for the hc kernel bench, then the remaining opt-in sweeps
cd "$(dirname "$0")"
B="python3 -I bench.py"
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 15
../../../build-rdna4/engine/hc_q8e_parity > results_hc_bench1.txt 2>&1
$B p_devplan --profile --prefill 4 --env STRATA_VERIFY_DEVICE_PLAN=1
$B p_devhits --profile --prefill 4 --env STRATA_VERIFY_DEVICE_HITS=1 -- --set pcie-frac=0 --set adapt-async=0
$B p_pcie0 --profile --prefill 4 -- --set pcie-frac=0
$B p_lfuse --profile --prefill 4 --env STRATA_LFUSE=1
$B p_qdedup --profile --prefill 4 --env STRATA_VERIFY_QDEDUP=1
$B p_fastmmvq --profile --prefill 4 --env STRATA_HIP_FAST_DEC=1 --env STRATA_GR_RDNA=0
$B p_pcie05 --profile --prefill 0 -- --set pcie-frac=0.5
$B p_pcie10 --profile --prefill 0 -- --set pcie-frac=1.0
$B s_base --prefill 0
$B s_dummy10 --prefill 0 --env STRATA_DUMMY_NODES=10
echo QUEUE2 DONE
