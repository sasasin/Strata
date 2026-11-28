#!/bin/bash
# the engine without the PCIe-share kernels at --pcie-frac 0 (0.1.70.20261128163553), traced and timed
cd "$(dirname "$0")"
B="python3 -I bench.py"
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
strata components add-build ../../../build-rdna4/stage/0.1.70.20261128163553
./trace_eval.sh n_base
./trace_eval.sh n_pcie0 -- --set pcie-frac=0
./trace_eval.sh n_pcie0_async0 -- --set pcie-frac=0 --set adapt-async=0
./trace_eval.sh n_devhits STRATA_VERIFY_DEVICE_HITS=1 -- --set pcie-frac=0 --set adapt-async=0
$B ns_base --prefill 0
$B ns_pcie0 --prefill 0 -- --set pcie-frac=0
$B ns_devhits --prefill 0 --env STRATA_VERIFY_DEVICE_HITS=1 -- --set pcie-frac=0 --set adapt-async=0
$B ns_pcie0_b --prefill 0 -- --set pcie-frac=0
$B ns_base_b --prefill 0
echo QUEUE6 DONE
