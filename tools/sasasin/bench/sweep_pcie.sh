#!/bin/bash
# the misses' split between the PCIe staging (GPU computes) and the CPU pool
cd "$(dirname "$0")"
B="python3 -I bench.py"
$B p_pcie03 --profile --prefill 0 -- --set pcie-frac=0.3
$B p_pcie05 --profile --prefill 0 -- --set pcie-frac=0.5
$B p_pcie10 --profile --prefill 0 -- --set pcie-frac=1.0
echo SWEEP DONE
