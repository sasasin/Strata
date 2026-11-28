#!/bin/bash
# more existing opt-ins: the host plan / PCIe waits, the shared expert fusions
cd "$(dirname "$0")"
B="python3 -I bench.py"
$B p_devplan --profile --prefill 4 --env STRATA_VERIFY_DEVICE_PLAN=1
$B p_devhits --profile --prefill 4 --env STRATA_VERIFY_DEVICE_HITS=1 -- --set pcie-frac=0 --set adapt-async=0
$B p_pcie0 --profile --prefill 4 -- --set pcie-frac=0
$B p_lfuse --profile --prefill 4 --env STRATA_LFUSE=1
$B p_qdedup --profile --prefill 4 --env STRATA_VERIFY_QDEDUP=1
echo SWEEP DONE
