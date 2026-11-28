#!/bin/bash
# fewer kernels, continued: the lean device-hits path, the window PLE, the GDN q8_1 producer, conv+ab in one launch
cd "$(dirname "$0")"
B="python3 -I bench.py"
$B s_devhits --prefill 0 --env STRATA_VERIFY_DEVICE_HITS=1 -- --set pcie-frac=0 --set adapt-async=0
$B s_pcie0_async0 --prefill 0 -- --set pcie-frac=0 --set adapt-async=0
$B s_dfple --prefill 0 --env STRATA_DF_PLE=1
$B s_qfuse --prefill 0 --env STRATA_QFUSE=1
$B s_convab --prefill 0 --env STRATA_FUSE_CONVAB=1
$B s_pcie03 --prefill 0 -- --set pcie-frac=0.3
$B s_base3 --prefill 0
echo QUEUE4 DONE
