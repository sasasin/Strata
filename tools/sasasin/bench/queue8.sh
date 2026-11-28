#!/bin/bash
# lossless draft settings on the new engine (the verify keeps the output; only the drafts and their acceptance change), tok/s, interleaved twice
cd "$(dirname "$0")"
B="python3 -I bench.py"
for r in 1 2; do
  $B d_base_$r --prefill 0
  $B d_minp0_$r --prefill 0 -- --set spec-min-p=0
  $B d_minp0_q4_$r --prefill 0 -- --set spec-min-p=0 --set mtp-q4=all
  $B d_minp0_s5_$r --prefill 0 -- --set spec-min-p=0 --set spec=5
  $B d_minp0_devhits_$r --prefill 0 --env STRATA_VERIFY_DEVICE_HITS=1 -- --set spec-min-p=0 --set pcie-frac=0 --set adapt-async=0
done
echo QUEUE8 DONE
