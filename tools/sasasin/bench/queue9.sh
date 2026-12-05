#!/bin/bash
# the candidates for the new default, three interleaved rounds (tok/s, lossless settings only)
cd "$(dirname "$0")"
B="python3 -I bench.py"
REL=0.1.69-linux-x86_64-hip-rx9070
OLD=0.1.70.20261128151838-linux-x86_64-hip-local
NEW=0.1.70.20261128164829-linux-x86_64-hip-local
DH="--env STRATA_VERIFY_DEVICE_HITS=1"
use() { strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3; strata components use "$1" > /dev/null; }
for r in 1 2 3; do
  use $REL; $B z_rel_$r --prefill 0
  use $OLD; $B z_old_$r --prefill 0
  use $NEW; $B z_new_devhits_$r --prefill 0 $DH -- --set pcie-frac=0 --set adapt-async=0
  $B z_new_devhits_minp0_$r --prefill 0 $DH -- --set pcie-frac=0 --set adapt-async=0 --set spec-min-p=0
  $B z_new_devhits_minp0_q4_$r --prefill 0 $DH -- --set pcie-frac=0 --set adapt-async=0 --set spec-min-p=0 --set mtp-q4=all
  $B z_new_pcie0_minp0_$r --prefill 0 -- --set pcie-frac=0 --set spec-min-p=0
done
use $NEW
echo QUEUE9 DONE
