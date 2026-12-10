#!/bin/bash
# fixed-width windows (--spec-min-p 0: every window carries the full 4 drafts), so ms per window compares configurations
# regardless of the drafts' acceptance; old engine (no source change) vs the new one, interleaved, twice each
cd "$(dirname "$0")"
B="python3 -I bench.py"
F="--set spec-min-p=0"
OLD=0.1.70.20261128151838-linux-x86_64-hip-local
NEW=0.1.70.20261128164829-linux-x86_64-hip-local
use() { strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3; strata components use "$1" > /dev/null; }
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
strata components add-build ../../../build-rdna4/stage/0.1.70.20261128164829 > /dev/null 2>&1 || true
for r in 1 2; do
  use $OLD; $B f_old_base_$r --prefill 0 -- $F
  use $NEW; $B f_new_base_$r --prefill 0 -- $F
  $B f_new_pcie0_$r --prefill 0 -- $F --set pcie-frac=0
  $B f_new_devhits_$r --prefill 0 --env STRATA_VERIFY_DEVICE_HITS=1 -- $F --set pcie-frac=0 --set adapt-async=0
  $B f_new_lfuse_$r --prefill 0 --env STRATA_LFUSE=1 -- $F
done
echo QUEUE7 DONE
