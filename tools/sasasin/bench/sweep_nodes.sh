#!/bin/bash
# what one kernel node costs in a verify window: 10 empty nodes per layer, speed runs (no profile stamps)
cd "$(dirname "$0")"
B="python3 -I bench.py"
$B s_base --prefill 0
$B s_dummy10 --prefill 0 --env STRATA_DUMMY_NODES=10
echo SWEEP DONE
