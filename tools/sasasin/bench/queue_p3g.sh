#!/bin/bash
# The GPU expert cache's size follows the free memory at each start (10715..10756 experts), which moves the bits: the
# logit checks with it fixed (--set expert-cache=10700): the default twice, then STRATA_TOPK_BATCH=3
cd "$(dirname "$0")"
X="-- --set expert-cache=10700"
K="python3 -I kl_first.py"
$K run p3_deff1 --base 128 $X
grep -oE "[0-9]+ in the GPU cache" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
$K run p3_deff2 --base 128 $X
grep -oE "[0-9]+ in the GPU cache" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
$K run p3_tb3f --base 128 --env STRATA_TOPK_BATCH=3 $X
grep -oE "[0-9]+ in the GPU cache" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
for p in "p3_deff1 p3_deff2" "p3_deff1 p3_tb3f"; do set -- $p; same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_$1/first.$i results/kl_$2/first.$i && same=$((same+1)); done; echo "bytes $1 vs $2: $same/8 identical ($(ls results/kl_$2 | grep -c first) dumps)"; done
echo QUEUE_P3G DONE
