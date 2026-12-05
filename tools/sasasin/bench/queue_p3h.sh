#!/bin/bash
# The logit checks without the conversation cache (each kl prompt parked a 130K conversation: 8.9 GB, RAM ran out and the
# driver paused the GPU; the engine restarted mid-run) and with the GPU expert cache fixed
cd "$(dirname "$0")"
X="-- --set expert-cache=10700 --set conversation-cache-mib=0"
K="python3 -I kl_first.py"
$K run p3_deff3 --base 128 $X
grep -E "prompt [0-9]+ tokens = " ~/.local/state/strata/launch/q38fn.engine.log | tail -8 | cut -c1-90
$K run p3_tb3f2 --base 128 --env STRATA_TOPK_BATCH=3 $X
grep -cE "no progress for|engine started" ~/.local/state/strata/launch/q38fn.engine.log
for p in "p3_deff1 p3_deff3" "p3_deff3 p3_tb3f2"; do set -- $p; same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_$1/first.$i results/kl_$2/first.$i && same=$((same+1)); done; echo "bytes $1 vs $2: $same/8 identical ($(ls results/kl_$1 | grep -c first) / $(ls results/kl_$2 | grep -c first) dumps)"; done
echo QUEUE_P3H DONE
