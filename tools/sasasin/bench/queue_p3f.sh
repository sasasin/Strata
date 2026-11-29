#!/bin/bash
# STRATA_TOPK_BATCH=3 (capped) logits again: queue_p3e's run was disturbed (33.8 s for a 4.7K read, a lost reuse, 5 dumps)
cd "$(dirname "$0")"
python3 -I kl_first.py run p3_tb3c --base 128 --env STRATA_TOPK_BATCH=3
python3 -I kl_first.py compare p3_def p3_tb3c
same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_p3_def/first.$i results/kl_p3_tb3c/first.$i && same=$((same+1)); done; echo "bytes p3_def vs p3_tb3c: $same/8 identical ($(ls results/kl_p3_tb3c | grep -c first) dumps)"
echo QUEUE_P3F DONE
