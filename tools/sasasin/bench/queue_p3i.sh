#!/bin/bash
# The decode-window question again with the fixed cache: the gathering in the windows (STRATA_TOPK_DECODE_GATHER=1, mode 3)
# against the default, byte for byte
cd "$(dirname "$0")"
python3 -I kl_first.py run p3_decg --base 128 --env STRATA_TOPK_BATCH=3 --env STRATA_TOPK_DECODE_GATHER=1
same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_p3_deff3/first.$i results/kl_p3_decg/first.$i && same=$((same+1)); done; echo "bytes p3_deff3 vs p3_decg: $same/8 identical ($(ls results/kl_p3_decg | grep -c first) dumps)"
echo QUEUE_P3I DONE
