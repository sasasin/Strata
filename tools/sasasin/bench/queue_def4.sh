#!/bin/bash
# Is the difference the new defaults or the run?  The same engine with the two switches off, and the defaults again
cd "$(dirname "$0")"
python3 -I kl_first.py run c128_newdef_off --base 128 --env STRATA_TOPK_BATCH=0 --env STRATA_HC_COMBFUSE=0
python3 -I kl_first.py run c128_newdef2 --base 128
ls --time-style=+%T -la results/kl_c128_newdef_off results/kl_c128_newdef2 | grep first
echo QUEUE_DEF4 DONE
