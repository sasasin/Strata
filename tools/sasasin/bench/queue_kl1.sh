#!/bin/bash
# first-token KL: the base twice (the noise floor), the three gfx12 switches together
cd "$(dirname "$0")"
K="python3 -I kl_first.py run"
$K base1
$K base2
$K all --env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1
python3 -I kl_first.py compare base1 base2 all
echo QUEUE_KL1 DONE
