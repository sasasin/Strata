#!/bin/bash
# The gfx12 exact defaults with STRATA_TOPK_BATCH=2 and STRATA_HC_COMBFUSE=1 in them: build, the startup line, the 128K
# first-token logits byte for byte against the old default (c128_def), and the 128K speed
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
python3 -I kl_first.py run c128_newdef --base 128
grep "exact extra switches" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
python3 -I kl_first.py compare c128_def c128_newdef
same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_c128_def/first.$i results/kl_c128_newdef/first.$i && same=$((same+1)); done; echo "bytes c128_def vs c128_newdef: $same/8 files identical"
python3 -I bench.py c128s_newdef --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128 -- --set conversation-spill-mib=0
python3 -c "
import json; d=json.load(open('results/c128s_newdef.json'))
for r in d['prefill']: print('c128s_newdef', r['tps'], r['ctx'], r['sclk'], r['phases'].get('qsa select'))"
echo QUEUE_DEF3 DONE
