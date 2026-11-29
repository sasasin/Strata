#!/bin/bash
# The prompt GEMMs' shapes (STRATA_GEMM_SHAPES=1) on one 18K request, default switches
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
env STRATA_GEMM_SHAPES=1 STRATA_GFX12_CHUNK=16 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
python3 -I -c "
import sys,random,string; sys.path.insert(0,'.'); import bench
bench.ask(''.join(random.choices(string.ascii_lowercase,k=24))+' '+open('prompt_18k.txt').read(), 1)"
grep "gemm shape" ~/.local/state/strata/launch/q38fn.engine.log | sort | uniq
echo QUEUE_G1 DONE
