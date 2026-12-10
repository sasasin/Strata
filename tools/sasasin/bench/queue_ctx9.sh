#!/bin/bash
# STRATA_TOPK_CHECK in the engine: where does STRATA_TOPK_BATCH=2 pick other cells than the reference (TERMS=6 scores)?
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
P="STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_HC_COMBFUSE=1 STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2"
env $P STRATA_TOPK_BATCH=2 STRATA_TOPK_CHECK=100000 STRATA_GFX12_CHUNK=16 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
python3 -I - <<'PY'
import sys; sys.path.insert(0, ".")
import bench, random, string
h = bench.long_context(128)
base = open("prompt_18k.txt").read()
h.append({"role": "user", "content": base})
bench.ask(h, 1)
PY
L=~/.local/state/strata/launch/q38fn.engine.log
echo "identical: $(grep -c 'topk check.*identical' $L)  differ: $(grep -c 'topk check.*DIFFER' $L)"
grep "topk check.*DIFFER" $L | head -20 | cut -c1-250
echo QUEUE_CTX9 DONE
