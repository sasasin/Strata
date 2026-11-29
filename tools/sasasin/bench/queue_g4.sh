#!/bin/bash
# STRATA_PF_GEMM_SMALL=1 without the hyper-connection up: build (the model stopped first), trace, speed, KL on 128K
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
S=/tmp/claude-1000/-home-sasasin-src-github-com-Niko1221-Strata/b5893f61-29cd-4e37-94c5-f831ab2ae177/scratchpad
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 8
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
strata components engines 2>&1 | grep "in use"
env STRATA_PF_GEMM_SMALL=1 STRATA_GFX12_CHUNK=16 ROCP_TOOL_ATTACH=1 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
python3 -I -c "
import sys; sys.path.insert(0,'.'); import bench
bench.ask('warm up '+open('prompt_18k.txt').read()[:4000], 1)"
./trace_prefill.sh $S/trg_small2 15000 > /dev/null
python3 - <<PY
import csv
r=list(csv.DictReader(open("$S/trg_small2/run_kernel_trace.csv")))
g=sum(int(x["End_Timestamp"])-int(x["Start_Timestamp"]) for x in r if any(k in x["Kernel_Name"] for k in ("Cijk","g12s")))
o=sum(int(x["End_Timestamp"])-int(x["Start_Timestamp"]) for x in r if "g12s" in x["Kernel_Name"])
print("trg_small2 GEMM %.1f ms, own %.1f ms" % (g/1e6, o/1e6))
PY
python3 -I kl_first.py run g4_small --base 128 --env STRATA_PF_GEMM_SMALL=1
python3 -I kl_first.py compare g2_def g4_small
echo QUEUE_G4 DONE
