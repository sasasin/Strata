#!/bin/bash
# STRATA_TOPK_BATCH=3 (the emit from the candidates as well) and the decode-window debug of the gathering
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
until grep -q "QUEUE_P3A DONE" results_queue_p3a.txt; do sleep 10; done
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
K="python3 -I kl_first.py"
$K run p3_def --base 128
$K run p3_tb3 --base 128 --env STRATA_TOPK_BATCH=3
$K compare p3_def p3_tb3
same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_p3_def/first.$i results/kl_p3_tb3/first.$i && same=$((same+1)); done; echo "bytes p3_def vs p3_tb3: $same/8 identical"
$K run p3_decdbg --base 128 --env STRATA_TOPK_DEBUG=1 --env STRATA_TOPK_DECODE_GATHER=1
grep "qsa topk debug" ~/.local/state/strata/launch/q38fn.engine.log | tail -10
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
CB="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
$B p3_c128_tb3 $CB --env STRATA_TOPK_BATCH=3 $L
$B p3_c128_def2 $CB $L
python3 - <<'PY'
import json
for f in ["p3_c128_tb3","p3_c128_def2"]:
    d=json.load(open(f"results/{f}.json"))
    print(f, "pf_tps", d.get("pf_tps"), [(r["tps"], r["sclk"], r["phases"].get("qsa select")) for r in d["prefill"]])
PY
echo QUEUE_P3B DONE
