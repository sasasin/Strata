#!/bin/bash
# STRATA_TOPK_BATCH=3 again with the tied / selected caps (128 / 1024): build, the 128K logits byte for byte, speed twice
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
until grep -q "QUEUE_P3D DONE" results_queue_p3d.txt 2>/dev/null; do sleep 10; done
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
python3 -I kl_first.py run p3_tb3b --base 128 --env STRATA_TOPK_BATCH=3
same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_p3_def/first.$i results/kl_p3_tb3b/first.$i && same=$((same+1)); done; echo "bytes p3_def vs p3_tb3b: $same/8 identical"
B="python3 -I bench.py"
CB="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
L="-- --set conversation-spill-mib=0"
for r in a b; do $B p3_c128_tb3$r $CB --env STRATA_TOPK_BATCH=3 $L; $B p3_c128_def$r $CB $L; done
python3 - <<'PY'
import json
for f in ["p3_c128_tb3a","p3_c128_defa","p3_c128_tb3b","p3_c128_defb"]:
    d=json.load(open(f"results/{f}.json"))
    print(f, "pf_tps", d.get("pf_tps"), [(r["tps"], r["sclk"], r["phases"].get("qsa select")) for r in d["prefill"]])
PY
echo QUEUE_P3E DONE
