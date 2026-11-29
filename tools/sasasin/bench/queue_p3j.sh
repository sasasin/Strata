#!/bin/bash
# The new gfx12 exact defaults (TOPK_BATCH=3 with the decode windows gathering, HC_COMBFUSE=2, PF_SKIPQ=1) against the
# previous ones (set back by environment): 128K logits byte for byte (plain and on the prefill opt-ins), an empty
# conversation's 18K with decode ms per window and VRAM, and 18K on 128K
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
OLD="--env STRATA_TOPK_BATCH=2 --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_SKIPQ=0 --env STRATA_TOPK_DECODE_GATHER=0"
P6="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
K="python3 -I kl_first.py"
$K run p3_newdef --base 128
grep "exact extra switches" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
$K run p3_p6old --base 128 $P6 $OLD
$K run p3_p6new --base 128 $P6
for p in "p3_deff3 p3_newdef" "p3_p6old p3_p6new"; do set -- $p; same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_$1/first.$i results/kl_$2/first.$i && same=$((same+1)); done; echo "bytes $1 vs $2: $same/8 identical ($(ls results/kl_$1 | grep -c first) / $(ls results/kl_$2 | grep -c first) dumps)"; done
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
C="--env STRATA_GFX12_CHUNK=16 --prefill 6"
$B p3_dec_old $C $OLD $L
$B p3_dec_new $C $L
$B p3_dec_p6old $C $P6 $OLD $L
$B p3_dec_p6new $C $P6 $L
CB="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
$B p3_c128_old $CB $OLD $L
$B p3_c128_new $CB $L
python3 - <<'PY'
import json
for f in ["p3_dec_old","p3_dec_new","p3_dec_p6old","p3_dec_p6new","p3_c128_old","p3_c128_new"]:
    d=json.load(open(f"results/{f}.json"))
    print(f, "vram", d.get("vram_free_mib"), "dec_ms_win", d.get("dec_ms_win"), "pf_tps", d.get("pf_tps"),
          [(r["tps"], r["sclk"], r["phases"].get("qsa select")) for r in d["prefill"]])
PY
echo QUEUE_P3J DONE
