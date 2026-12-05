#!/bin/bash
# An empty conversation's 18K again without the decode runs before it (queue_p3j's came up in the slow state), twice each
cd "$(dirname "$0")"
OLD="--env STRATA_TOPK_BATCH=2 --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_SKIPQ=0 --env STRATA_TOPK_DECODE_GATHER=0"
P6="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6"
for r in a b; do
$B p3_e_old$r $C $OLD $L; $B p3_e_new$r $C $L
$B p3_e_p6old$r $C $P6 $OLD $L; $B p3_e_p6new$r $C $P6 $L
done
python3 - <<'PY'
import json
for r in "ab":
    for f in ["p3_e_old","p3_e_new","p3_e_p6old","p3_e_p6new"]:
        d=json.load(open(f"results/{f}{r}.json"))
        print(f+r, "pf_tps", d.get("pf_tps"), [(r2["tps"], r2["sclk"]) for r2 in d["prefill"]])
PY
echo QUEUE_P3K DONE
