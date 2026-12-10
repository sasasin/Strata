#!/bin/bash
# The baseline after the rebase onto 0.1.71 (daily build 0.1.70.20261129185536): 18K on a cached 128K context, the default
# (with its gfx12 exact defaults) and the best opt-ins with the selection switches; an empty conversation's 18K, default
cd "$(dirname "$0")"
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
PB="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2 --env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2"
CB="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
$B p3_c128_def $CB $L
$B p3_c128_best $CB $PB $L
$B p3_e18_def --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 $L
python3 - <<'PY'
import json
for f in ["p3_c128_def","p3_c128_best","p3_e18_def"]:
    d=json.load(open(f"results/{f}.json"))
    print(f, d["engine"].split("/")[-2], "pf_tps", d.get("pf_tps"), [(r["tps"], r["sclk"], r["phases"].get("qsa select")) for r in d["prefill"]])
PY
echo QUEUE_P3A DONE
