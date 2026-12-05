#!/bin/bash
# queue_def1's runs that came up in the slow state, again (twice each)
cd "$(dirname "$0")"
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
P6="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
C="--env STRATA_GFX12_CHUNK=16"
CB="$C --no-decode --prefill 3 --base 128"
for r in a b; do
$B def_dec_$r $C --prefill 6 $L
$B b7_dec_$r $C --prefill 6 $P6 --env STRATA_HC_COMBFUSE=1 $L
$B c128s_def_tb2_$r $CB --env STRATA_TOPK_BATCH=2 $L
done
python3 - <<'PY'
import json
for f in ["def_dec_a","def_dec_b","b7_dec_a","b7_dec_b","c128s_def_tb2_a","c128s_def_tb2_b"]:
    d=json.load(open(f"results/{f}.json"))
    pf=d.get("prefill",[])
    print(f, "vram_free", d.get("vram_free_mib"), "dec_ms_win", d.get("dec_ms_win"), "pf_tps", d.get("pf_tps"),
          "rows", [(r["tps"], r["sclk"], r["phases"].get("qsa select"), r["phases"].get("combine"), r["phases"].get("hc write")) for r in pf])
PY
echo QUEUE_DEF2 DONE
