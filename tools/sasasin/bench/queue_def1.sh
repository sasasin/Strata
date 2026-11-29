#!/bin/bash
# Default-on candidates (handoff policy): STRATA_TOPK_BATCH=2 on the default path, STRATA_HC_COMBFUSE=1 on top of the
# other opt-ins.  1) first-token logits on a 128K context, byte for byte; 2) 18K speed, empty and on 128K; 3) decode ms
# per window and VRAM free
cd "$(dirname "$0")"
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
P6="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
K="python3 -I kl_first.py"
$K run c128_def --base 128
$K run c128_def_tb2 --base 128 --env STRATA_TOPK_BATCH=2
$K run c128_b6 --base 128 $P6
$K compare c128_def c128_def_tb2
$K compare c128_b6 c128_best_a
for p in "c128_def c128_def_tb2" "c128_b6 c128_best_a"; do set -- $p; same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_$1/first.$i results/kl_$2/first.$i && same=$((same+1)); done; echo "bytes $1 vs $2: $same/8 files identical"; done
C="--env STRATA_GFX12_CHUNK=16"
$B def_dec $C --prefill 6 $L
$B def_tb2_dec $C --prefill 6 --env STRATA_TOPK_BATCH=2 $L
$B b6_dec $C --prefill 6 $P6 $L
$B b7_dec $C --prefill 6 $P6 --env STRATA_HC_COMBFUSE=1 $L
CB="$C --no-decode --prefill 3 --base 128"
$B c128s_def $CB $L
$B c128s_def_tb2 $CB --env STRATA_TOPK_BATCH=2 $L
$B c128s_b6 $CB $P6 $L
$B c128s_b7 $CB $P6 --env STRATA_HC_COMBFUSE=1 $L
python3 - <<'PY'
import json
for f in ["def_dec","def_tb2_dec","b6_dec","b7_dec","c128s_def","c128s_def_tb2","c128s_b6","c128s_b7"]:
    d=json.load(open(f"results/{f}.json"))
    pf=d.get("prefill",[])
    print(f, "vram_free", d.get("vram_free_mib"), "dec_ms_win", d.get("dec_ms_win"), "dec_tps", d.get("dec_tps"), "pf_tps", d.get("pf_tps"),
          "rows", [(r["tps"], r["sclk"], r["phases"].get("qsa select"), r["phases"].get("combine"), r["phases"].get("hc write")) for r in pf])
PY
echo QUEUE_DEF1 DONE
