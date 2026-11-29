#!/bin/bash
# STRATA_PF_GEMM_SMALL=1 (the gfx12 WMMA kernel on the GEMM shapes where hipBLASLt loses): kernel traces of one 18K
# prompt with and without it, speed (empty 18K, 18K on 128K), first-token KL on 128K
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
S=/tmp/claude-1000/-home-sasasin-src-github-com-Niko1221-Strata/b5893f61-29cd-4e37-94c5-f831ab2ae177/scratchpad
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
go() { strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
  env "$@" STRATA_GFX12_CHUNK=16 ROCP_TOOL_ATTACH=1 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
  python3 -I -c "
import sys; sys.path.insert(0,'.'); import bench
bench.ask('warm up '+open('prompt_18k.txt').read()[:4000], 1)"; }
go STRATA_X=0; ./trace_prefill.sh $S/trg_def 15000 > /dev/null
go STRATA_PF_GEMM_SMALL=1; ./trace_prefill.sh $S/trg_small 15000 > /dev/null
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
for r in a b; do
$B g2_e_def$r --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 $L
$B g2_e_small$r --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 --env STRATA_PF_GEMM_SMALL=1 $L
done
$B g2_c128_def --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128 $L
$B g2_c128_small --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128 --env STRATA_PF_GEMM_SMALL=1 $L
python3 -I kl_first.py run g2_def --base 128
python3 -I kl_first.py run g2_small --base 128 --env STRATA_PF_GEMM_SMALL=1
python3 -I kl_first.py compare g2_def g2_small
python3 - <<'PY'
import json
for f in ["g2_e_defa","g2_e_smalla","g2_e_defb","g2_e_smallb","g2_c128_def","g2_c128_small"]:
    d=json.load(open(f"results/{f}.json"))
    print(f, "pf_tps", d.get("pf_tps"), [(r["tps"], r["sclk"], r["gpu_ms"]) for r in d["prefill"]])
PY
echo QUEUE_G2 DONE
