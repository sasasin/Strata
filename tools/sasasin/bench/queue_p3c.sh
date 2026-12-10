#!/bin/bash
# STRATA_HC_COMBFUSE=2 (1,024 threads a token): the bit check against the unfused kernels, then speed and the 128K logits
# against COMBFUSE=1, both on top of the prefill opt-ins (the fused combine acts only with FP16 expert rows)
cd "$(dirname "$0")"
until grep -q "QUEUE_P3B DONE" results_queue_p3b.txt; do sleep 10; done
P6="STRATA_HC_UPMIX=1 STRATA_PF_F16=2 STRATA_PF_DM16=1 STRATA_PA_FAST=1 STRATA_HC_INJFUSE=1 STRATA_PF_GEMM=1 STRATA_PF_GEMM_WIDE=2"
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
env $P6 STRATA_HC_COMBFUSE=2 STRATA_HC_COMBFUSE_CHECK=6 STRATA_GFX12_CHUNK=16 timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto --set conversation-spill-mib=0 > /dev/null 2>&1
python3 -I -c "
import sys; sys.path.insert(0,'.'); import bench
bench.ask(open('prompt_18k.txt').read(), 1)"
grep "COMBFUSE_CHECK" ~/.local/state/strata/launch/q38fn.engine.log | tail -6
E6=""; for kv in $P6; do E6="$E6 --env $kv"; done
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
$B p3_e18_c1 --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 $E6 --env STRATA_HC_COMBFUSE=1 $L
$B p3_e18_c2 --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 $E6 --env STRATA_HC_COMBFUSE=2 $L
python3 -I kl_first.py run p3_c1 --base 128 $E6 --env STRATA_HC_COMBFUSE=1
python3 -I kl_first.py run p3_c2 --base 128 $E6 --env STRATA_HC_COMBFUSE=2
same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_p3_c1/first.$i results/kl_p3_c2/first.$i && same=$((same+1)); done; echo "bytes p3_c1 vs p3_c2: $same/8 identical ($(ls results/kl_p3_c1 | grep -c first) / $(ls results/kl_p3_c2 | grep -c first) dumps)"
python3 - <<'PY'
import json
for f in ["p3_e18_c1","p3_e18_c2"]:
    d=json.load(open(f"results/{f}.json"))
    print(f, "pf_tps", d.get("pf_tps"), [(r["tps"], r["sclk"], r["phases"].get("hc write"), r["phases"].get("combine")) for r in d["prefill"]])
PY
echo QUEUE_P3C DONE
