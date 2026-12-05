#!/bin/bash
# STRATA_PF_SKIPQ=1 (no int8 activations in the layers whose experts all take the FP16 kernel), on top of the prefill
# opt-ins: the 128K logits against p3_c1 byte for byte, and the speed of an empty conversation's 18K against p3_e18_c1
cd "$(dirname "$0")"
until grep -q "QUEUE_P3C DONE" results_queue_p3c.txt; do sleep 10; done
P6="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2 --env STRATA_HC_COMBFUSE=1"
python3 -I kl_first.py run p3_skipq --base 128 $P6 --env STRATA_PF_SKIPQ=1
grep -c "STRATA_PF_SKIPQ=1 skipped" ~/.local/state/strata/launch/q38fn.engine.log
same=0; for i in 0 1 2 3 4 5 6 7; do cmp -s results/kl_p3_c1/first.$i results/kl_p3_skipq/first.$i && same=$((same+1)); done; echo "bytes p3_c1 vs p3_skipq: $same/8 identical ($(ls results/kl_p3_c1 | grep -c first) / $(ls results/kl_p3_skipq | grep -c first) dumps)"
python3 -I bench.py p3_e18_skipq --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 6 $P6 --env STRATA_PF_SKIPQ=1 -- --set conversation-spill-mib=0
python3 - <<'PY'
import json
for f in ["p3_e18_c1","p3_e18_skipq"]:
    d=json.load(open(f"results/{f}.json"))
    print(f, "pf_tps", d.get("pf_tps"), [(r["tps"], r["sclk"], r["gpu_ms"]) for r in d["prefill"]])
PY
echo QUEUE_P3D DONE
