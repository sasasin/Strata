#!/bin/bash
# the gfx12 defaults STRATA_TOPK_BATCH=4 STRATA_TOPK_GMAX=1, started with no switches: logits on 128K against the old
# default (s128_b3), the 18K on 128K, an empty conversation's 18K with decode windows, parity.sh
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | grep -E "is added|refus|error"
python3 -I kl_first.py run s128_def --base 128
python3 -I kl_first.py compare s128_b3 s128_def
grep "exact extra switches" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
B="python3 -I bench.py"
L="-- --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d[k] for k in ('vram_free_mib','dec_tps','dec_ms_win','pf_tps')})
for r in d['prefill']: print('$1', r['tps'], r.get('ctx'), r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
$B sel5_c128 --env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128 $L; show sel5_c128
$B sel5_e --env STRATA_GFX12_CHUNK=16 --prefill 6 $L --set spec-min-p=0; show sel5_e
(cd "$SRC" && tools/sasasin/parity.sh 2>&1 | tail -5)
echo QUEUE_SEL5 DONE
