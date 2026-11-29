#!/bin/bash
# STRATA_TOPK_GMAX=1 (the scorer's group maxima: the top-k reads ~1/8 of the scores) over STRATA_TOPK_BATCH=4: first logits
# on 128K against the default (s128_b3), the 18K on 128K and on 256K, and with the opt-in scorer (TERMS=1 QT=2)
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | tail -1
K="python3 -I kl_first.py"
G="--env STRATA_TOPK_BATCH=4 --env STRATA_TOPK_GMAX=1"
$K run s128_b4g --base 128 $G
$K compare s128_b3 s128_b4g
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3"
L="-- --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
for r in d['prefill']: print('$1', r['tps'], r['ctx'], r['fresh'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
Q="--env STRATA_SELECT_TERMS=1 --env STRATA_SELECT_QT=2"
for i in a b; do
  $B sel_c128_b4g$i $C --base 128 $G $L; show sel_c128_b4g$i
  $B sel2_c128_b4$i $C --base 128 --env STRATA_TOPK_BATCH=4 $L; show sel2_c128_b4$i
done
$B sel_c128_q2b3 $C --base 128 $Q $L; show sel_c128_q2b3
$B sel_c128_q2b4g $C --base 128 $Q $G $L; show sel_c128_q2b4g
$B sel_c256_b3 $C --base 256 $L; show sel_c256_b3
$B sel_c256_b4 $C --base 256 --env STRATA_TOPK_BATCH=4 $L; show sel_c256_b4
$B sel_c256_b4g $C --base 256 $G $L; show sel_c256_b4g
echo QUEUE_SEL2 DONE
