#!/bin/bash
# the scorer's group-maxima code apart in a template (the default path's scorer as before) and the maxima at the end of
# each score row (no memory of their own): logits on 128K (the default and =4 + GMAX against s128_b3), the 18K on 128K
# (default, =4, =4 + GMAX, twice), the decode windows' top-k against the reference (STRATA_TOPK_DEBUG=1)
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | grep -E "is added|refus|error"
K="python3 -I kl_first.py"
G="--env STRATA_TOPK_BATCH=4 --env STRATA_TOPK_GMAX=1"
$K run s128_b3n --base 128
$K compare s128_b3 s128_b3n
$K run s128_b4g2 --base 128 $G
$K compare s128_b3 s128_b4g2
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
L="-- --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], 'vram_free', d['vram_free_mib'])
for r in d['prefill']: print('$1', r['tps'], r['ctx'], r['fresh'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
for i in a b; do
  $B sel4_b3$i $C $L; show sel4_b3$i
  $B sel4_b4$i $C --env STRATA_TOPK_BATCH=4 $L; show sel4_b4$i
  $B sel4_b4g$i $C $G $L; show sel4_b4g$i
done
C2="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 256"
for i in a b; do
  $B sel4_c256_b4$i $C2 --env STRATA_TOPK_BATCH=4 $L; show sel4_c256_b4$i
  $B sel4_c256_b4g$i $C2 $G $L; show sel4_c256_b4g$i
done
$B sel4_dbg $C $G --env STRATA_TOPK_DEBUG=1 $L; show sel4_dbg
grep "qsa topk debug" ~/.local/state/strata/launch/q38fn.engine.log | tail -3
echo QUEUE_SEL4 DONE
