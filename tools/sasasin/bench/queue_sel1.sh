#!/bin/bash
# STRATA_TOPK_BATCH=4 (block_topk_two_kernel: two reads of the scores) against the default (3): first logits on 128K
# (byte for byte), the 18K on 128K and on an empty conversation, decode windows
cd "$(dirname "$0")"
K="python3 -I kl_first.py"
$K run s128_b3 --base 128
$K run s128_b4 --base 128 --env STRATA_TOPK_BATCH=4
$K compare s128_b3 s128_b4
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16 --no-decode --prefill 3 --base 128"
L="-- --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
for r in d['prefill']: print('$1', r['tps'], r['ctx'], r['fresh'], r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})" 2>/dev/null || python3 -c "
import json; d=json.load(open('results/$1.json')); print('$1', {k:d[k] for k in ('pf_tps','dec_tps','dec_ms_win','vram_free_mib')})"; }
for i in a b; do
  $B sel_c128_b3$i $C $L; show sel_c128_b3$i
  $B sel_c128_b4$i $C --env STRATA_TOPK_BATCH=4 $L; show sel_c128_b4$i
done
E="--env STRATA_GFX12_CHUNK=16 --prefill 6"
for i in a b; do
  $B sel_e_b3$i $E $L --set spec-min-p=0; show sel_e_b3$i
  $B sel_e_b4$i $E --env STRATA_TOPK_BATCH=4 $L --set spec-min-p=0; show sel_e_b4$i
done
echo QUEUE_SEL1 DONE
