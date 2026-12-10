#!/bin/bash
# ROC_ACTIVE_WAIT_TIMEOUT=1000 and HIPBLASLT_TUNING_USER_MAX_WORKSPACE=268435456 on 0.1.70.20261201002108 with the Q38FN
# preset (STRATA_SASASIN_OPTIN=1 in it): none / R / W / R+W, an empty conversation's 18K with decode windows and VRAM
# (alternately, twice), the 18K on 128K (alternately, once), the first logits on 128K (R+W against none)
cd "$(dirname "$0")"
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
strata components use 0.1.70.20261201002108 2>&1 | tail -1
N=""
R="--env ROC_ACTIVE_WAIT_TIMEOUT=1000"
W="--env HIPBLASLT_TUNING_USER_MAX_WORKSPACE=268435456"
RW="$R $W"
C="--env STRATA_GFX12_CHUNK=16"
L="-- --set conversation-spill-mib=0"
B="python3 -I bench.py"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc','pf_tps')})
for r in d['prefill']: print('$1', r['tps'], r.get('ctx'), r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
for i in a b; do
  for c in N R W RW; do $B ev_e_$c$i $C ${!c} --prefill 4 $L; show ev_e_$c$i; done
done
for c in N R W RW; do $B ev_c_$c $C ${!c} --no-decode --prefill 3 --base 128 $L; show ev_c_$c; done
K="python3 -I kl_first.py"
$K run ev_N128 --base 128
$K run ev_RW128 --base 128 $RW
$K compare ev_N128 ev_RW128
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
echo QUEUE_ENV1 DONE
