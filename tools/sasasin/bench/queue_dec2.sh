#!/bin/bash
# the six decode switches of 2026-12-01 in the gfx12 exact defaults: conditions 2 and 3 of the README's default-on rule,
# on the everyday set (STRATA_SASASIN_OPTIN=1), the same engine with the six off (OFF) and as built (ON), alternately
cd "$(dirname "$0")"
OFF="--env STRATA_SASASIN_ROUTE_V4=0 --env STRATA_GR_Q32_TSUM=0 --env STRATA_SASASIN_SHFUSE=0 --env STRATA_SASASIN_PAIR2=0 --env STRATA_SASASIN_SHQ=0 --env STRATA_SASASIN_GU_GRID=0"
ON="--env STRATA_SASASIN_OPTIN=1"
K="python3 -I kl_first.py"
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16"
L="-- --set conversation-spill-mib=0"
echo "engine $(strata components engines 2>&1 | grep 'in use' | awk '{print $1}') commit $(git rev-parse --short HEAD)"
# 2: the first-token logits on 128K, byte for byte
$K run d2_off128 --base 128 $ON $OFF
$K run d2_on128 --base 128 $ON
grep "exact extra switches on" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
$K compare d2_off128 d2_on128
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','pf_tps')})
for r in d['prefill']: print('$1', r['tps'], r.get('ctx'), r['gpu_ms'], r['sclk'])"; }
# 3: the empty conversation's 18K (with decode windows and VRAM), and the 18K on 128K, alternately twice
for i in a b; do
  $B d2_e_off$i $C $ON $OFF --prefill 4 $L; show d2_e_off$i
  $B d2_e_on$i $C $ON --prefill 4 $L; show d2_e_on$i
done
for i in a b; do
  $B d2_c_off$i $C $ON $OFF --no-decode --prefill 3 --base 128 $L; show d2_c_off$i
  $B d2_c_on$i $C $ON --no-decode --prefill 3 --base 128 $L; show d2_c_on$i
done
echo QUEUE_DEC2 DONE
