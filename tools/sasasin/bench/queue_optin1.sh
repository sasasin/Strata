#!/bin/bash
# STRATA_SASASIN_OPTIN=1 (the everyday opt-in set in one switch) against the plain engine (no switch), both on the Q38FN
# preset (--pcie-frac 0 --adapt-async 0 --spec-min-p 0 there): first-token KL on 128K and on an empty conversation
# (the set, and the set without STRATA_PF_GEMM_SMALL), an empty conversation's 18K with decode windows and VRAM/RAM
# (alternately, twice), the 18K on 128K (alternately, twice)
cd "$(dirname "$0")"
SRC=$(cd ../../.. && pwd)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 5
(cd "$SRC" && WORK=$SRC/build-rdna4-pfe JOBS=12 VISION=0 tools/sasasin/build_engine.sh 2>&1 | grep -E "^staged|failed|error")
V=$(ls -t "$SRC/build-rdna4-pfe/stage" | head -1)
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3
strata components add-build "$SRC/build-rdna4-pfe/stage/$V" 2>&1 | grep -E "is added|refus|error"
echo "engine $V commit $(git -C "$SRC" rev-parse --short HEAD)"
ON="--env STRATA_SASASIN_OPTIN=1"
NS="--env STRATA_SASASIN_OPTIN=1 --env STRATA_PF_GEMM_SMALL=0"
K="python3 -I kl_first.py"
$K run o1_plain128 --base 128
$K run o1_on128 --base 128 $ON
grep "SASASIN_OPTIN=1 turns on" ~/.local/state/strata/launch/q38fn.engine.log | tail -1
$K run o1_ns128 --base 128 $NS
$K compare o1_plain128 o1_on128 o1_ns128
$K run o1_plain0
$K run o1_on0 $ON
$K run o1_ns0 $NS
$K run o1_plain0b
$K compare o1_plain0 o1_on0 o1_ns0 o1_plain0b
B="python3 -I bench.py"
C="--env STRATA_GFX12_CHUNK=16"
L="-- --set conversation-spill-mib=0"
ram() { ps -eo rss,args | awk '/--native/ && !/awk/ {s+=$1} END {print "'$1' engine RSS", int(s/1024), "MiB"}'; free -m | awk '/Mem:/ {print "'$1' RAM used", $3, "MiB"}'; }
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc','pf_tps')})
for r in d['prefill']: print('$1', r['tps'], r.get('ctx'), r['gpu_ms'], r['sclk'], {k:r['phases'].get(k) for k in ('qsa select','qsa attn','gemm gate/up')})"; }
for i in a b; do
  $B o1_e_plain$i $C --prefill 4 $L; show o1_e_plain$i; ram o1_e_plain$i
  $B o1_e_on$i $C $ON --prefill 4 $L; show o1_e_on$i; ram o1_e_on$i
done
for i in a b; do
  $B o1_c_plain$i $C --no-decode --prefill 3 --base 128 $L; show o1_c_plain$i
  $B o1_c_on$i $C $ON --no-decode --prefill 3 --base 128 $L; show o1_c_on$i
done
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 3; strata components use 0.1.70.20261130135640 2>&1 | tail -1
echo QUEUE_OPTIN1 DONE
