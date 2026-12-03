#!/bin/bash
# prefill10x round 1: the two exact changes (STRATA_PA_XV, STRATA_GFX12_RING_BIG) off and on in the same engine, the everyday
# Q38FN preset: 128K first-token logits (byte check), then the empty-conversation 18K, the 18K on 128K and decode ms/window
# (off on on off), the expert cache fixed at 8700 and no spill.
cd "$(dirname "$0")"
OFF="--env STRATA_PA_XV=0 --env STRATA_GFX12_RING_BIG=0"
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['engine'].split('/')[-2], {k:d.get(k) for k in ('vram_free_mib','dec_tps','dec_ms_win','dec_acc','pf_tps')}, [r['tps'] for r in d.get('prefill',[])])" || echo "FAILED $1"; }
python3 -I kl_first.py run p10a_c128_off --base 128 $OFF
python3 -I kl_first.py run p10a_c128_on --base 128
python3 -I kl_first.py compare p10a_c128_off p10a_c128_on
for t in off1 on1 on2 off2; do
  case $t in off*) E="$OFF" ;; *) E="" ;; esac
  python3 -I bench.py p10a_e_$t $E --prefill 7 $L > /dev/null; show p10a_e_$t
  python3 -I bench.py p10a_c_$t $E --no-decode --prefill 3 --base 128 $L > /dev/null; show p10a_c_$t
done
echo QUEUE_P10A DONE
