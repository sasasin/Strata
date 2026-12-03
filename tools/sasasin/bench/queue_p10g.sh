#!/bin/bash
# prefill10x round 4: STRATA_PF_ROCR_COPY=1 against the HIP copies over many starts (how often the slow state comes), the
# everyday preset with decode first (bench.py), chunk auto; then the 128K first-token logits with and without (byte check).
cd "$(dirname "$0")"
L="-- --set expert-cache=8700 --set conversation-spill-mib=0"
show() { python3 -c "
import json; d=json.load(open('results/$1.json'))
print('$1', d['chunk'], d.get('dec_ms_win'), [x['tps'] for x in d.get('prefill',[])], [x['phases'].get('gemm gate/up') for x in d.get('prefill',[])])" || echo "FAILED $1"; }
for t in h1 r1 h2 r2 h3 r3 h4 r4; do
  case $t in h*) E="" ;; r*) E="--env STRATA_PF_ROCR_COPY=1" ;; esac
  python3 -I bench.py p10g_$t $E --prefill 6 $L > /dev/null; show p10g_$t
done
python3 -I kl_first.py run p10g_c128_hip --base 128
python3 -I kl_first.py run p10g_c128_rocr --base 128 --env STRATA_PF_ROCR_COPY=1
python3 -I kl_first.py compare p10g_c128_hip p10g_c128_rocr
for f in results/kl_p10g_c128_hip/first.*; do cmp -s $f results/kl_p10g_c128_rocr/$(basename $f) && echo "same $(basename $f)" || echo "DIFF $(basename $f)"; done
journalctl --since "-3h" --no-pager 2>/dev/null | grep -ci "strata.*segfault"
echo QUEUE_P10G DONE
