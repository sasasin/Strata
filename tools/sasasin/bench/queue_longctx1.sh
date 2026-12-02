#!/bin/bash
# the everyday opt-in set on / off: the long-context task suites (longctx_tasks.py), two starts of each arm in the order
# off on on off, then the MTP acceptance (bench.py; the arm through `--set`, which the preset does not override)
cd "$(dirname "$0")"
for t in off1 on1 on2 off2; do
  uv run -q longctx_tasks.py run lc_$t --arm ${t%?} 2>&1 || echo "FAILED lc_$t"
done
for t in off1:0 on1:1 on2:1 off2:0; do
  n=${t%%:*} v=${t##*:}
  python3 -I bench.py mtp2_$n --prefill 0 --greedy -- --set expert-cache=8700 --set conversation-spill-mib=0 \
    --set STRATA_SASASIN_OPTIN=$v --set STRATA_VERIFY_DEVICE_HITS=$v | tail -1
  for p in $(pgrep -f "^/.*components/engine.*strata --serve"); do tr '\0' '\n' < /proc/$p/environ | grep STRATA_SASASIN_OPTIN; done
done
strata launch --stop --preset Q38FN > /dev/null 2>&1; sleep 8
timeout 1500 strata launch --preset Q38FN --no-tui --drafting auto > /dev/null 2>&1; echo "daily server: exit $?"
echo QUEUE_LONGCTX1 DONE
