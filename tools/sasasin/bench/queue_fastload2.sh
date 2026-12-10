#!/bin/bash
# sasasin FASTLOAD as a gfx12 default (2026-12-05): the default start against STRATA_SASASIN_FASTLOAD=0 on the same engine:
# 128K first-token logits (byte for byte), 18K prefill, 18K on 128K, decode, and the start time with the default.
set -u
cd "$(dirname "$0")"
python3 kl_first.py run fl2off --base 128 --env STRATA_SASASIN_FASTLOAD=0 > results/q_fastload2_kl0.txt 2>&1
python3 kl_first.py run fl2on --base 128 > results/q_fastload2_kl1.txt 2>&1
python3 kl_first.py compare fl2off fl2on > results/q_fastload2_klcmp.txt 2>&1
for f in results/kl_fl2off/first.*; do cmp -s "$f" "results/kl_fl2on/$(basename "$f")" && echo "same $(basename "$f")" || echo "DIFF $(basename "$f")"; done >> results/q_fastload2_klcmp.txt
python3 bench.py fl2_off.$RANDOM --env STRATA_SASASIN_FASTLOAD=0 >> results/q_fastload2_bench.txt 2>&1
python3 bench.py fl2_on.$RANDOM >> results/q_fastload2_bench.txt 2>&1
python3 bench.py fl2_off128.$RANDOM --base 128 --no-decode --env STRATA_SASASIN_FASTLOAD=0 >> results/q_fastload2_bench.txt 2>&1
python3 bench.py fl2_on128.$RANDOM --base 128 --no-decode >> results/q_fastload2_bench.txt 2>&1
for i in 1 2 3; do python3 startup.py final_on$i >/dev/null 2>&1; done
echo done >> results/q_fastload2_bench.txt
