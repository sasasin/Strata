#!/bin/bash
# sasasin FASTLOAD (2026-12-05): the start's changes against the old start on the same engine: 128K first-token logits
# (must be byte for byte the same) and the 18K prefill / decode speed.
set -u
cd "$(dirname "$0")"
for a in 0 1; do
  python3 kl_first.py run fload$a --base 128 --env STRATA_SASASIN_FASTLOAD=$a > results/q_fastload1_kl$a.txt 2>&1
done
python3 kl_first.py compare fload0 fload1 > results/q_fastload1_klcmp.txt 2>&1
for a in 0 1 0 1; do
  python3 bench.py fload_b$a.$RANDOM --env STRATA_SASASIN_FASTLOAD=$a >> results/q_fastload1_bench.txt 2>&1
done
