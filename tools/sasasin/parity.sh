#!/bin/bash
# the sasasin-rdna4 GPU parity checks (bitwise against the upstream paths): build them in build-rdna4/engine and run them
set -eu
SRC=$(cd "$(dirname "$0")/../.." && pwd)
B=${WORK:-$SRC/build-rdna4}/engine
cmake -S "$SRC/engine" -B "$B" -DSTRATA_SASASIN_TESTS=ON > /dev/null
cmake --build "$B" --target route_publish_parity rope_parity shfuse_parity fused_gr_bench -j "${JOBS:-8}" > "$B/../parity-build.log" 2>&1 || { tail -30 "$B/../parity-build.log"; exit 1; }
STRATA_SASASIN_ROUTE_V4=1 "$B/route_publish_parity"
"$B/rope_parity" --selftest | tail -3   # check 6: the fused per-head RMSNorm + rope (STRATA_NORM_ROPE, on by default here)
STRATA_TSUM=1 STRATA_SMALL_UNR=3 STRATA_SASASIN_PAIR2=1 "$B/shfuse_parity"   # STRATA_SASASIN_SHFUSE: the shared expert's fusions against the launches they replace
# STRATA_GR_Q32_TSUM: the HC up read with the transposed butterfly against the T butterflies (same output hash), and the
# read's q8_1 image of mixed against native_quantize_q8_1 (STRATA_SASASIN_SHQ)
hc() { STRATA_TSUM=1 STRATA_GR_Q32_G=2 STRATA_GR_Q8_PFS=1 STRATA_BENCH_QMIXED=1 STRATA_GR_Q32_TSUM=$1 "$B/fused_gr_bench" 20 1 8 4 2>&1; }
a=$(hc 0 | grep "COLD.*fast 2" | awk '{print $NF}'); b=$(hc 1 | grep "COLD.*fast 2" | awk '{print $NF}')
[ -n "$a" ] && [ "$a" = "$b" ] && echo "gr_up_q8_q32 tsum: T 1..8 same hashes" || { echo "gr_up_q8_q32 tsum: DIFFERENT"; exit 1; }
hc 1 | grep -c "same bytes" | grep -qx 8 && echo "HC q8_1 image: same bytes as native_quantize_q8_1 (T 1..8)" || { echo "HC q8_1 image: DIFFERENT"; exit 1; }
