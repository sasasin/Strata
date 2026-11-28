#!/bin/bash
# the sasasin-rdna4 GPU parity checks (bitwise against the upstream paths): build them in build-rdna4/engine and run them
set -eu
SRC=$(cd "$(dirname "$0")/../.." && pwd)
B=${WORK:-$SRC/build-rdna4}/engine
cmake -S "$SRC/engine" -B "$B" -DSTRATA_SASASIN_TESTS=ON > /dev/null
cmake --build "$B" --target route_publish_parity rope_parity -j "${JOBS:-8}" > "$B/../parity-build.log" 2>&1 || { tail -30 "$B/../parity-build.log"; exit 1; }
"$B/route_publish_parity"
"$B/rope_parity" --selftest | tail -3   # check 6: the fused per-head RMSNorm + rope (STRATA_NORM_ROPE, on by default here)
