#!/bin/bash
# build gemmb against the engine's libraries (build-rdna4-pf)
S=$(cd "$(dirname "$0")" && pwd)   # gemmb.cu next to this script; the binary lands here too
cd /home/sasasin/src/github.com/Niko1221/Strata/build-rdna4-pf/engine
FL=CMakeFiles/hip_gr_upmix_parity.dir/flags.make
LINK=$(cat CMakeFiles/hip_gr_upmix_parity.dir/link.txt | sed 's/^[^ ]* //' | sed 's/ -o [^ ]*//' | sed 's/CMakeFiles\/hip_gr_upmix_parity.dir\/[^ ]*\.o//g')
/opt/rocm/llvm/bin/clang++ -x hip $(grep HIP_DEFINES $FL | cut -d= -f2-) $(grep HIP_INCLUDES $FL | cut -d= -f2-) -I../../engine/src/prefill $(grep HIP_FLAGS $FL | cut -d= -f2- | sed 's/-Wall -Wextra//') ${EXTRA:-} -c $S/gemmb.cu -o $S/gemmb.o 2>&1 | grep -E "error" | head
/opt/rocm/llvm/bin/clang++ $S/gemmb.o $LINK -o $S/gemmb 2>&1 | grep -E "error|undefined" | head -3
