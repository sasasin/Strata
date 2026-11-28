#!/bin/bash
# sasasin-linux-x86_64-hip-rdna4: build the engine (and both picture readers) for this PC's R9700 (gfx1201) with the system
# ROCm, stage it as a folder `strata components add-build` takes, and (ADD=1) add it.
#
# The version is <upstream version>.<YYYYMMDDhhmmss> (engine/CMakeLists.txt STRATA_VERSION_SUFFIX), so every build gets
# its own components folder: <version>-linux-x86_64-hip-local.
#
# Settings (environment variables):
#   ROCM=/opt/rocm          the ROCm to build with and to load at run time (the binaries get RUNPATH $ORIGIN:$ROCM/lib)
#   ARCHS=gfx1201           the GPU code objects
#   WORK=<checkout>/build-rdna4   build folders (kept between builds: only what changed is compiled again)
#   JOBS=12                 parallel compile jobs
#   STAMP=<YYYYMMDDhhmmss>  the version suffix (default: now)
#   ADD=1                   run `strata components add-build` on the staged folder at the end
#   VISION=0                skip the two picture readers (the engine only)
set -eu -o pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd)
ROCM=${ROCM:-/opt/rocm}
ARCHS=${ARCHS:-gfx1201}
WORK=${WORK:-$SRC/build-rdna4}
JOBS=${JOBS:-12}
STAMP=${STAMP:-$(date +%Y%m%d%H%M%S)}
BASE=$(sed -n 's/^project(strata VERSION \([0-9.]*\) .*/\1/p' "$SRC/engine/CMakeLists.txt")
[ -n "$BASE" ] || { echo "no project(strata VERSION ...) in engine/CMakeLists.txt" >&2; exit 1; }
VER=$BASE.$STAMP
COMMIT=$(git -C "$SRC" rev-parse --short=12 HEAD)
DIRTY=$(git -C "$SRC" status --porcelain --untracked-files=no | grep -q . && echo "+dirty" || true)
STAGE=$WORK/stage/$VER
ROCMVER=$(cat "$ROCM/.info/version" 2>/dev/null || basename "$(dirname "$(readlink -f "$ROCM/lib")")")
mkdir -p "$WORK"
LOG=$WORK/build-$VER.log
echo "building $VER from $COMMIT$DIRTY with $ROCM ($ARCHS); log: $LOG"

export HIP_PLATFORM=amd ROCM_PATH=$ROCM HIP_PATH=$ROCM
HIPDEFS=(-DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM" "-DCMAKE_PREFIX_PATH=$ROCM"
         "-DCMAKE_HIP_ARCHITECTURES=$ARCHS")
LINK="-Wl,--enable-new-dtags -Wl,-rpath,$ROCM/lib -Wl,--build-id=sha1"

{
  # the engine: the same switches as the release build (tools/packaging/build_hip_linux.sh), RUNPATH $ORIGIN then the system ROCm
  cmake -S "$SRC/engine" -B "$WORK/engine" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
    -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON "${HIPDEFS[@]}" "-DSTRATA_VERSION_SUFFIX=.$STAMP" \
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,\$ORIGIN $LINK"
  cmake --build "$WORK/engine" --target strata -j "$JOBS"
  if [ "${VISION:-1}" = 1 ]; then
    cmake -S "$SRC/terminal/tools/vision" -B "$WORK/vision-cpu" -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE=ON
    cmake --build "$WORK/vision-cpu" --target strata-vision -j "$JOBS"
    cmake -S "$SRC/terminal/tools/vision" -B "$WORK/vision-hip" -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_HIP=ON \
      "-DSTRATA_VISION_HIP_ARCHS=$ARCHS" -DSTRATA_PORTABLE=ON "${HIPDEFS[@]}" "-DCMAKE_EXE_LINKER_FLAGS=$LINK"
    cmake --build "$WORK/vision-hip" --target strata-vision -j "$JOBS"
  fi
} > "$LOG" 2>&1 || { echo "build failed; the end of $LOG:" >&2; tail -30 "$LOG" >&2; exit 1; }

rm -rf "$STAGE"; mkdir -p "$STAGE"
cp "$WORK/engine/strata" "$STAGE/"
ARCHJSON=$(for a in ${ARCHS//;/ }; do printf '"%s", ' "$a"; done | sed 's/, $//')
VISIONJSON=""
if [ "${VISION:-1}" = 1 ]; then
  cp "$WORK/vision-cpu/bin/strata-vision" "$WORK/vision-hip/bin/strata-vision-hip" "$STAGE/"
  VISIONJSON=", \"vision\": \"gpu\", \"vision_cpu\": \"strata-vision\", \"vision_gpu\": \"strata-vision-hip\", \"vision_archs\": [$ARCHJSON]"
fi
cat > "$STAGE/BUILD.json" <<EOJ
{"version": "$VER", "backend": "hip", "source": "sasasin-linux-x86_64-hip-rdna4 $COMMIT$DIRTY", "variant": "rdna4", "archs": [$ARCHJSON], "rocm": "system $ROCM $ROCMVER", "portable": true$VISIONJSON}
EOJ
# the hipBLASLt tuning tables of terminal/tools/hip that match this ROCm's hipBLASLt (architecture and version) into tuning/,
# as the release build does (tools/packaging/stage_tuning.py); the engine reads them on gfx12 with STRATA_HIPBLASLT_TABLE=on
python3 "$SRC/tools/packaging/stage_tuning.py" --stage "$STAGE" --archs "${ARCHS//;/ }" --rocm "$ROCM" | tail -1
got=$("$STAGE/strata" --version 2>&1 | head -1)
echo "staged $STAGE: $got"
case "$got" in *"$VER"*) ;; *) echo "strata --version does not print $VER" >&2; exit 1 ;; esac
for f in "$STAGE"/strata*; do echo "  $(basename "$f") RUNPATH: $(readelf -d "$f" | sed -n 's/.*R\(UN\)\?PATH.*\[\(.*\)\]/\2/p')"; done
if [ "${ADD:-0}" = 1 ]; then
  strata components add-build "$STAGE"
fi
