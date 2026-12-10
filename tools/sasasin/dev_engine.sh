#!/bin/bash
# sasasin: put a staged engine build into its own components folder under a made-up 4-part version, so an experiment
# never replaces the daily engine.  `strata components add-build` names a folder by the first 4 parts of `strata
# --version`, and the daily build's 0.1.74.2.<stamp> already holds 0.1.74.2.
#
#   tools/sasasin/dev_engine.sh STAGE_DIR VERSION [--use]
#     STAGE_DIR  a folder build_engine.sh staged (build-rdna4/stage/<ver>)
#     VERSION    the folder's version, e.g. 0.1.74.91 (folder <VERSION>-linux-x86_64-hip-local)
#     --use      `strata components use VERSION` afterwards (nothing must be serving)
# The picture readers are copied from STAGE, DAILY, or the newest installed engine folder that carries them.
set -eu -o pipefail
STAGE=$(cd "$1" && pwd); VER=$2; USE=${3:-}
ROOT=${STRATA_COMPONENTS_DIR:-$HOME/.local/share/strata/components}/engine
DAILY=${DAILY:-}                                             # optional override folder for picture readers
DST=$ROOT/$VER-linux-x86_64-hip-local

find_reader() {
  local name="$1"
  if [ -f "$STAGE/$name" ]; then
    printf '%s\n' "$STAGE/$name"
    return 0
  fi
  if [ -n "$DAILY" ] && [ -f "$DAILY/$name" ]; then
    printf '%s\n' "$DAILY/$name"
    return 0
  fi
  if [ -d "$ROOT" ]; then
    local cand
    while IFS= read -r cand; do
      [ -n "$cand" ] && [ -f "$cand/$name" ] && { printf '%s\n' "$cand/$name"; return 0; }
    done < <(find "$ROOT" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -Vr)
  fi
  return 1
}

TMP=$(mktemp -d "${TMPDIR:-/tmp}/dev-engine-readers.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
for f in strata-vision strata-vision-hip; do
  if src=$(find_reader "$f"); then
    cp -p "$src" "$TMP/$f"
    if [ "$(dirname "$src")" != "$STAGE" ]; then
      echo "dev_engine.sh: copied $f from $(dirname "$src")"
    fi
  else
    echo "WARNING: $f not found in $STAGE or $ROOT; pictures will be unavailable" >&2
  fi
done

rm -rf "$DST"; mkdir -p "$DST"
cp "$STAGE/strata" "$STAGE/BUILD.json" "$DST/"
for f in strata-vision strata-vision-hip; do
  [ -f "$TMP/$f" ] && cp -p "$TMP/$f" "$DST/$f"
done
for f in "$STAGE"/*.txt; do [ -f "$f" ] && cp "$f" "$DST/"; done
python3 - "$DST" "$VER" <<'EOF'
import hashlib, json, sys
from pathlib import Path
d, ver = Path(sys.argv[1]), sys.argv[2]
build = json.loads((d / "BUILD.json").read_text())
files = []
for p in sorted(d.iterdir()):
    if p.name == "engine-component.json" or not p.is_file():
        continue
    files.append({"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size})
files.sort(key=lambda f: f["path"] != "strata")
m = {"schema_version": 2, "id": "strata-engine", "name": "strata-engine", "version": ver, "platform": "linux-x86_64",
     "backend": "hip", "archs": build.get("archs", ["gfx1201"]), "min_driver": {}, "build_id": "local:" + build.get("source", "dev"),
     "min_runtime": None, "entrypoint": "strata", "files": files, "signature": None, "local": True,
     "notes": "sasasin dev build " + build.get("version", "") + " (tools/sasasin/dev_engine.sh); not signed by Strata"}
(d / "engine-component.json").write_text(json.dumps(m, indent=1) + "\n")
print(f"{d}: {build.get('version')} as {ver}")
EOF
if [ "$USE" = "--use" ]; then strata components use "$VER" | tail -2; fi
