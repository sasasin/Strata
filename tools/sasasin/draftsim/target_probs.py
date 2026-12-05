#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["regex", "numpy"]
# ///
"""The verifier's own probabilities on the text of a draft trace (step 1 of the MTP acceptance study).

A trace from collect.py holds each request's prompt ids and its greedy text (the committed tokens).  This reads every
request's prompt + text once more through the verify windows (teacher-forced, quant_quality.py run on the Q38FN preset's
engine, as kl_decode.py does) and keeps the top-64 log-probs of each position, so miss.py can ask, where a draft missed,
how sure the verifier itself was.

    uv run tools/sasasin/draftsim/target_probs.py TRACE OUT.tsv --engine VER_OR_DIR [--skip-long N]

Every token costs about 7 ms (windows of 3); a trace of 41 requests with 8 long prompts is about 10 minutes.
TRACE and OUT hold this PC's own prompts: keep them in bench/results/ (git-ignored).  The running engine is stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
sys.path.insert(0, str(HERE))
import kl_decode as KD  # noqa: E402
import sim  # noqa: E402


def segments(trace: Path, skip_long: int) -> list[dict]:
    out = []
    for i, r in enumerate(sim.load(trace)):
        ids = r["prompt"] + r["g"]
        if len(r["win"]) < 5 or (skip_long and len(ids) > skip_long):
            continue
        out.append({"name": f"r{i}", "ids": ids, "prompt": len(r["prompt"]), "gen": len(r["g"])})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--slots", type=int, default=8700)
    ap.add_argument("--spec", type=int, default=3)
    ap.add_argument("--skip-long", type=int, default=0, help="leave out requests longer than N tokens")
    a = ap.parse_args()
    out = a.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    segs = segments(a.trace.resolve(), a.skip_long)
    seg_tokens = max(len(s["ids"]) for s in segs)
    ids_file = out.with_suffix(".ids.json")
    ids_file.write_text(json.dumps({"seg_tokens": seg_tokens,
                                    "segments": [{"name": s["name"], "ids": s["ids"]} for s in segs]}))
    out.with_suffix(".meta.json").write_text(json.dumps([{k: s[k] for k in ("name", "prompt", "gen")} for s in segs]))
    print(f"{len(segs)} requests, {sum(len(s['ids']) for s in segs)} tokens, longest {seg_tokens}", flush=True)
    e, ctl = KD.engine_dir(a.engine), KD.control_dir()
    wrap = out.parent / "engine.sh"
    wrap.write_text('#!/bin/bash\nexec "$KLD_ENGINE/strata" "$@" --kv int8\n')
    wrap.chmod(0o755)
    D = KD.D
    args = ["--pack", f"{D}/Strata-data/packs/unsloth-ud-iq2_xs",
            "--native", f"{D}/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf",
            "--expert-profile", f"{ctl}/data/expert-profile.bin", "--mtp", f"{D}/Strata-data/mtp/rt",
            "--rope-scaling", "yarn", "--rope-scale", "4", "--adapt-async", "0", "--aux-cpus", "auto", "--mmap-experts",
            "--resident-budget-gib", "30", "--spec", str(a.spec), "--spec-min-p", "0", "--vram-reserve-mib", "5120"]
    cfg = {"exe": str(wrap), "args": args, "cwd": str(ctl), "lib_dirs": [str(e)],
           "env": {"HSA_USERPTR_FOR_PAGED_MEM": "0", "GPU_PINNED_MIN_XFER_SIZE": "1048576"}}
    cfg_file = out.with_suffix(".config.json")
    cfg_file.write_text(json.dumps(cfg, indent=1))
    subprocess.run(["strata", "launch", "--stop", "--preset", "Q38FN"], capture_output=True)
    cmd = [sys.executable, "-I", str(KD.QQ), "run", "--config", str(cfg_file), "--out", str(out), "--ids", str(ids_file),
           "--gpu-experts", str(a.slots), "--env", "STRATA_SASASIN_OPTIN=1"]
    return subprocess.run(cmd, env=dict(os.environ, KLD_ENGINE=str(e), KLD_KV="int8")).returncode


if __name__ == "__main__":
    sys.exit(main())
