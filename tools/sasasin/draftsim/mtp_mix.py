#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""An MTP runtime pack with the routed experts' gate/up and down in different native formats (step 2 of the MTP study).

    uv run tools/sasasin/draftsim/mtp_mix.py --gu q3_k --down q4_0 --out RT_DIR [--mtp ~/.local/share/strata/Strata-data/mtp] [--ggml LIB.so]

Formats: q2_0 q4_0 q8_0 (terminal/tools/mtp_pack.py's own quantizers), q3_k (gate/up only: a down row is 640 values, not whole
256-blocks; needs ggml's quantizer as a shared library:
    g++ -shared -fopenmp -o libgq.so -Wl,--whole-archive BUILD/engine/ggml/src/libggml-base.a -Wl,--no-whole-archive -lpthread -lm -ldl
).  --gu q2_0 --down q2_0 is the stock pack's weights in the native layout, for timing the native kernel against the S2 one.
The dense part is copied from the stock rt/.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "terminal" / "tools"))
import mtp_pack as MP  # noqa: E402

H, FF, NE = 2560, 640, 512
ID = {"q2_0": 42, "q4_0": 2, "q8_0": 8, "q3_k": 11}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gu", choices=sorted(ID), required=True)
    ap.add_argument("--down", choices=["q2_0", "q4_0", "q8_0"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mtp", type=Path, default=Path.home() / ".local/share/strata/Strata-data/mtp")
    ap.add_argument("--ggml", help="ggml's quantizers as a shared library (q3_k)")
    a = ap.parse_args()
    man = {t["name"]: t for t in json.loads((a.mtp / "mtp-manifest.json").read_text())}
    lib = None
    if a.gu == "q3_k":
        lib = ctypes.CDLL(a.ggml)
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]

    def quant(kind: str, x: np.ndarray) -> bytes:
        if kind != "q3_k":
            return MP.QUANT[kind][0](x).tobytes()
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty(x.size // 256 * 110, dtype=np.uint8)
        n = lib.ggml_quantize_chunk(11, x.ctypes.data, out.ctypes.data, 0, x.shape[0], x.shape[1], None)
        assert n == out.size, (n, out.size)
        return out.tobytes()

    src = []
    for name in MP.EXPERT_TENSORS:
        t = man[name]
        src.append(MP._Experts(np.memmap(a.mtp / t["file"], dtype="<u2", mode="r", shape=tuple(t["shape"]))))
    a.out.mkdir(parents=True, exist_ok=True)
    size = None
    with open(a.out / "experts.bin", "wb") as f:
        for e in range(NE):
            b = quant(a.gu, src[0][e]) + quant(a.down, src[1][e])
            assert size in (None, len(b))
            size = len(b)
            f.write(b)
    (a.out / "experts.txt").write_text(f"format native\ngu_type {ID[a.gu]}\nd_type {ID[a.down]}\nn_expert {NE}\nn_embd {H}\n"
                                       f"n_ff {FF}\nblob_bytes {size}\n")
    for n in ("dense.bin", "dense.txt"):
        shutil.copy(a.mtp / "rt" / n, a.out / n)
    print(f"{a.out}: gate/up {a.gu}, down {a.down}, {NE * size / 2**20:.0f} MiB of experts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
