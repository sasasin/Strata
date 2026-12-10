#!/usr/bin/env python3
"""Window-rule A/B on ONE running Q38FN engine: the arms take turns between requests through STRATA_SASASIN_DRAFT_AB
(spec/sasasin_window.hpp: the file's "P CAP" is read at each request's start), so the start-to-start spread (expert
placement, about +-2%) is not in the comparison.

The engine starts once with --spec 6 (the widest MTP window an arm may ask for) and the everyday set; each round runs every
arm on vocab_ab.py's six prompts (three English, three Japanese; 3 answers each, greedy, 256 tokens; answers 2-3 count),
alternating the arm order between rounds.

Usage: same_ab.py LABEL NAME=P,CAP ... [--rounds 3] [--spec 6]   (P: STRATA_SASASIN_MTP_CUM, 0 = off; CAP: window rows, 0 = --spec)
Results: results/LABEL.json and a summary per arm.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402
import vocab_ab  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("arms", nargs="+", help="NAME=P,CAP")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--spec", type=int, default=6)
    a = ap.parse_args()
    arms = {k: v.split(",") for k, v in (x.split("=", 1) for x in a.arms)}
    ctl = HERE / "results" / f"{a.label}.ab"
    ctl.write_text("0 0\n")
    bench.start({"STRATA_SASASIN_OPTIN": "1", "STRATA_DECODE_TIMING": "1", "STRATA_SASASIN_DRAFT_AB": str(ctl)},
                ["--set", f"spec={a.spec}", "--set", "expert-cache=10700", "--set", "conversation-spill-mib=0"])
    res: dict[str, list] = {k: [] for k in arms}
    for r in range(a.rounds):
        order = list(arms) if r % 2 == 0 else list(reversed(arms))
        for name in order:
            p, cap = arms[name]
            ctl.write_text(f"{p} {cap}\n")
            rows = vocab_ab.run_prompts()
            for x in rows:
                x["round"] = r + 1
            res[name] += rows
            s = vocab_ab.summary(rows)["all"]
            print(f"round {r + 1} {name}: acc {s['acc']:.3f} tok/win {s['tok_win']:.3f} ms/win {s['ms_win']:.2f} "
                  f"draft {s.get('draft_ms_win', 0):.2f} verify {s.get('verify_ms_win', 0):.2f} tok/s {s['tps']:.1f}", flush=True)
    ctl.write_text("0 0\n")
    out = {k: {"summary": vocab_ab.summary(v), "rows": v, "arm": arms[k]} for k, v in res.items()}
    out["_args"] = dict(arms=arms, rounds=a.rounds, spec=a.spec, at=time.strftime("%F %T"))
    (HERE / "results" / f"{a.label}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k in arms:
        s = out[k]["summary"]["all"]
        print(f"{a.label} {k}: tok/s {s['tps']:.2f}  tok/win {s['tok_win']:.3f}  ms/win {s['ms_win']:.2f}  "
              f"draft {s.get('draft_ms_win', 0):.2f}  verify {s.get('verify_ms_win', 0):.2f}  acc {s['acc']:.3f}")


if __name__ == "__main__":
    main()
