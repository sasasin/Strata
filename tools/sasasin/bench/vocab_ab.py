#!/usr/bin/env python3
"""Decode A/B of start settings on the Q38FN preset, one engine start per arm, alternately (draft vocabularies: --mtp-draft-vocab).

Each start reads the arm's vocabulary file; decode runs bench.py's three English prompts and three Japanese ones
(3 answers each, 256 tokens, greedy; runs 2-3 count; STRATA_DECODE_TIMING=1 gives the draft's ms a window), the GPU expert cache fixed (10700 slots) so the arms read the same
windows.  Acceptance (accepted / drafted), tokens a window and ms a window come from the engine log.

Usage: vocab_ab.py LABEL NAME=FILE NAME=FILE [--rounds 3]
       vocab_ab.py LABEL --largs NAME="--set spec=5 ..." --largs NAME="..."   (any launch settings per arm)
Results: results/LABEL.json and a summary per arm and language.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402

JA = {
    "ja_explain": "ハッシュテーブルの仕組みを、衝突の扱い方とリハッシュのタイミングも含めて、日本語で詳しく説明してください。",
    "ja_plan": "社内の古い Python 2 のスクリプト群を Python 3 に移行する計画を、手順、リスク、テストの観点で日本語でまとめてください。",
    "ja_mail": "取引先に、システム更新のため来週の火曜日の夜に2時間ほどサービスが止まることを伝える丁寧なメールを書いてください。",
}
PROMPTS = {**bench.PROMPTS, **JA}


def run_prompts() -> list[dict]:
    bench.ask(PROMPTS["code"], 64)
    rows = []
    for name, p in PROMPTS.items():
        for i in range(3):
            off = bench.log_size()
            bench.ask(p, 256)
            time.sleep(0.3)
            txt = bench.log_since(off)
            m = re.search(r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)", txt)
            t = re.search(r"decode timing: .*?ms/window = .*?verify ([\d.]+) .*? draft ([\d.]+)", txt)
            if not m:
                continue
            n, ms, acc, dr = int(m.group(1)), int(m.group(2)), int(m.group(4)), int(m.group(5))
            win = max(1, n - acc)
            rows.append(dict(p=name, i=i + 1, tps=float(m.group(3)), ms=ms, tokens=n, acc=acc, drafts=dr, win=win,
                             ms_win=round(ms / win, 3), verify=float(t.group(1)) if t else None,
                             draft=float(t.group(2)) if t else None))
    return rows


def summary(rows: list[dict]) -> dict:
    r = [x for x in rows if x["i"] > 1]
    out = {}
    for lang, sel in (("en", [x for x in r if not x["p"].startswith("ja")]), ("ja", [x for x in r if x["p"].startswith("ja")]),
                      ("all", r)):
        if not sel:
            continue
        out[lang] = dict(acc=round(sum(x["acc"] for x in sel) / sum(x["drafts"] for x in sel), 4),
                         tok_win=round(sum(x["tokens"] for x in sel) / sum(x["win"] for x in sel), 3),
                         ms_win=round(statistics.median(x["ms_win"] for x in sel), 3),
                         tps=round(statistics.median(x["tps"] for x in sel), 2))
        d = [x["draft"] for x in sel if x.get("draft") is not None]
        if d:
            out[lang]["draft_ms_win"] = round(statistics.median(d), 3)
            out[lang]["verify_ms_win"] = round(statistics.median(x["verify"] for x in sel if x.get("verify") is not None), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("arms", nargs="*", help="NAME=FILE (a draft vocabulary per arm)")
    ap.add_argument("--largs", action="append", default=[], help='NAME="launch args" per arm (instead of a vocabulary)')
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    arms = dict(x.split("=", 1) for x in a.arms)
    extra = {k: v.split() for k, v in (x.split("=", 1) for x in a.largs)}
    for k in extra:
        arms.setdefault(k, "")
    res: dict[str, list] = {k: [] for k in arms}
    boots = {}
    for r in range(a.rounds):
        order = list(arms) if r % 2 == 0 else list(reversed(arms))
        for name in order:
            la = ["--set", "expert-cache=10700", "--set", "conversation-spill-mib=0", *extra.get(name, [])]
            if arms[name]:
                la += ["--set", f"mtp-draft-vocab={arms[name]}"]
            boot = bench.start({"STRATA_SASASIN_OPTIN": "1", "STRATA_DECODE_TIMING": "1"}, la)
            boots[name] = [l for l in boot.splitlines() if "vocab" in l.lower()][:4]
            rows = run_prompts()
            for x in rows:
                x["round"] = r + 1
            res[name] += rows
            s = summary(rows)
            print(f"round {r + 1} {name}: " + "  ".join(f"{k} acc {v['acc']:.3f} tok/win {v['tok_win']:.2f} "
                                                        f"ms/win {v['ms_win']:.2f} draft {v.get('draft_ms_win', 0):.3f} tok/s {v['tps']:.1f}" for k, v in s.items()),
                  flush=True)
    subprocess_eng = bench.engine_pid()
    out = {k: {"summary": summary(v), "rows": v, "boot_vocab_lines": boots.get(k)} for k, v in res.items()}
    out["_args"] = dict(arms=arms, rounds=a.rounds, at=time.strftime("%F %T"), pid=subprocess_eng)
    (HERE / "results" / f"{a.label}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k in arms:
        print(a.label, k, json.dumps(out[k]["summary"]))


if __name__ == "__main__":
    main()
