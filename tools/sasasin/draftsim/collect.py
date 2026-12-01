#!/usr/bin/env python3
"""Collect a draft trace from one Q38FN start: the engine writes STRATA_SASASIN_DRAFT_TRACE (the prompt's ids, then per
decode window the drafts, the verify's argmax, the MTP's runner-up by depth and the verify's ms), and this asks it a mix
of this PC's own requests, greedy, so that the offline simulator (sim.py) can replay other drafters on the same text.

Prompts: the first requests of this PC's Pi sessions that ran on Strata (deduplicated), a few Pi sessions cut before an
assistant turn (the tool results flattened into user turns), and fixed Japanese / English / code questions.

Usage: collect.py OUT_DIR [--max-tokens 512] [--no-start]   (--no-start: the engine already runs with the trace env)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
import bench  # noqa: E402

FIXED = [
    "ハッシュテーブルの仕組みを、衝突の扱い方とリハッシュのタイミングも含めて、日本語で詳しく説明してください。",
    "社内の古い Python 2 のスクリプト群を Python 3 に移行する計画を、手順、リスク、テストの観点で日本語でまとめてください。",
    "取引先に、システム更新のため来週の火曜日の夜に2時間ほどサービスが止まることを伝える丁寧なメールを書いてください。",
    "Linux でディスクがいっぱいになったときの調べ方と片付け方を、コマンド例つきで教えてください。",
    "Rust の所有権と借用を、C++ のポインタと比べながら日本語で説明してください。",
    "systemd のユーザーサービスで、ログイン時にスクリプトを動かす設定を書いてください。説明も日本語で。",
    "Write a Python class implementing a lock-free single-producer single-consumer ring buffer. Include careful comments on memory ordering and wrap-around handling.",
    "Explain in technical detail how a modern out-of-order CPU handles a branch misprediction, from the fetch stage to the retirement of the mispredicted instructions.",
    "You are a coding agent. Give a step-by-step plan to add pagination to a REST API endpoint that returns a large collection, including the database query changes, the response schema, and the tests to write.",
    "Write a bash script that backs up a directory with rotation of the last 7 copies, with comments.",
    "Write a Go HTTP server with graceful shutdown and a health endpoint.",
    "Write a TypeScript React hook that debounces a value, with tests.",
]


def pi_sessions():
    for f in sorted(glob.glob(os.path.expanduser("~/.pi/agent/sessions/**/*.jsonl"), recursive=True)):
        msgs, strata = [], False
        for line in open(f, encoding="utf-8", errors="ignore"):
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if m.get("type") == "model_change":
                strata = m.get("provider") == "strata"
            if m.get("type") != "message":
                continue
            msg = m["message"]
            c = msg.get("content")
            if isinstance(c, list):
                parts = []
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text":
                        parts.append(b["text"])
                    elif b.get("type") == "toolCall":
                        parts.append(f"[tool call {b.get('name')}] " + json.dumps(b.get("arguments"), ensure_ascii=False)[:2000])
                c = "\n".join(parts)
            if not isinstance(c, str) or not c.strip():
                continue
            role = msg.get("role")
            if role == "toolResult":
                role, c = "user", "[tool result]\n" + c[:3000]
            if role in ("user", "assistant"):
                msgs.append({"role": role, "content": c})
        if strata and msgs:
            yield msgs


def prompts() -> list[list[dict]]:
    out, seen = [], set()
    sessions = list(pi_sessions())
    for msgs in sessions:   # first requests
        first = msgs[0]
        key = first["content"][:40]
        if first["role"] == "user" and 20 < len(first["content"]) < 1500 and key not in seen and "reply with exactly" not in key:
            seen.add(key)
            out.append([first])
    out = out[:20]
    cut = 0
    for msgs in sessions:   # continuations: the history up to the last user turn that fits in ~24K characters
        hist, size = [], 0
        for i, m in enumerate(msgs):
            size += len(m["content"])
            if size > 24000:
                break
            hist.append(m)
        while hist and hist[-1]["role"] != "user":
            hist.pop()
        if len(hist) >= 4:
            out.append(hist)
            cut += 1
        if cut >= 8:
            break
    out += [[{"role": "user", "content": q}] for q in FIXED]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--vocab", default="", help="--mtp-draft-vocab for the start (default: the preset's)")
    ap.add_argument("--set", action="append", default=[], help="more launch settings KEY=VALUE (e.g. spec=6, suffix-draft=0)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "trace.txt"
    if not a.no_start:
        if trace.exists():
            trace.unlink()
        largs = ["--set", "expert-cache=10700", "--set", "conversation-spill-mib=0"]
        for kv in a.set:
            largs += ["--set", kv]
        if a.vocab:
            largs += ["--set", f"mtp-draft-vocab={a.vocab}"]
        bench.start({"STRATA_SASASIN_OPTIN": "1", "STRATA_SASASIN_DRAFT_TRACE": str(trace), "STRATA_MTP_TOP2": "1"}, largs)
    ps = prompts()
    answers = []
    t0 = time.time()
    for i, msgs in enumerate(ps):
        d = bench.ask(msgs, a.max_tokens)
        m = d["choices"][0]["message"]
        answers.append({"i": i, "turns": len(msgs), "reasoning": m.get("reasoning_content") or "", "content": m.get("content") or ""})
        print(f"{i + 1}/{len(ps)} {time.time() - t0:.0f}s", flush=True)
    (out / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1))
    print("trace lines", sum(1 for _ in open(trace)) if trace.exists() else 0)


if __name__ == "__main__":
    main()
