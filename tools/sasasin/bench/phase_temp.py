#!/usr/bin/env python3
"""sasasin: phase-aware sampling A/B on AIME 2025 (30 problems, data/aime25.json: the problems and answers of the llama.cpp
dgx-spark bench file that `strata` installs under third_party/llama.cpp/benches).  Each arm is (thinking temperature, answer
temperature); the server's "thinking_temperature" and "temperature".  top_p 0.95 and top_k 20 (the model card's) in every arm.

The server must already be serving (strata launch --preset Q38FN --no-tui --drafting auto).  The runs are problem-major with the
arms in a rotating order, the same seed for every arm of a (problem, round), so a drift over the hours hits every arm alike.  Each
reply is one JSON line in results/phasetemp/<label>.jsonl; a run that stops is resumed by running it again.

    python3 tools/sasasin/bench/phase_temp.py run LABEL [--rounds 1] [--max-tokens 32768]
    python3 tools/sasasin/bench/phase_temp.py report LABEL [LABEL ...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "phasetemp"
LOG = Path.home() / ".local/state/strata/launch/q38fn.engine.log"
URL = "http://127.0.0.1:8080/v1/chat/completions"
ARMS = {                       # name: (thinking temperature or None for one temperature, answer temperature)
    "flat1.0": (None, 1.0),    # the model card's thinking set, one temperature (Strata's default for Q38FN)
    "1.0/0.7": (1.0, 0.7),
    "1.0/0.6": (1.0, 0.6),
    "0.9/0.6": (0.9, 0.6),     # SmallTide's
}
WRAP = "I have thought about this long enough; time to give my answer."


def problems() -> list[dict]:
    return json.loads((HERE / "data" / "aime25.json").read_text())


def ask(q: str, arm: str, seed: int, max_tokens: int) -> dict:
    think, temp = ARMS[arm]
    body = {"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "stream": False,
            "temperature": temp, "top_p": 0.95, "top_k": 20, "seed": seed}
    if think is not None:
        body["thinking_temperature"] = think
    t0 = time.time()
    for attempt in range(30):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=7200) as r:
                d = json.loads(r.read())
            break
        except (urllib.error.URLError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code != 503:
                raise
            if attempt == 29:
                raise
            time.sleep(20)
    ch = d["choices"][0]
    m = ch["message"]
    return {"reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "", "finish": ch.get("finish_reason"),
            "usage": d.get("usage") or {}, "s": round(time.time() - t0, 1)}


def boxed(text: str) -> str | None:
    """The last \\boxed{...} (braces balanced), else None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1].strip() if depth == 0 else None


def norm(a: str | None) -> str | None:
    if a is None:
        return None
    a = re.sub(r"\\(text|mathrm|textbf)\{([^}]*)\}", r"\2", a)
    a = a.replace("\\!", "").replace(",", "").replace("$", "").replace(" ", "").strip()
    a = re.sub(r"^\{(.*)\}$", r"\1", a)
    try:
        return str(int(float(a)))
    except ValueError:
        return a


def looped(text: str) -> bool:
    """Reasoning that ends repeating itself: a 120-character stretch of its last 6,000 characters that comes 4 times or more."""
    tail = text[-6000:]
    if len(tail) < 2000:
        return False
    for start in range(0, len(tail) - 120, 200):
        if tail.count(tail[start:start + 120]) >= 4:
            return True
    return False


def run(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.label}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["round"], r["idx"], r["arm"]))
    probs = problems()
    names = list(ARMS)
    for rnd in range(a.rounds):
        for idx, p in enumerate(probs):
            seed = 1000 * (rnd + 1) + idx
            order = names[(idx + rnd) % len(names):] + names[:(idx + rnd) % len(names)]
            for arm in order:
                if (rnd, idx, arm) in done:
                    continue
                off = LOG.stat().st_size if LOG.exists() else 0
                r = ask(p["q"], arm, seed, a.max_tokens)
                log = ""
                if LOG.exists():
                    with open(LOG, "rb") as f:
                        f.seek(off)
                        log = f.read().decode("utf8", "replace")
                switch = re.findall(r"</think> at reply token (\d+): temperature (\S+) -> (\S+)", log)
                got = norm(boxed(r["content"]) or boxed(r["reasoning"][-3000:]))
                row = {"round": rnd, "idx": idx, "arm": arm, "seed": seed, "want": p["a"], "got": got, "ok": got == p["a"],
                       "finish": r["finish"], "completion_tokens": r["usage"].get("completion_tokens"),
                       "reasoning_chars": len(r["reasoning"]), "content_chars": len(r["content"]), "s": r["s"],
                       "wrapped": WRAP in r["reasoning"] or WRAP in r["content"], "looped": looped(r["reasoning"]),
                       "switch": switch[-1] if switch else None, "tail": r["content"][-400:]}
                with open(path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"r{rnd} #{idx:02d} {arm:8s} {'OK ' if row['ok'] else 'NG '} got={got} want={p['a']} "
                      f"tok={row['completion_tokens']} {row['s']}s finish={row['finish']} wrap={row['wrapped']} loop={row['looped']}",
                      flush=True)


def report(a) -> None:
    rows = []
    for label in a.labels:
        rows += [json.loads(x) for x in (OUT / f"{label}.jsonl").read_text().splitlines()]
    names = list(ARMS)
    print(f"{'arm':10s} {'n':>4s} {'correct':>8s} {'acc':>7s} {'wrapped':>8s} {'looped':>7s} {'no answer':>9s} {'mean tok':>9s} {'mean s':>7s}")
    by = {n: [r for r in rows if r["arm"] == n] for n in names}
    for n in names:
        rs = by[n]
        if not rs:
            continue
        k = sum(r["ok"] for r in rs)
        print(f"{n:10s} {len(rs):4d} {k:8d} {k / len(rs):7.1%} {sum(r['wrapped'] for r in rs):8d} {sum(r['looped'] for r in rs):7d} "
              f"{sum(r['got'] is None for r in rs):9d} {sum(r['completion_tokens'] or 0 for r in rs) / len(rs):9.0f} "
              f"{sum(r['s'] for r in rs) / len(rs):7.0f}")
    # paired against flat1.0: the (round, problem) pairs both arms ran; a sign-flip test on the per-item differences
    import random
    base = {(r["round"], r["idx"]): r["ok"] for r in by["flat1.0"]}
    for n in names[1:]:
        pairs = [(int(r["ok"]) - int(base[(r["round"], r["idx"])])) for r in by[n] if (r["round"], r["idx"]) in base]
        if not pairs:
            continue
        d = sum(pairs)
        rng = random.Random(1)
        nz = [x for x in pairs if x]
        more = sum(abs(sum(x if rng.random() < 0.5 else -x for x in nz)) >= abs(d) for _ in range(20000)) / 20000 if nz else 1.0
        print(f"{n} - flat1.0: {d:+d} of {len(pairs)} paired items ({sum(x > 0 for x in pairs)} won, {sum(x < 0 for x in pairs)} lost), "
              f"two-sided sign-flip p = {more:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("label")
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=32768)
    p = sub.add_parser("report")
    p.add_argument("labels", nargs="+")
    a = ap.parse_args()
    {"run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
