#!/usr/bin/env python3
"""The table of quick1.sh TAG, in the rows of PR #1 (sasasin/Strata): median over launches, min..max of launches."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1]


def load(pattern: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(HERE.glob(pattern))]


def cell(vals: list[float], fmt: str, unit: str) -> str:
    if not vals:
        return "-"
    med = statistics.median(vals)
    span = f" ({fmt.format(min(vals))}〜{fmt.format(max(vals))})" if len(vals) > 1 else ""
    return f"{fmt.format(med)} {unit}{span}"


e, c, s = load(f"results/{TAG}_e[0-9].json"), load(f"results/{TAG}_c[0-9].json"), load(f"results/startup/{TAG}_s[0-9].json")
env = (HERE / "results/quick" / f"{TAG}.env").read_text().splitlines() if (HERE / "results/quick" / f"{TAG}.env").exists() else []
# the 18K on 128K by request position (163K / 181K / 199K): each position's median over launches
pos = {}
for d in c:
    for r in d.get("prefill", []):
        pos.setdefault(r["i"], []).append(r)
c_cells = []
for i in sorted(pos):
    rs = pos[i]
    ctx = round(statistics.median(r["ctx"] for r in rs) / 1000)
    c_cells.append(f"{ctx}K: {statistics.median(r['tps'] for r in rs):,.0f}")

print(f"## quick1 {TAG}")
print()
for line in env[:3]:
    print(f"- {line}")
print(f"- launches: startup {len(s)}, decode + empty 18K {len(e)}, 18K on 128K {len(c)}; prefill chunk {sorted({d.get('chunk') for d in e + c})}")
print()
print("| | value (median over launches, min〜max) |")
print("|---|---:|")
print(f"| prefill, empty conversation 18K | {cell([d['pf_tps'] for d in e], '{:,.0f}', 'tok/s')} |")
print(f"| prefill, 18K on 128K | {' / '.join(c_cells) or '-'} tok/s ({len(c)} launches) |")
# a decode request that stopped before its 256 tokens (a broken build: 2026-12-08) does not measure decode
short = sum(1 for d in e for r in d.get("decode", []) if r.get("tokens", 0) < 256)
if short:
    print(f"| WARNING | {short} decode requests stopped before 256 tokens: the decode numbers are not valid |")
print(f"| decode | {cell([d['dec_tps'] for d in e], '{:.1f}', 'tok/s')}; {cell([d['dec_ms_win'] for d in e], '{:.1f}', 'ms/window')} |")
print(f"| launch to the first answer | {cell([d['first_completion_s'] for d in s], '{:.1f}', 's')} |")
