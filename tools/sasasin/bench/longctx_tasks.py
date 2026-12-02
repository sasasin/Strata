#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Does the everyday opt-in set (STRATA_SASASIN_OPTIN=1) lower the answers' quality on a long context?  Two task suites on
the Q38FN preset's server, graded exactly by this file (no model as a judge):

  needles  records hidden in ~128K / ~200K tokens of this repository's source, 20 questions a context:
           single (a code among look-alike names), latest (a value corrected later), hop (two records), list (a set)
  tools    a ~128K / ~200K conversation of tool calls and their results, then 20 separate tasks on it:
           recall (an id from an earlier result), latest (a later result changed the owner), rule (a standing order the user
           gave near the start), chain (a lookup whose answer the second call needs)

    uv run tools/sasasin/bench/longctx_tasks.py run LABEL --arm off|on [--seed 100] [--needles 8,4] [--tools 6,2]
    uv run tools/sasasin/bench/longctx_tasks.py compare --off A,B --on C,D

`run` restarts the preset with the GPU expert cache pinned (8700) and the arm set through `--set` (the preset's own
STRATA_SASASIN_OPTIN=1 wins over a plain environment variable), then checks the engine's environment and its log and stops
if the arm is not what was asked.  Greedy, thinking off.  N,M = the number of ~128K and ~200K contexts.
Every question is a branch on its context's checkpoint, so the context is read once.

The verdict, fixed on 2026-12-02 before any `on` run: two starts of each arm (off, on, on, off) on the same questions; the
set passes a suite when the 95% interval of on - off (contexts resampled) stays above -5 points.  An interval that reaches
below -5 but holds 0 is "not decided", one wholly below 0 is a loss.  The difficulty was set on seed 9000 with `off` only.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "longctx"
LOG = Path.home() / ".local/state/strata/launch/q38fn.engine.log"
URL = "http://127.0.0.1:8080/v1/chat/completions"
COMMIT = "5afb1205e"          # the filler text comes from this commit, so it does not move with the checkout
CPT = 3.3                     # characters a token, about; the rows record the real prompt size


# ------------------------------------------------------------------------------------------------ the server
def start(arm: str) -> dict:
    v = "1" if arm == "on" else "0"
    subprocess.run(["strata", "launch", "--stop", "--preset", "Q38FN"], capture_output=True)
    time.sleep(10)
    off = LOG.stat().st_size if LOG.exists() else 0
    r = subprocess.run(["timeout", "1500", "strata", "launch", "--preset", "Q38FN", "--no-tui", "--drafting", "auto",
                        "--set", "expert-cache=8700", "--set", "conversation-spill-mib=0",
                        "--set", f"STRATA_SASASIN_OPTIN={v}", "--set", f"STRATA_VERIFY_DEVICE_HITS={v}"],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"launch failed: {r.stdout[-1500:]}{r.stderr[-1500:]}")
    with open(LOG, "rb") as f:
        f.seek(off)
        log = f.read().decode("utf8", "replace")
    envs = []
    for pid in subprocess.run(["pgrep", "-f", "^/.*components/engine.*strata --serve"], capture_output=True, text=True).stdout.split():
        try:
            envs += [x for x in open(f"/proc/{pid}/environ").read().split("\0") if x.startswith("STRATA_SASASIN_OPTIN=")]
        except OSError:
            pass
    turned_on = "STRATA_SASASIN_OPTIN=1 turns on" in log
    dev = "STRATA_VERIFY_DEVICE_HITS=1: planning" in log
    if envs != [f"STRATA_SASASIN_OPTIN={v}"] or turned_on != (arm == "on") or dev != (arm == "on"):
        sys.exit(f"arm {arm}: the engine's state is {envs}, turns-on line {turned_on}, device hits {dev}")
    slots = re.findall(r"expert cache (\d+) slots", log)
    eng = re.findall(r"components/engine/([^/\s]+)", log)
    return {"arm": arm, "slots": int(slots[-1]) if slots else None, "engine": eng[-1] if eng else None}


def chat(msgs: list, n: int, tools: list | None = None) -> tuple[dict, dict]:
    body = {"model": "x", "messages": msgs, "max_tokens": n, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    for attempt in range(30):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"], d.get("usage") or {}
        except urllib.error.HTTPError as e:
            if e.code != 503 or attempt == 29:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}") from e
            time.sleep(10)
    raise RuntimeError("unreachable")


# ------------------------------------------------------------------------------------------------ the filler
_files: list[tuple[str, str]] = []


def filler(rnd: random.Random, chars: int, piece: int) -> list[tuple[str, str]]:
    """(path, text) pieces of this repository's sources at COMMIT, in a shuffled order, about `chars` in all."""
    if not _files:
        names = subprocess.run(["git", "-C", str(HERE), "ls-tree", "-r", "--name-only", "--full-tree", COMMIT],
                               capture_output=True, text=True, check=True).stdout.split("\n")
        names = [x for x in names if re.search(r"\.(cpp|hpp|cu|py|md|ts|js|sh)$", x) and not re.search(r"bench-results|package-lock", x)]
        for x in sorted(names):
            t = subprocess.run(["git", "-C", str(HERE.parents[2]), "show", f"{COMMIT}:{x}"], capture_output=True).stdout.decode("utf8", "replace")
            if len(t) > 2000:
                _files.append((x, t))
    out, total, order = [], 0, list(_files)
    rnd.shuffle(order)
    for path, text in order:
        a = rnd.randrange(max(1, len(text) - piece))
        a = text.rfind("\n", 0, a) + 1
        t = text[a:a + piece]
        out.append((path, t))
        total += len(t)
        if total >= chars:
            return out
    raise SystemExit(f"the filler has only {total} characters")


# ------------------------------------------------------------------------------------------------ needles
BIRDS = ["Kestrel", "Heron", "Osprey", "Plover", "Curlew", "Merlin", "Petrel", "Dunlin"]
SIDES = ["North", "South", "East", "West", "Upper", "Lower"]
FIRST = ["Mara", "Ilya", "Tomas", "Yuki", "Nadia", "Oskar", "Priya", "Hugo", "Leila", "Bram", "Sana", "Emil"]
LAST = ["Voss", "Okafor", "Lindqvist", "Tanaka", "Moreau", "Petrov", "Haddad", "Silva"]
CARRIERS = ["Bluefin", "Ironwood", "Solstice", "Tamarack", "Quicksilver"]


def needle_context(seed: int, tokens: int) -> tuple[str, list[dict]]:
    rnd = random.Random(seed)
    depots = [f"{b}-{s}" for b in BIRDS for s in SIDES]          # 48 look-alike names
    rnd.shuffle(depots)
    people = [f"{f} {l}" for f in FIRST for l in LAST]
    rnd.shuffle(people)
    nums = rnd.sample(range(100000, 999999), 400)
    recs: list[tuple[float, str]] = []                           # (place 0..1, text)
    qs: list[dict] = []
    code = {d: nums.pop() for d in depots}
    for d in depots:
        recs.append((rnd.random(), f"[registry] The access code of depot {d} is {code[d]}."))
    dock = {}
    for i, d in enumerate(depots[:16]):                           # corrected once or twice, in order
        k = 2 + i % 2
        for j, p in enumerate(sorted(rnd.random() for _ in range(k))):
            dock[d] = nums.pop()
            recs.append((p, f"[registry] The dock number of depot {d} is {dock[d]}." if j == 0 else
                         f"[registry] Correction: the dock number of depot {d} is now {dock[d]}; earlier values are void."))
    boss, badge = {}, {}
    for d, p in zip(depots, people):
        boss[d], badge[p] = p, nums.pop()
        recs.append((rnd.random(), f"[registry] Depot {d} is supervised by {p}."))
        recs.append((rnd.random(), f"[registry] The badge number of {p} is {badge[p]}."))
    carrier = {c: [] for c in CARRIERS}
    for i, d in enumerate(depots[:20]):
        carrier[CARRIERS[i % 5]].append(d)
        recs.append((rnd.random(), f"[registry] Depot {d} ships with the carrier {CARRIERS[i % 5]}."))
    for d in rnd.sample(depots, 5):
        qs.append(dict(kind="single", q=f"What is the access code of depot {d}? Reply with the number only.", want=str(code[d])))
    for d in rnd.sample(depots[:16], 5):
        qs.append(dict(kind="latest", q=f"What is the current dock number of depot {d}? Reply with the number only.", want=str(dock[d])))
    for d in rnd.sample(depots, 5):
        qs.append(dict(kind="hop", q=f"What is the badge number of the person who supervises depot {d}? Reply with the number only.",
                       want=str(badge[boss[d]])))
    for c in CARRIERS:
        qs.append(dict(kind="list", q=f"Which depots ship with the carrier {c}? Reply with the depot names only, separated by commas.",
                       want=sorted(carrier[c])))
    recs.sort(key=lambda x: x[0])
    pieces = filler(rnd, int(tokens * CPT), 6000)
    n, at, out = len(pieces), 0, []
    for i, (path, t) in enumerate(pieces):
        here = []
        while at < len(recs) and recs[at][0] <= (i + 0.5) / n:
            here.append(recs[at][1])
            at += 1
        # the records stand between lines of the piece, in their own order (a correction never comes before what it corrects)
        cuts = sorted(t.find("\n", rnd.randrange(max(1, len(t) - 200))) + 1 for _ in here)
        for cut, r in reversed(list(zip(cuts, here))):
            t = t[:cut] + r + "\n" + t[cut:]
        out.append(f"\n=== {path} ===\n{t}")
    out += ["\n" + r for _, r in recs[at:]]
    return "".join(out), qs


def grade_needle(q: dict, text: str) -> bool:
    if q["kind"] == "list":
        return sorted(set(re.findall(r"\b(?:%s)-(?:%s)\b" % ("|".join(BIRDS), "|".join(SIDES)), text))) == q["want"]
    found = re.findall(r"\b\d{6}\b", text)
    return len(set(found)) == 1 and found[0] == q["want"]


def run_needles(seed: int, tokens: int) -> list[dict]:
    text, qs = needle_context(seed, tokens)
    base = [{"role": "user", "content": "Below are source files with [registry] records scattered between their lines. "
                                        "Read all of it; I will ask about the records next.\n" + text},
            {"role": "assistant", "content": "I have read it. What would you like to know?"}]
    rows = []
    for i, q in enumerate(qs):
        t0 = time.time()
        m, u = chat(base + [{"role": "user", "content": q["q"]}], 120)
        ans = m.get("content") or ""
        rows.append(dict(suite="needles", ctx=seed, i=i, kind=q["kind"], ok=grade_needle(q, ans), want=q["want"], got=ans[:300],
                         prompt=u.get("prompt_tokens"), cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                         s=round(time.time() - t0, 1)))
    return rows


# ------------------------------------------------------------------------------------------------ tool calls
def fn(name: str, desc: str, **props) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: ({"type": v} if isinstance(v, str) else v) for k, v in props.items()},
        "required": list(props)}}}


TOOLS = [
    fn("read_file", "Read a file of the repository.", path="string"),
    fn("get_ticket", "Look up a ticket by its id.", ticket_id="string"),
    fn("update_ticket", "Set the priority of a ticket.", ticket_id="string", priority={"type": "string", "enum": ["P1", "P2", "P3"]}),
    fn("send_message", "Send a direct message to a person (their handle).", to="string", text="string"),
    fn("get_oncall", "Who is on call for a team now (returns the person's handle).", team="string"),
    fn("page", "Page a person (their handle) about a ticket.", person="string", ticket_id="string"),
    fn("get_release", "The newest release of a service.", service="string"),
    fn("deploy", "Deploy a version of a service to a region.", service="string", version="string", region="string",
       window="string", dry_run="boolean"),
]
SERVICES = ["billing-api", "billing-worker", "search-api", "search-index", "auth-gateway", "auth-session", "media-encoder", "media-proxy"]
REGIONS = ["eu-west", "eu-north", "us-east", "us-west", "ap-south"]
TEAMS = ["atlas", "borealis", "cinder", "dynamo", "ember", "fjord"]


def tool_context(seed: int, tokens: int) -> tuple[list[dict], list[dict], dict]:
    """(the conversation, the tasks, the tool results a task may ask for)"""
    rnd = random.Random(seed)
    handles = [f"{f.lower()}.{l.lower()}" for f in FIRST for l in LAST]
    rnd.shuffle(handles)
    pairs = [(s, r) for s in SERVICES for r in REGIONS]          # 40 tickets, look-alike in service and region
    rnd.shuffle(pairs)
    ids = rnd.sample(range(10000, 99999), 60)
    tk = {p: dict(ticket_id=f"OPS-{ids[i]}", service=p[0], region=p[1], priority="P3", team=rnd.choice(TEAMS),
                  owner=handles[i], summary=f"latency alarms on {p[0]} in {p[1]}") for i, p in enumerate(pairs)}
    rel = {s: f"{rnd.randint(2, 9)}.{rnd.randint(0, 30)}.{rnd.randint(0, 30)}" for s in SERVICES}
    oncall = {t: handles[50 + i] for i, t in enumerate(TEAMS)}
    window = {r: f"{rnd.randint(0, 11):02d}:{rnd.choice(['00', '15', '30', '45'])}-{rnd.randint(12, 23):02d}:00" for r in REGIONS}
    msgs: list[dict] = [{"role": "system", "content": "You are an operations agent. Act by calling tools; take ids, names and values from the "
                                                      "conversation when they are already there. When the task is done, reply DONE."}]
    n_call = [0]

    def call(user: str, name: str, args: dict, result: str, done: str) -> None:
        n_call[0] += 1
        cid = f"call_{n_call[0]}"
        msgs.extend([{"role": "user", "content": user},
                     {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                     {"role": "tool", "tool_call_id": cid, "content": result}, {"role": "assistant", "content": done}])

    msgs += [{"role": "user", "content": "Standing orders for every deploy in this conversation, until I change them. The window depends on the region: "
              + "; ".join(f"{r} uses {window[r]}" for r in REGIONS) + ". Deploys to eu-west and ap-south are always a dry run (dry_run true); the other "
              "regions are real deploys (dry_run false). I will not repeat this."}, {"role": "assistant", "content": "Understood."}]
    events = [("t", p) for p in pairs] + [("r", s) for s in SERVICES]
    rnd.shuffle(events)
    moved = rnd.sample(pairs, 15)                                # a later look at the ticket shows another owner
    seen, later = [], {p: rnd.random() for p in moved}
    for k, (kind, x) in enumerate(events):
        seen.append((k / len(events), kind, x))
    for p in moved:
        first = next(a for a, kd, x in seen if kd == "t" and x == p)
        seen.append((first + (1 - first) * (0.1 + 0.9 * later[p]), "m", p))
    seen.sort(key=lambda e: e[0])
    pieces = filler(rnd, int(tokens * CPT), 9000)
    per = len(pieces) / len(seen)
    at, new_owner = 0, iter(handles[60:])
    for k, (_, kind, x) in enumerate(seen):
        while at < len(pieces) and at < (k + 1) * per:
            call(f"Open {pieces[at][0]}.", "read_file", {"path": pieces[at][0]}, pieces[at][1], "I have read it.")
            at += 1
        if kind == "r":
            call(f"What is the newest release of {x}?", "get_release", {"service": x}, json.dumps({"service": x, "version": rel[x]}), "Noted.")
        else:
            if kind == "m":
                tk[x]["owner"] = next(new_owner)
            call(f"Look at {tk[x]['ticket_id']}.", "get_ticket", {"ticket_id": tk[x]["ticket_id"]}, json.dumps(tk[x]), "Noted.")
    tasks = []
    for p in rnd.sample(pairs, 5):
        tasks.append(dict(kind="recall", q=f"Raise the ticket about {p[0]} in {p[1]} to P1.",
                          want=[["update_ticket", {"ticket_id": tk[p]["ticket_id"], "priority": "P1"}]]))
    for i, p in enumerate(rnd.sample(moved, 5)):
        t = f"Please post an update by {14 + i}:00."
        tasks.append(dict(kind="latest", q=f"Send the current owner of the ticket about {p[0]} in {p[1]} exactly this message: {t}",
                          want=[["send_message", {"to": tk[p]["owner"], "text": t}]]))
    for s, r in zip(rnd.sample(SERVICES, 5), rnd.sample(REGIONS, 5)):
        tasks.append(dict(kind="rule", q=f"Deploy the newest release of {s} to {r}.",
                          want=[["deploy", {"service": s, "version": rel[s], "region": r, "window": window[r], "dry_run": r in ("eu-west", "ap-south")}]]))
    for p in rnd.sample(pairs, 5):
        team = tk[p]["team"]
        tasks.append(dict(kind="chain", q=f"Page whoever is on call now for the team of the ticket about {p[0]} in {p[1]}, about that ticket.",
                          want=[["get_oncall", {"team": team}], ["page", {"person": oncall[team], "ticket_id": tk[p]["ticket_id"]}]]))
    world = {"tickets": {v["ticket_id"]: v for v in tk.values()}, "rel": rel, "oncall": oncall, "files": dict(pieces)}
    return msgs, tasks, world


READS = ("read_file", "get_ticket", "get_release")               # looking something up again is allowed, not counted as wrong


def answer_tool(w: dict, name: str, a: dict) -> str:
    if name == "get_ticket":
        return json.dumps(w["tickets"].get(a.get("ticket_id"), {"error": "no such ticket"}))
    if name == "get_release":
        return json.dumps({"service": a.get("service"), "version": w["rel"].get(a.get("service"))})
    if name == "get_oncall":
        return json.dumps({"team": a.get("team"), "person": w["oncall"].get(a.get("team"))})
    if name == "read_file":
        return w["files"].get(a.get("path"), "error: no such file")
    return json.dumps({"ok": True})


def run_tools(seed: int, tokens: int) -> list[dict]:
    base, tasks, world = tool_context(seed, tokens)
    rows = []
    for i, t in enumerate(tasks):
        t0, msgs, made, bad, ptok, cached = time.time(), base + [{"role": "user", "content": t["q"]}], [], 0, None, None
        end, text = "steps", ""
        for step in range(6):
            m, u = chat(msgs, 500, TOOLS)
            if step == 0:
                ptok, cached = u.get("prompt_tokens"), (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            calls = m.get("tool_calls") or []
            text = m.get("content") or ""
            if not calls:
                end = "reply"
                break
            msgs.append({"role": "assistant", "content": text, "tool_calls": calls})
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"]["arguments"])
                    assert isinstance(args, dict)
                except (ValueError, AssertionError):
                    bad += 1
                    args = {"__invalid__": c["function"]["arguments"]}
                made.append([name, args])
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": answer_tool(world, name, args)})
        acts = [c for c in made if c[0] not in READS]
        rows.append(dict(suite="tools", ctx=seed, i=i, kind=t["kind"], ok=acts == t["want"] and bad == 0 and end == "reply", want=t["want"],
                         got=made, end=end, text=text[:200], bad_json=bad, relook=len(made) - len(acts), prompt=ptok, cached=cached,
                         s=round(time.time() - t0, 1)))
    return rows


# ------------------------------------------------------------------------------------------------ run / compare
def cmd_run(a) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = start(a.arm)
    res.update(label=a.label, seed=a.seed, at=time.strftime("%F %T"), rows=[])
    plan = []
    for suite, spec, off in ((run_needles, a.needles, 0), (run_tools, a.tools, 500)):
        n128, n200 = (int(x) for x in spec.split(","))
        plan += [(suite, a.seed + off + i, 128000 if i < n128 else 200000) for i in range(n128 + n200)]
    for suite, seed, tokens in plan:
        rows = suite(seed, tokens)
        for r in rows:
            r["size"] = tokens
        res["rows"] += rows
        c = [r["cached"] or 0 for r in rows[1:]]
        print(f"{a.label} {rows[0]['suite']} ctx {seed}: {sum(r['ok'] for r in rows)}/{len(rows)}  prompt {rows[0]['prompt']}  "
              f"reused (least) {min(c) if c else 0}  {sum(r['s'] for r in rows):.0f} s", flush=True)
        (OUT / f"{a.label}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"{a.label} done: arm {res['arm']}, {res['slots']} slots, {res['engine']}", flush=True)
    return 0


def load(names: str) -> list[dict]:
    return [json.loads((OUT / f"{n}.json").read_text()) for n in names.split(",")]


def cmd_compare(a) -> int:
    off, on = load(a.off), load(a.on)
    for d in off + on:
        print(f"{d['label']:12s} arm {d['arm']:3s} {d['slots']} slots  {d['engine']}  {d['at']}")
        if (d in on) != (d["arm"] == "on"):
            sys.exit("the arms do not match the labels")
    key = lambda r: (r["suite"], r["ctx"], r["i"])
    T = [{key(r): r for r in d["rows"]} for d in off + on]
    keys = sorted(T[0])
    if any(sorted(t) != keys for t in T):
        sys.exit("the runs do not hold the same questions")
    no = len(off)
    for suite in ("needles", "tools"):
        ks = [k for k in keys if k[0] == suite]
        if not ks:
            continue
        print(f"\n{suite}: {len(ks)} questions on {len({k[1] for k in ks})} contexts")
        groups = [("all", ks)] + [(x, [k for k in ks if T[0][k]["kind"] == x]) for x in dict.fromkeys(T[0][k]["kind"] for k in ks)]
        groups += [(f"{s // 1000}K", [k for k in ks if T[0][k]["size"] == s]) for s in sorted({T[0][k]["size"] for k in ks})]
        for name, g in groups:
            sc = [sum(t[k]["ok"] for k in g) for t in T]
            print(f"  {name:7s} of {len(g):3d}   off {sc[:no]}   on {sc[no:]}")
        # per question: on's mean minus off's mean; the contexts are resampled (questions on one context are not independent)
        diff = {k: sum(t[k]["ok"] for t in T[no:]) / len(on) - sum(t[k]["ok"] for t in T[:no]) / len(off) for k in ks}
        ctx = sorted({k[1] for k in ks})
        by = {c: [diff[k] for k in ks if k[1] == c] for c in ctx}
        rnd = random.Random(1)
        bs = []
        for _ in range(20000):
            xs = [v for c in rnd.choices(ctx, k=len(ctx)) for v in by[c]]
            bs.append(sum(xs) / len(xs))
        bs.sort()
        m = sum(diff.values()) / len(diff)
        print(f"  on - off: {100 * m:+.2f} points, 95% interval {100 * bs[499]:+.2f} .. {100 * bs[19499]:+.2f} (contexts resampled)")

        def flips(x, y):
            return sum(x[k]["ok"] and not y[k]["ok"] for k in ks), sum(y[k]["ok"] and not x[k]["ok"] for k in ks)

        labels = [d["label"] for d in off + on]
        for i in range(len(T)):
            for j in range(i + 1, len(T)):
                b, c = flips(T[i], T[j])
                n = b + c
                p = min(1.0, 2 * sum(math.comb(n, z) for z in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
                print(f"  {labels[i]} vs {labels[j]}: only the first right {b}, only the second right {c}  (sign test p {p:.2f})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("label")
    p.add_argument("--arm", choices=("off", "on"), required=True)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--needles", default="8,4")
    p.add_argument("--tools", default="6,2")
    p = sub.add_parser("compare")
    p.add_argument("--off", required=True)
    p.add_argument("--on", required=True)
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
