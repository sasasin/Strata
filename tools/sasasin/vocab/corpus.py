"""Dump what the model side wrote (text, thinking where readable, tool inputs) and what the user wrote, per source, to
corpus/<source>_<role>.txt (pieces separated by \\x1e)."""
import glob, json
from pathlib import Path

H = Path.home()
OUT = Path(__file__).parent / "corpus"
OUT.mkdir(exist_ok=True)


def s(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) if x else ""


def claude(m, put):
    msg = m.get("message") or {}
    role = msg.get("role")
    c = msg.get("content")
    if role == "user":
        if isinstance(c, str):
            c = [{"type": "text", "text": c}]
        for b in c or []:
            if isinstance(b, dict) and b.get("type") == "text" and not b["text"].startswith("<"):
                put("user", b["text"])
    elif role == "assistant":
        for b in c or []:
            if b.get("type") == "text":
                put("assistant", b["text"])
            elif b.get("type") == "thinking":
                put("assistant", b.get("thinking", ""))
            elif b.get("type") == "tool_use":
                inp = b.get("input") or {}
                for key in ("command", "content", "new_string", "prompt", "description"):
                    if isinstance(inp.get(key), str):
                        put("assistant", inp[key])


def pi(m, put):
    if m.get("type") != "message":
        return
    msg = m["message"]
    role = msg.get("role")
    c = msg.get("content")
    if isinstance(c, str):
        c = [{"type": "text", "text": c}]
    for b in c or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if role == "user" and t == "text":
            put("user", b["text"])
        elif role == "assistant":
            if t == "text":
                put("assistant", b["text"])
            elif t == "thinking":
                put("assistant", b.get("thinking", ""))
            elif t == "toolCall":
                a = b.get("arguments") or {}
                for v in (a.values() if isinstance(a, dict) else [a]):
                    put("assistant", s(v))


def codex(m, put):
    if m.get("type") != "response_item":
        return
    p = m["payload"]
    t = p.get("type")
    if t == "message":
        for b in p.get("content") or []:
            if p.get("role") == "assistant" and b.get("type") == "output_text":
                put("assistant", b["text"])
            elif p.get("role") == "user" and b.get("type") == "input_text" and not b["text"].startswith(("<", "# AGENTS")):
                put("user", b["text"])
    elif t == "custom_tool_call":
        put("assistant", s(p.get("input")))
    elif t == "function_call":
        put("assistant", s(p.get("arguments")))


SRC = {
    "claude": (claude, glob.glob(str(H / ".claude/projects/*/*.jsonl"))),
    "pi": (pi, glob.glob(str(H / ".pi/agent/sessions/**/*.jsonl"), recursive=True)),
    "codex": (codex, glob.glob(str(H / ".codex/sessions/**/*.jsonl"), recursive=True)),
}
for name, (fn, files) in SRC.items():
    buf = {"assistant": [], "user": []}
    put = lambda role, text: text and buf[role].append(text)
    for f in files:
        for line in open(f, encoding="utf-8", errors="ignore"):
            try:
                fn(json.loads(line), put)
            except Exception:
                pass
    for role, ts in buf.items():
        (OUT / f"{name}_{role}.txt").write_text("\x1e".join(ts), encoding="utf-8")
        print(name, role, len(files), "files", len(ts), "pieces", sum(map(len, ts)), "chars", flush=True)
