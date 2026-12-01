"""Count the corpora by token class, test holdouts across sources, and (with --out) write vocabulary B:
en + kana + CJK punctuation + single Shift_JIS kanji + multi-kanji tokens seen in the corpora + tokens outside the cjk
subset that the assistant corpora use at least --min times (and the local code --min-src times).

Corpora in corpus/ (not in git): corpus.py writes claude_/pi_/codex_{assistant,user}.txt from this PC's session logs,
gen_corpus.py writes gen_assistant.txt (60 Japanese / English / code answers of the running engine), and src_code.txt is
up to 3 MB of text files from each git repository under ~/src/github.com.  draft_vocab_ja_en_code.bin (58,625 ids) is

    build_vocab.py --min 20 --min-src 50 --out draft_vocab_ja_en_code.bin
"""
import argparse, pickle, sys
from array import array
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "terminal/tools"))
import strata_tokenizer as ST
from draft_vocab import scripts_of, token_text

HERE = Path(__file__).parent
G = str(Path.home() / ".local/share/strata/Strata-data/models/unsloth-UD-IQ2_XS/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf")
D = str(Path(__file__).resolve().parents[3] / "terminal/data") + "/"
ap = argparse.ArgumentParser()
ap.add_argument("--min", type=int, default=20, help="an outside token joins when the assistant corpora use it this often")
ap.add_argument("--min-src", type=int, default=0, help="0: no code corpus; else an outside token joins when the local code uses it this often")
ap.add_argument("--out")
a = ap.parse_args()

tok = ST.Tokenizer.from_gguf(G)
cjk = list(array("i", Path(D + "draft_vocab.bin").read_bytes()))
en = set(array("i", Path(D + "draft_vocab_en.bin").read_bytes()))


def enc(s, codec):
    try:
        s.encode(codec); return True
    except UnicodeEncodeError:
        return False


cls = {}
for i in cjk:
    t = token_text(tok, i)
    k = scripts_of(t) if t is not None else set()
    if i in en: c = "en"
    elif "hangul" in k: c = "hangul"
    elif "han" in k:
        han = "".join(ch for ch in t if scripts_of(ch) == {"han"})
        c = ("han1" if len(han) == 1 else "hanN") if enc(han, "cp932") else "han_not_jp"
    elif "kana" in k: c = "kana"
    elif "cjk_punct" in k: c = "cjk_punct"
    else: c = "other"
    cls[i] = c

cache = HERE / "counts.pkl"
counts = pickle.loads(cache.read_bytes()) if cache.exists() else {}
for f in sorted((HERE / "corpus").glob("*.txt")):
    if f.stem in counts:
        continue
    cnt = Counter()
    for piece in f.read_text(encoding="utf-8").split("\x1e"):
        cnt.update(tok.encode(piece))
    counts[f.stem] = cnt
    cache.write_bytes(pickle.dumps(counts))

for name, cnt in counts.items():
    tot = sum(cnt.values())
    by = Counter()
    for i, c in cnt.items():
        by[cls.get(i, "outside")] += c
    print(f"{name:18s} {tot:9d} tok  " + "  ".join(f"{k} {v / tot:.2%}" for k, v in by.most_common()))

# vocabulary B
hanN = {i for cnt in counts.values() for i in cnt if cls.get(i) == "hanN"}
asst = Counter()
for name, cnt in counts.items():
    if name.endswith("_assistant"):
        asst.update(cnt)
src = counts.get("src_code", Counter())
from_src = {i for i, c in src.items() if i not in cls and a.min_src and c >= a.min_src}
outside = {i for i, c in asst.items() if i not in cls and c >= a.min} | from_src
keep = [i for i in cjk if cls[i] in ("en", "kana", "cjk_punct", "han1")]
B = keep + sorted(hanN) + sorted(outside)
print(f"\nB: {len(B)} ids = {len(keep)} (en, kana, punct, single kanji) + {len(hanN)} multi-kanji seen + {len(outside)} outside (>= {a.min})")


def miss(cnt, ids):
    s = set(ids); tot = sum(cnt.values())
    return sum(c for i, c in cnt.items() if i not in s) / tot


for name, cnt in counts.items():
    print(f"  {name:18s} undraftable: cjk {miss(cnt, cjk):.2%}  en {miss(cnt, en):.2%}  B {miss(cnt, B):.2%}")

# leave one source out: B built without that source, tested on it
for held in ("claude", "pi", "codex", "gen"):
    if not any(n.startswith(held) for n in counts):
        continue
    hn = {i for n, cnt in counts.items() if not n.startswith(held) for i in cnt if cls.get(i) == "hanN"}
    ao = Counter()
    for n, cnt in counts.items():
        if n.endswith("_assistant") and not n.startswith(held): ao.update(cnt)
    out = {i for i, c in ao.items() if i not in cls and c >= a.min} | from_src
    Bh = keep + sorted(hn) + sorted(out)
    for n, cnt in counts.items():
        if n.startswith(held):
            print(f"  held out {n:18s}: B without it {len(Bh)} ids, undraftable {miss(cnt, Bh):.2%} (cjk {miss(cnt, cjk):.2%})")

if a.out:
    Path(a.out).write_bytes(array("i", B).tobytes())
    print("wrote", a.out)
