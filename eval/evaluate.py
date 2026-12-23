"""How often do the top 15 come from the right occupation? Run: python eval/evaluate.py [resume folder]

The folder a resume sits in is a rough label only. It says nothing about who is the best candidate, so use this to compare
methods and catch regressions, and use recruiter judgements to measure real quality.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ranker import search, store                              # noqa: E402
from ranker.jd import parse_jd                               # noqa: E402

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "resumes"
store.ingest_in_subprocess(folder)
index = search.Index.build(store.load(folder))
texts = ["\n".join(c[1] for c in d["chunks"]) for d in index.docs]
bm25, sizes, table, lengths = search.BM25(texts), [len(t) for t in texts], {}, []

for path in sorted((ROOT / "eval" / "jds").glob("*.txt")):
    jd = parse_jd(path.read_text(encoding="utf-8"))
    hits = lambda docs: np.mean([d["pool"] == path.stem for d in docs])
    base = np.mean([d["pool"] == path.stem for d in index.docs])
    kw = bm25.scores(jd["text"])
    vec = np.full(len(index.docs), -1.0)
    np.maximum.at(vec, index.owner, index.vectors @ search.embed([jd["text"][:2000]], query=True)[0])
    start = time.perf_counter()
    q = search.Query(jd["title"], jd["text"], jd["requirements"], jd["min_years"], jd["min_education"])
    res = search.rank(index, q)["results"]
    took = time.perf_counter() - start
    top = lambda s: [index.docs[i] for i in np.argsort(-s, kind="stable")[:15]]
    table[path.stem] = (base, hits(top(kw)), hits(top(vec)), hits([r["doc"] for r in res[:15]]), res[0]["score"], res[14]["score"], took)
    n = [len("".join(c[1] for c in r["doc"]["chunks"])) for r in res]
    lengths.append(np.corrcoef(n, [r["score"] for r in res])[0, 1])

print(f"{'Top 15 from the right folder':30}{'chance':>8}{'keyword':>9}{'embed':>8}{'ranker':>8}{'score 1':>9}{'score 15':>9}{'secs':>7}")
for name, row in [*table.items(), ("AVERAGE", np.mean(list(table.values()), axis=0))]:
    print(f"{name:30}" + "".join(f"{v:>{w}.0%}" for v, w in zip(row[:4], (8, 9, 8, 8))) + f"{row[4]:>9.1f}{row[5]:>9.1f}{row[6]:>7.1f}")
print(f"Correlation of score with resume length: {np.mean(lengths):.2f} (0 means longer resumes get no advantage)")
