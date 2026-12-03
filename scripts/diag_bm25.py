"""BM25 hits for a query (offline): best chunks, and where a ref lands in the hybrid list.

Run: .venv/Scripts/python.exe -X utf8 scripts/diag_bm25.py "What is the dharma of Chitta?" [ref] [stand-in ref]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bm25 import tokenize  # noqa: E402
from retrieve import Retriever  # noqa: E402

query = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else None
like = sys.argv[3] if len(sys.argv) > 3 else "q148"
r = Retriever()
print("tokens:", tokenize(query))
hits = r.bm25.search(query, n=10)
for row, score in hits:
    c = r.chunks[row]
    print(f"  {score:6.2f}  {c['chunk_id']:<10} {(c.get('question') or c.get('title') or '')[:70]}")
if ref:
    res = r.retrieve_by_vector(r.ref_vector(like), k=60, query=query, use_graph=False)
    for rank, x in enumerate(res, 1):
        if x.ref_id == ref:
            print(f"{ref}: rank {rank}, score {x.score:.3f}, source {x.source}, bm25 {x.bm25_score}, "
                  f"reasons {x.reasons}")
            break
    else:
        print(f"{ref}: not in the top 60")
