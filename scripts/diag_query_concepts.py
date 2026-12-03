"""Diagnose why a query's named concepts (e.g. chitta / chittam) don't bring in their
questions. Offline: stored vectors stand in for the query vector, no model loaded.

Run: .venv/Scripts/python.exe scripts/diag_query_concepts.py ["query text"] [stand-in ref_id]
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import rank_bm25  # noqa: F401
except ImportError:   # BM25 is not needed here; let retrieve.py import without it
    sys.modules["rank_bm25"] = types.SimpleNamespace(
        BM25Okapi=lambda corpus, **kw: types.SimpleNamespace(get_scores=lambda q: []))

from retrieve import Retriever, print_results  # noqa: E402

query = sys.argv[1] if len(sys.argv) > 1 else \
    "How do the mind, buddhi, chitta and ahamkara work together when a thought arises?"
like = sys.argv[2] if len(sys.argv) > 2 else "q151"

r = Retriever()
named = r.query_concepts(query)
print("query:", query)
print("named concepts:", named)
for c in ("concept:chitta", "concept:ahamkar"):
    info = r.concepts.get(c)
    print(f"  {c}: pattern={info['pattern'].pattern if info and info['pattern'] else None}")
for word in ("chitta", "chittam", "chittha", "citta", "chitt"):
    hits = [c for c, i in r.concepts.items() if i["pattern"] is not None and i["pattern"].search(word)]
    print(f"  '{word}' matches: {hits}")
res = r.retrieve_by_vector(r.ref_vector(like), k=8, query=query, use_bm25=False)
print_results(res)
