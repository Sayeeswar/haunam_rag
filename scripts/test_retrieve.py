"""Offline test of src/retrieve.py: no model, no network.

Uses vectors already stored in the FAISS index as query vectors (faiss reconstruct),
so "a query like q148" stands in for a text query.

Run: .venv/Scripts/python.exe scripts/test_retrieve.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retrieve import Retriever, print_results  # noqa: E402

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(f"  [{'ok' if cond else 'FAIL'}] {msg}")
    if not cond:
        failures.append(msg)


def generic_checks(results, k: int) -> None:
    refs = [r.ref_id for r in results]
    check(len(results) == k, f"{k} results")
    check(len(refs) == len(set(refs)), "no duplicate ref_ids")
    scores = [r.score for r in results]
    check(scores == sorted(scores, reverse=True), "scores sorted descending")
    check(all(r.reasons for r in results), "every result has reasons")
    check(all(r.source in ("vector", "bm25", "graph", "vector+bm25", "vector+graph",
                           "bm25+graph", "vector+bm25+graph") for r in results), "valid sources")
    check(all((r.bm25_score is not None) == ("bm25" in r.source) for r in results),
          "bm25_score set exactly for BM25 hits")
    check(all((r.vector_score is not None) == ("vector" in r.source) for r in results),
          "vector_score set exactly for vector hits")
    check(all(r.links for r in results if "graph" in r.source), "graph results have links")
    check(all(r.matched_chunks for r in results if "vector" in r.source),
          "vector hits list their matched chunks")
    check(all(r.pdf_page is not None for r in results), "every result has a pdf_page")
    json.dumps([r.to_dict() for r in results], ensure_ascii=False)


def link_from(result, rel: str, via: str, concept: str | None = None) -> bool:
    return any(link["rel"] == rel and link["via"] == via
               and (concept is None or concept in link.get("concepts", []))
               for link in result.links)


def main() -> None:
    r = Retriever()   # lazy model: never loaded because we only search by vector
    k = 8

    # ------------------------------------------------------------ q148
    print("\n=== query = stored vector of q148 'Then how to gain control of mind?' ===")
    vec = r.ref_vector("q148")
    plain = r.retrieve_by_vector(vec, k=k, use_graph=False)
    print("vector only:", ", ".join(f"{x.label} {x.score:.3f}" for x in plain))
    res = r.retrieve_by_vector(vec, k=k)
    print_results(res)
    by = {x.ref_id: x for x in res}
    generic_checks(res, k)
    check(all(x.source == "vector" for x in plain), "--no-graph gives vector-only results")
    check(res[0].ref_id == "q148", "q148 itself ranks first")
    check(len({"q151", "q163", "q149", "q150"} & {x.ref_id for x in plain}) >= 2,
          "vector hits are other mind-control questions")
    check("q147" in by and link_from(by["q147"], "depends_on", "q148"),
          "q147 is in via depends_on from q148")
    # q149 scores just around the k=8 cut-off (0.849 vs 0.850 with AGREEMENT_BONUS 0.02),
    # so check the link itself on a slightly longer list.
    wider = {x.ref_id: x for x in r.retrieve_by_vector(vec, k=12)}
    check("q149" in wider and link_from(wider["q149"], "next", "q148"),
          "q149 is linked via next from q148 (top 12)")
    check(by["q148"].text == r.qa["q148"]["answer"], "result text is the full answer")
    check(by["q148"].standalone_question is not None, "standalone_question carried")
    check(by["q148"].topics == ["Mind control"], "topic labels resolved")

    # ------------------------------------------------------------ q085
    print("\n=== query = stored vector of q085 'what is the necessity of sense control?' ===")
    vec = r.ref_vector("q085")
    res = r.retrieve_by_vector(vec, k=k, query="what is the necessity of sense control?")
    print_results(res)
    by = {x.ref_id: x for x in res}
    generic_checks(res, k)
    for ref in ("q082", "q355", "q125"):
        check(ref in by and any(link["rel"] == "concept"
                                and "concept:indriya_nigraha" in link.get("concepts", [])
                                for link in by[ref].links),
              f"{ref} linked via concept indriya_nigraha")
    check(any("Indriya nigraha" in s for s in by["q082"].reasons),
          "reason names the concept Indriya nigraha")
    # Graph alone (q085's own neighbours, no other seeds): concept links must survive
    cands = {}
    r._by_concept(by["q085"], None,
                  lambda ref, score, reason, link: cands.setdefault(ref, (score, reason, link)))
    print("  q085 concept neighbours:",
          {ref: (round(v[0], 3), v[2]["concepts"][:2]) for ref, v in cands.items()})
    check({"q082", "q355"} <= set(cands), "q085's concept neighbours include q082 and q355")
    check(all(not c.endswith(("manas", "god", "atma")) for v in cands.values()
              for c in v[2]["concepts"]), "common concepts (manas, god, atma) never used")

    # ------------------------------------------------------------ section
    print("\n=== query = stored vector of section 'Sixteen Skills' ===")
    res = r.retrieve_by_vector(r.ref_vector("sec_sixteen_skills"), k=k)
    print_results(res)
    by = {x.ref_id: x for x in res}
    generic_checks(res, k)
    check(res[0].ref_id == "sec_sixteen_skills" and res[0].kind == "section",
          "section is the top hit, kind=section")
    check(res[0].text == r.sections["sec_sixteen_skills"]["text"], "section text is the full text")
    check("q441" in by and link_from(by["q441"], "follows", "sec_sixteen_skills"),
          "q441 (the question the section follows) is added")

    # ------------------------------------------------------------ query concepts
    # Real chat query whose answer is spread over Q241-Q244 (dharma of mind, buddhi,
    # chitta, ahamkar). Vector search alone found none of them. q153's vector ("difference
    # between Mind and Buddhi", the real query's 3rd vector hit) stands in for the query.
    query = "How do the mind, buddhi, chitta and ahamkar work together when a thought arises?"
    print(f"\n=== query concepts: q153's vector + {query!r} ===")
    named = r.query_concepts(query)
    print("  named concepts:", named)
    check(named == ["concept:manas", "concept:buddhi", "concept:chitta", "concept:ahamkar"],
          "query names manas, buddhi, chitta, ahamkar (in order)")
    vec = r.ref_vector("q153")
    plain = {x.ref_id for x in r.retrieve_by_vector(vec, k=k, query=query, use_graph=False)}
    res = r.retrieve_by_vector(vec, k=k, query=query)
    print_results(res)
    by = {x.ref_id: x for x in res}
    generic_checks(res, k)
    check(not {"q241", "q242", "q243", "q244"} & plain, "vector search alone misses Q241-Q244")
    for ref in ("q241", "q242", "q243", "q244"):
        check(ref in by and any(link["rel"] == "query_concept" for link in by[ref].links),
              f"{ref} added via query concept")
    check(by["q153"].vector_score is not None, "q153 (the vector hit) is still in")
    # One named concept, or none: unchanged
    one = r.retrieve_by_vector(vec, k=k, query="what is the mind?")
    check(not any(link["rel"] == "query_concept" for x in one for link in x.links),
          "a query naming one concept adds no query-concept results")

    # ------------------------------------------------------------ BM25
    print("\n=== BM25 ===")
    from bm25 import BM25, tokenize
    check(tokenize("Swami, what are the Thoughts of the mind?") == ["thought", "mind"],
          "tokenize: stopwords dropped, plural stemmed")
    bm = BM25(["the dharma of chitta is memory", "mind is a river of thoughts", "buddhi decides"])
    top = bm.search("What is chitta?", n=3)
    check(top and top[0][0] == 0 and len(top) == 1, "BM25: only the doc with the term, ranked first")
    check(bm.search("the of is", n=3) == [], "BM25: a stopword-only query finds nothing")

    # A query the vector (q148: mind control) knows nothing about, by keyword only.
    query = "What is the dharma of Chitta?"
    vec = r.ref_vector("q148")
    no_kw = {x.ref_id for x in r.retrieve_by_vector(vec, k=k, query=query, use_bm25=False,
                                                    use_graph=False)}
    res = r.retrieve_by_vector(vec, k=k, query=query, use_graph=False)
    by = {x.ref_id: x for x in res}
    print("  with BM25:", ", ".join(f"{x.label} [{x.source}] {x.score:.3f}" for x in res))
    generic_checks(res, k)
    check("q243" not in no_kw, "vector alone (q148's vector) misses Q243")
    top_chunk = r.chunks[r.bm25.search(query, n=1)[0][0]]["ref_id"]
    check(top_chunk == "q243", "BM25's best chunk for the query is Q243's")
    # q148's vector is unrelated to the query, so a BM25-only Q243 (starting from its
    # cosine to that vector) ranks low in the combined list. Test the BM25 step itself.
    found: dict = {}
    r._bm25_hits(query, np.asarray(vec, dtype="float32"), 20, found, set())
    check("q243" in found and found["q243"].bm25_score == 1.0 and found["q243"].vector_score is None
          and any(s.startswith("keyword match") for s in found["q243"].reasons),
          "BM25 step adds Q243 (no vector match) as the best keyword match, with a reason")
    check(not any("bm25" in x.source for x in r.retrieve_by_vector(vec, k=k, use_graph=False)),
          "no query text: no BM25")

    # ------------------------------------------------------------ rerank
    print("\n=== rerank (fake cross-encoder) ===")
    from retrieve import RERANK_WEIGHT, _sigmoid_if_logits

    class FakeReranker:
        def __init__(self, available=True):
            self.available, self.pairs = available, []

        def predict(self, pairs):
            self.pairs = pairs
            if not self.available:
                return None
            return [0.95 if "dharma of Chitta" in p else 0.10 for _, p in pairs]

    # q242's vector ("What is the Dharma of Buddhi?") is related, so Q243 is in the pool
    # but not first; the fake cross-encoder must move it to the top.
    vec = r.ref_vector("q242")
    fake = FakeReranker()
    r.reranker = fake
    first = r.retrieve_by_vector(vec, k=k, query=query, use_graph=False)
    print("  first stage:", ", ".join(f"{x.label} {x.score:.3f}" for x in first))
    check(first[0].ref_id != "q243", "first stage: Q243 not first")
    res = r.retrieve_by_vector(vec, k=k, query=query, use_graph=False, rerank=True)
    print("  reranked:", ", ".join(f"{x.label} {x.score:.3f}" for x in res))
    generic_checks(res, k)
    check(fake.pairs and all(q == query for q, _ in fake.pairs)
          and len(fake.pairs) >= 2 * k, "rerank: (query, passage) pairs for the whole pool")
    check(res[0].ref_id == "q243" and res[0].rerank_score == 0.95, "rerank: Q243 moves to the top")
    top = res[0]
    check(abs(top.score - (RERANK_WEIGHT * 0.95 + (1 - RERANK_WEIGHT) * top.first_score)) < 1e-9,
          "rerank: score = weighted cross-encoder + first stage")
    check(top.reasons[0].startswith("reranked: relevance 0.95"), "rerank: reason first")
    r.reranker = FakeReranker(available=False)
    off = r.retrieve_by_vector(vec, k=k, query=query, use_graph=False, rerank=True)
    check([x.ref_id for x in off] == [x.ref_id for x in first]
          and all(x.rerank_score is None for x in off), "rerank unavailable: first-stage order kept")
    s = _sigmoid_if_logits([-2.0, 0.0, 3.0])
    check(s[0] < 0.5 < s[2] and abs(s[1] - 0.5) < 1e-9, "logits turned into 0..1")
    check(_sigmoid_if_logits([0.2, 0.9]) == [0.2, 0.9], "probabilities kept as they are")
    check(r.searcher.model._model is None, "BGE model was never loaded (rerank tests)")

    # ------------------------------------------------------------ keep the top hit's exchange
    print("\n=== top hit keeps its follow-up (Q15 -> Q16) ===")
    r.reranker = FakeReranker(available=False)
    pq = "Does everything in life happen according to prarabda?"
    small = r.retrieve_by_vector(r.ref_vector("q015"), k=3, query=pq)
    print("  k=3:", ", ".join(f"{x.label} {x.score:.3f}" for x in small))
    check([x.ref_id for x in small] == ["q015", "q014", "q016"],
          "top 3: Q15, its premise Q14, its follow-up Q16")
    tiny = r.retrieve_by_vector(r.ref_vector("q015"), k=2, query=pq)
    print("  k=2:", ", ".join(f"{x.label} {x.score:.3f}" for x in tiny))
    check([x.ref_id for x in tiny] == ["q015", "q014"],
          "k=2: the premise is not pushed out by the follow-up (no unrelated slot to give)")
    mid = r.retrieve_by_vector(r.ref_vector("q015"), k=2, query=pq, exclude={"q014"})
    print("  k=2, Q14 excluded:", ", ".join(f"{x.label} {x.score:.3f}" for x in mid))
    check([x.ref_id for x in mid][0] == "q015", "Q15 still first")
    wider = r.retrieve_by_vector(r.ref_vector("q015"), k=4, query=pq)
    check(all(not s.startswith("kept:") for x in wider for s in x.reasons),
          "nothing 'kept' when the exchange already ranks in the top k")
    check([x.score for x in small] == sorted((x.score for x in small), reverse=True),
          "kept: still sorted by score")
    flat = r.retrieve_by_vector(r.ref_vector("q015"), k=3, use_graph=False, query=pq)
    check(all(not x.reasons or not x.reasons[0].startswith("kept:") for x in flat),
          "no graph: nothing kept")

    # ------------------------------------------------------------ exclude / misc
    res = r.retrieve_by_vector(r.ref_vector("q148"), k=k, exclude={"q148"})
    check("q148" not in {x.ref_id for x in res}, "exclude drops a doc")
    check(r.searcher.model._model is None, "BGE model was never loaded")

    print(f"\n{'ALL OK' if not failures else f'{len(failures)} FAILED: {failures}'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
