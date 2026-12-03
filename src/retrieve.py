"""Hybrid retrieval over the book: vector + BM25 + knowledge graph, then a cross-encoder.

1. Vector search (embed.py's FAISS index): fetch FETCH_FACTOR * k chunks and merge the
   chunks of one Q&A/section into one hit per ref_id (best chunk score, chunks listed).
1b. BM25 keyword search (bm25.py) over the same chunks, when the query text is given.
   Chunks scoring >= BM25_MIN_RATIO of the best are merged per ref_id the same way. A doc
   only BM25 found gets its cosine to the query (from the stored vectors) as base score;
   every BM25 hit adds BM25_WEIGHT * (its BM25 score / best BM25 score).
2. Graph expansion (graph.py's GraphML) of the top GRAPH_SEEDS direct hits, one hop:
     depends_on   the question the hit needs to be understood (follow-up -> its premise)
     prev / next  the neighbouring questions of the same session (and sections in between)
     concept      other docs sharing the hit's RARE concepts (idf >= MIN_CONCEPT_IDF),
                  weighted by idf, boosted when the concept is in the hit's question or
                  matches the query text
     topic        other questions under the same book-index topic (the ones closest to
                  the query vector)
   Every neighbour records why it was added (Result.reasons / Result.links).
   Query concepts: when the query names MIN_QUERY_CONCEPTS+ concepts (e.g. "mind, buddhi,
   chitta and ahamkar"), the questions that ask about those concepts are added even if
   no vector hit leads to them. Preferred: a run of adjacent questions that together
   cover the most named concepts (Q241-Q244: the dharma of mind, buddhi, chitta and
   ahamkar); a concept the run misses gets the question closest to the query vector.
3. First-stage score: a direct hit keeps its (vector/BM25) score. A graph neighbour gets
   parent score * relation factor. A doc found both ways gets
   max(direct, graph) + AGREEMENT_BONUS * graph.
4. Rerank (cross-encoder RERANK_MODEL, query + question + best chunk): the top
   max(RERANK_POOL, 2k) by first-stage score are rescored as
   RERANK_WEIGHT * cross-encoder + (1 - RERANK_WEIGHT) * first stage. The first stage
   keeps a say, so context the graph added (a follow-up's premise) is not dropped just
   because it reads as off-topic on its own. If the model can't load, this step is
   skipped (logged once). Top k are returned.

API (for app.py):
    r = Retriever(model=already_loaded_bge)      # model=None loads BGE lazily, on first text query
    results = r.retrieve("how to control the mind", k=8)   # use_graph / use_bm25 / rerank
    results = r.retrieve_by_vector(vec, k=8)     # precomputed query vector (offline tests)

Run:  python src/retrieve.py --query "how to control the mind" -k 8
      python src/retrieve.py --query "..." --no-graph --no-bm25 --no-rerank   to compare
      python src/retrieve.py --like q148                       offline: use q148's stored vector
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bm25 import BM25  # noqa: E402
from embed import (QA_CONTEXT_PATH, QA_PATH, SECTIONS_PATH, Searcher,  # noqa: E402
                   clean_question, embed_query, load_model, read_jsonl)
from graph import GRAPH_PATH  # noqa: E402

log = logging.getLogger("retrieve")

# ------------------------------------------------------------------ weights
# Vector search
FETCH_FACTOR = 4            # chunks fetched = FETCH_FACTOR * k, then merged per Q&A/section
GRAPH_SEEDS = 5             # how many of the top direct hits get graph neighbours

# Relation factors: neighbour score = parent hit score * factor
DEPENDS_ON_FACTOR = 0.95    # the question a follow-up refers to: almost as relevant as the hit
FOLLOWUP_FACTOR = 0.85      # the next question, when it depends on the hit
NEXT_FACTOR = 0.80          # the next question of the same session
PREV_FACTOR = 0.80          # the previous question of the same session
SECTION_FACTOR = 0.85       # section <-> the question it comes right after (its context)
CONCEPT_FACTOR = 0.85       # shared rare concepts, scaled by overlap / CONCEPT_OVERLAP_FULL
TOPIC_FACTOR = 0.75         # same book-index topic

# Concepts. A shared concept contributes idf * focus(hit) * focus(neighbour) [* query boost],
# focus = how central the concept is to that doc. The overlap is the sum over shared concepts.
MIN_CONCEPT_IDF = 2.0           # idf 2.0 = in <= 13.5% of the 498 docs; Manas (0.63), God, Atma... ignored
IN_QUESTION_FOCUS = 1.5         # concept is named in the doc's question
REPEATED_FOCUS = 1.0            # mentioned 2+ times in the doc
SINGLE_MENTION_FOCUS = 0.5      # mentioned once, in passing
QUERY_MATCH_BOOST = 1.5         # concept name/alias appears in the query text
MIN_ANCHOR = 3.0                # at least one shared concept must contribute this much alone
MIN_CONCEPT_OVERLAP = 4.0       # weaker overlaps are not worth a link
CONCEPT_OVERLAP_FULL = 10.0     # overlap that earns the full CONCEPT_FACTOR
MAX_REASON_CONCEPTS = 3         # concept names shown in one reason
MAX_CONCEPT_NEIGHBOURS = 3      # per seed hit
MAX_TOPIC_NEIGHBOURS = 2        # per seed hit and topic

# Query concepts: questions whose question names a concept named in the query.
# Score = best seed score * factor, so they rank among the top direct hits.
MIN_QUERY_CONCEPTS = 2          # fewer named concepts: vector search handles it alone
MAX_QUERY_CONCEPTS = 6          # use at most the first 6 concepts named
QUERY_RUN_FACTOR = 0.98         # question in the best run of adjacent questions
QUERY_CONCEPT_FACTOR = 0.92     # closest question for a concept the run does not cover
MIN_RUN_COVERAGE = 2            # a run must cover this many named concepts to count

# The best hit's premise / follow-up (depends_on, followup links) is kept in the top k
KEEP_TOP_CONTEXT = 2        # at most this many (premise + follow-up)

# BM25 keyword search
BM25_MIN_RATIO = 0.35       # keep chunks scoring >= this share of the best BM25 score
BM25_WEIGHT = 0.05          # bonus for a BM25 hit: BM25_WEIGHT * score / best score

# Merging
AGREEMENT_BONUS = 0.02         # found by vector AND graph: max(vector, graph) + AGREEMENT_BONUS * graph
                                # (kept small: good hits' cosines differ by only ~0.01-0.05)

# Cross-encoder rerank
RERANK_MODEL = "BAAI/bge-reranker-base"   # ~1.1 GB, downloaded on first use; pairs with BGE
RERANK_POOL = 24            # candidates rescored (at least 2k)
RERANK_WEIGHT = 0.7         # final = 0.7 * cross-encoder (0..1) + 0.3 * first-stage score
RERANK_MAX_LENGTH = 512     # tokens per (query, passage) pair
RERANK_DOC_WORDS = 300      # passage words shown to the cross-encoder (question + best chunk)


# ------------------------------------------------------------------ results


@dataclass
class Result:
    ref_id: str                         # q148 / sec_atma_bodha
    kind: str                           # "qa" or "section"
    label: str                          # "Q148" or the section title
    num: int | None
    title: str | None                   # sections only
    question: str | None                # the book's original question
    standalone_question: str | None     # context.py rewrite, if any
    text: str                           # full answer (qa) or full section text
    session: str | None
    pdf_page: int | None
    topics: list[str]                   # book-index topic labels
    score: float = 0.0                  # final ranking score
    vector_score: float | None = None   # best chunk cosine, if a vector hit
    bm25_score: float | None = None     # best chunk BM25 score / best overall (0..1], if a BM25 hit
    graph_score: float | None = None    # best graph-derived score, if reached via the graph
    first_score: float | None = None    # score before the rerank
    rerank_score: float | None = None   # cross-encoder relevance 0..1, if reranked
    source: str = "vector"              # how it was found: "vector", "bm25", "graph" joined by "+"
    reasons: list[str] = field(default_factory=list)          # human-readable, for the app
    links: list[dict] = field(default_factory=list)           # structured: rel, via, concept/topic
    matched_chunks: list[dict] = field(default_factory=list)  # chunk_id, part, parts, score, text

    @property
    def answer(self) -> str:
        return self.text

    def to_dict(self) -> dict:
        return asdict(self)


class _LazyModel:
    """Stands in for the BGE model; loads it only when a text query needs it."""

    def __init__(self):
        self._model = None

    def encode(self, *args, **kwargs):
        if self._model is None:
            self._model = load_model()
        return self._model.encode(*args, **kwargs)


class _LazyCrossEncoder:
    """The rerank model (FlagEmbedding.FlagReranker), loaded on the first rerank. If
    loading fails (not installed, not downloaded, offline), reranking is switched off
    for the session and logged once."""

    def __init__(self, name: str = RERANK_MODEL):
        self.name = name
        self._model = None
        self.failed: str | None = None

    def predict(self, pairs: list[tuple[str, str]]):
        """Relevance 0..1 per (query, passage) pair, or None when reranking is off."""
        if self.failed:
            return None
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker
                log.info("loading rerank model %s (downloaded on first use)", self.name)
                import torch
                self._model = FlagReranker(self.name, use_fp16=torch.cuda.is_available())
            except Exception as err:   # noqa: BLE001
                self.failed = f"{type(err).__name__}: {err}"
                log.warning("rerank model %s not available, reranking off: %s",
                            self.name, self.failed)
                return None
        scores = self._model.compute_score([list(p) for p in pairs], normalize=True,
                                           max_length=RERANK_MAX_LENGTH)
        return [scores] if isinstance(scores, (int, float)) else scores


def _sigmoid_if_logits(values) -> list[float]:
    """Cross-encoders return logits or probabilities depending on the version: make 0..1."""
    vals = [float(v) for v in np.asarray(values, dtype="float64").reshape(-1)]
    if any(v < 0.0 or v > 1.0 for v in vals):
        vals = [1.0 / (1.0 + float(np.exp(-v))) for v in vals]
    return vals


def _float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


# ------------------------------------------------------------------ retriever


class Retriever:
    """Loads index, chunks, graph and texts once; retrieve() per query."""

    def __init__(self, model=None, reranker=None):
        """reranker: anything with predict(pairs) -> scores (tests pass a fake);
        None loads RERANK_MODEL lazily, on the first rerank."""
        self.searcher = Searcher(model=model or _LazyModel())
        self.index = self.searcher.index
        self.chunks = self.searcher.chunks
        self.reranker = reranker or _LazyCrossEncoder()
        self.bm25 = BM25([self._chunk_search_text(c) for c in self.chunks])
        # All stored vectors (845 x 768, ~2.6 MB): used to rank topic neighbours by
        # closeness to the query.
        self.vectors = self.index.reconstruct_n(0, self.index.ntotal)
        self.chunk_rows: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self.chunk_rows.setdefault(c["ref_id"], []).append(i)

        qa = read_jsonl(QA_CONTEXT_PATH if QA_CONTEXT_PATH.exists() else QA_PATH)
        self.qa = {r["id"]: r for r in qa}
        self.sections = {s["id"]: s for s in read_jsonl(SECTIONS_PATH)}

        self.graph = nx.read_graphml(GRAPH_PATH)
        g = self.graph
        self.topic_label = {n: d.get("label", n) for n, d in g.nodes(data=True)
                            if d.get("type") == "topic"}
        # Rare concepts with their idf and query-matching patterns.
        self.concepts: dict[str, dict] = {}
        for n, d in g.nodes(data=True):
            if d.get("type") != "concept":
                continue
            idf = _float(d.get("idf"))
            terms = [d.get("name", "")] + str(d.get("aliases", "")).split(",")
            terms = {re.sub(r"\s*\(.*?\)", "", t).strip().lower() for t in terms}
            terms = {t for t in terms if len(t) >= 3}
            self.concepts[n] = {
                "name": d.get("name", n),
                "idf": idf,
                "rare": idf >= MIN_CONCEPT_IDF,
                "pattern": re.compile(r"\b(" + "|".join(map(re.escape, sorted(terms))) + r")\b",
                                      re.IGNORECASE) if terms else None,
            }
        # doc -> {concept: focus}; concept -> {doc: focus}  (focus: see the constants)
        self.doc_concepts: dict[str, dict[str, float]] = {}
        self.concept_docs: dict[str, dict[str, float]] = {}
        for u, v, d in g.edges(data=True):
            if d.get("rel") == "mentions":
                if _bool(d.get("in_question")):
                    focus = IN_QUESTION_FOCUS
                elif _float(d.get("weight"), 1.0) >= 2:
                    focus = REPEATED_FOCUS
                else:
                    focus = SINGLE_MENTION_FOCUS
                self.doc_concepts.setdefault(u, {})[v] = focus
                self.concept_docs.setdefault(v, {})[u] = focus
        log.info("retriever ready: %d chunks, %d Q&As, %d sections, graph %d nodes",
                 len(self.chunks), len(self.qa), len(self.sections), g.number_of_nodes())

    # ------------------------------------------------------------- public API

    def embed(self, query: str) -> np.ndarray:
        return embed_query(self.searcher.model, query)

    def retrieve(self, query: str, k: int = 8, use_graph: bool = True, use_bm25: bool = True,
                 rerank: bool = True) -> list[Result]:
        return self.retrieve_by_vector(self.embed(query), k=k, query=query, use_graph=use_graph,
                                       use_bm25=use_bm25, rerank=rerank)

    def retrieve_by_vector(self, vector, k: int = 8, query: str | None = None,
                           use_graph: bool = True, exclude: set[str] | None = None,
                           use_bm25: bool = True, rerank: bool = False) -> list[Result]:
        """Search with a precomputed (normalized) query vector.

        query: optional text. Needed for BM25 and the rerank; also prefers concepts named
        in it. Without it this is vector (+ graph) search only.
        exclude: ref_ids to leave out (tests use it to drop the doc whose vector is the query).
        rerank: off by default here (offline tests); retrieve() turns it on.
        """
        exclude = exclude or set()
        qvec = np.ascontiguousarray(np.asarray(vector, dtype="float32").reshape(1, -1))
        results = self._vector_hits(qvec, k * FETCH_FACTOR, exclude)
        if use_bm25 and query:
            self._bm25_hits(query, qvec[0], k * FETCH_FACTOR, results, exclude)
        if use_graph:
            self._expand(results, qvec[0], query, exclude)
        for r in results.values():
            r.first_score = r.score
            r.source = "+".join(name for name, score in (("vector", r.vector_score),
                                                         ("bm25", r.bm25_score),
                                                         ("graph", r.graph_score))
                                if score is not None)
        ranked = sorted(results.values(), key=lambda r: (-r.score, r.ref_id))
        if rerank and query:
            ranked = self._rerank(query, ranked, k)
        return self._keep_top_context(ranked, k)

    @staticmethod
    def _keep_top_context(ranked: list[Result], k: int) -> list[Result]:
        """Top k, but the best hit's premise (depends_on) and direct follow-up are never
        cut: they belong to the same exchange (Q15 -> its follow-up Q16). They replace
        the lowest-ranked results; the list stays sorted by score."""
        if not ranked or k <= 1:
            return ranked[:k]
        top = ranked[0].ref_id

        def same_exchange(r: Result) -> bool:
            return any(link.get("rel") in ("depends_on", "followup") and link.get("via") == top
                       for link in r.links)

        kept = ranked[:k]
        n_in = sum(1 for r in kept[1:] if same_exchange(r))
        missing = [r for r in ranked[k:] if same_exchange(r)][:max(0, KEEP_TOP_CONTEXT - n_in)]
        for r in missing:
            # replace the lowest-ranked result that is neither the top hit nor its exchange
            drop = next((i for i in range(len(kept) - 1, 0, -1) if not same_exchange(kept[i])), None)
            if drop is None:
                break
            r.reasons.insert(0, f"kept: same exchange as the best match {ranked[0].label}")
            kept[drop] = r
        return sorted(kept, key=lambda r: (-r.score, r.ref_id))

    def ref_vector(self, ref_id: str, part: int = 0) -> np.ndarray:
        """A stored chunk vector (for offline tests: 'find things like q148')."""
        return self.vectors[self.chunk_rows[ref_id][part]]

    # ------------------------------------------------------------- internals

    def _new_result(self, ref_id: str) -> Result:
        if ref_id in self.qa:
            r = self.qa[ref_id]
            return Result(ref_id=ref_id, kind="qa", label=f"Q{r['num']}", num=r["num"],
                          title=None, question=r["question"],
                          standalone_question=r.get("standalone_question"),
                          text=r["answer"], session=r.get("session"),
                          pdf_page=r.get("pdf_page"),
                          topics=[self.topic_label.get(t, t) for t in r.get("topics", [])])
        s = self.sections[ref_id]
        return Result(ref_id=ref_id, kind="section", label=self._section_label(ref_id),
                      num=None, title=s.get("title"), question=None,
                      standalone_question=None, text=s["text"], session=s.get("session"),
                      pdf_page=s.get("pdf_page"), topics=[])

    def _section_label(self, ref_id: str) -> str:
        s = self.sections.get(ref_id, {})
        if s.get("title"):
            return s["title"]
        if s.get("after_question"):
            return f"Passage after Q{s['after_question']}"
        return ref_id

    def _label(self, ref_id: str) -> str:
        if ref_id in self.qa:
            return f"Q{self.qa[ref_id]['num']}"
        return f"section '{self._section_label(ref_id)}'"

    def _vector_hits(self, qvec: np.ndarray, n: int, exclude: set[str]) -> dict[str, Result]:
        n = min(n + sum(len(self.chunk_rows.get(x, [])) for x in exclude), self.index.ntotal)
        scores, ids = self.index.search(qvec, n)
        results: dict[str, Result] = {}
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            ref = c["ref_id"]
            if ref in exclude:
                continue
            r = results.get(ref)
            if r is None:
                r = results[ref] = self._new_result(ref)
                r.vector_score = r.score = float(s)
                r.reasons.append(f"vector match {float(s):.3f}")
            r.matched_chunks.append({"chunk_id": c["chunk_id"], "part": c["part"],
                                     "parts": c["parts"], "score": float(s), "text": c["text"]})
        return results

    @staticmethod
    def _chunk_search_text(c: dict) -> str:
        """What BM25 indexes for a chunk: the question(s) or title, then the text."""
        head = [c.get("title") or ""]
        if c.get("question"):
            head.append(clean_question(c["question"]))
        if c.get("standalone_question"):
            head.append(c["standalone_question"])
        return "\n".join([h for h in head if h] + [c.get("text") or ""])

    def _bm25_hits(self, query: str, qvec: np.ndarray, n: int, results: dict[str, Result],
                   exclude: set[str]) -> None:
        hits = self.bm25.search(query, n)
        if not hits:
            return
        best = hits[0][1]
        for i, s in hits:
            if s < BM25_MIN_RATIO * best:
                break
            c = self.chunks[i]
            ref = c["ref_id"]
            if ref in exclude:
                continue
            rel = s / best
            r = results.get(ref)
            if r is None:   # only BM25 found it: start from its cosine to the query
                r = results[ref] = self._new_result(ref)
                r.score = self._query_sim(qvec, ref)
            if r.bm25_score is None:
                r.bm25_score = rel
                r.score += BM25_WEIGHT * rel
                r.reasons.append(f"keyword match (BM25 {s:.1f}, {rel:.0%} of best)")
            if not any(m["chunk_id"] == c["chunk_id"] for m in r.matched_chunks):
                r.matched_chunks.append({"chunk_id": c["chunk_id"], "part": c["part"],
                                         "parts": c["parts"], "score": None, "bm25": s,
                                         "text": c["text"]})

    def _rerank_text(self, r: Result) -> str:
        """Passage shown to the cross-encoder: question (or title) + the best chunk."""
        head = clean_question(r.question) if r.question else (r.title or r.label)
        chunk = next((m["text"] for m in sorted(r.matched_chunks,
                                                key=lambda m: -(m.get("score") or 0))), None)
        if chunk is None:
            rows = self.chunk_rows.get(r.ref_id)
            chunk = self.chunks[rows[0]]["text"] if rows else r.text
        words = chunk.split()
        return f"{head}\n{' '.join(words[:RERANK_DOC_WORDS])}"

    def _rerank(self, query: str, ranked: list[Result], k: int) -> list[Result]:
        pool = ranked[:max(RERANK_POOL, 2 * k)]
        raw = self.reranker.predict([(query, self._rerank_text(r)) for r in pool])
        if raw is None:   # reranker unavailable: keep the first-stage order
            return ranked
        for r, ce in zip(pool, _sigmoid_if_logits(raw)):
            r.rerank_score = ce
            r.score = RERANK_WEIGHT * ce + (1 - RERANK_WEIGHT) * r.first_score
            r.reasons.insert(0, f"reranked: relevance {ce:.2f}")
        rest = ranked[len(pool):]
        for r in rest:   # not rescored: can't outrank the rescored pool
            r.score = (1 - RERANK_WEIGHT) * r.first_score
        return sorted(pool, key=lambda r: (-r.score, r.ref_id)) + rest

    def _query_sim(self, qvec: np.ndarray, ref_id: str) -> float:
        rows = self.chunk_rows.get(ref_id)
        return float(np.max(self.vectors[rows] @ qvec)) if rows else 0.0

    def _expand(self, results: dict[str, Result], qvec: np.ndarray, query: str | None,
                exclude: set[str]) -> None:
        seeds = sorted((r for r in results.values()), key=lambda r: -r.score)[:GRAPH_SEEDS]
        candidates: dict[str, dict] = {}   # ref_id -> {"score", "reasons", "links"}

        def add(ref: str, score: float, reason: str, link: dict) -> None:
            if ref in exclude or ref not in self.graph or (ref not in self.qa and ref not in self.sections):
                return
            c = candidates.setdefault(ref, {"score": 0.0, "paths": {}})
            c["score"] = max(c["score"], score)
            old = c["paths"].get(reason)
            if old is None or old["score"] < score:
                c["paths"][reason] = {**link, "score": round(score, 4), "reason": reason}

        for seed in seeds:
            if seed.ref_id in self.graph:
                self._structural(seed, add)
                self._by_concept(seed, query, add)
                self._by_topic(seed, qvec, add)
        if query and seeds:
            self._by_query_concepts(query, qvec, max(s.score for s in seeds), results, add)

        for ref, c in candidates.items():
            r = results.get(ref)
            if r is None:
                r = results[ref] = self._new_result(ref)
                r.score = c["score"]
            else:   # also a direct (vector and/or BM25) hit
                r.score = max(r.score, c["score"]) + AGREEMENT_BONUS * c["score"]
            r.graph_score = c["score"]
            paths = sorted(c["paths"].values(), key=lambda path: -path["score"])  # strongest first
            r.reasons.extend(path["reason"] for path in paths)
            r.links.extend(paths)

    def _structural(self, seed: Result, add) -> None:
        g, me, base = self.graph, seed.ref_id, seed.score
        for _, other, d in g.out_edges(me, data=True):
            rel = d.get("rel")
            if rel == "depends_on":
                add(other, base * DEPENDS_ON_FACTOR,
                    f"{seed.label} depends on {self._label(other)} (it is a follow-up to it)",
                    {"rel": "depends_on", "via": me})
            elif rel == "next":
                follow = g.has_edge(other, me) and g.edges[other, me].get("rel") == "depends_on"
                if follow:
                    add(other, base * FOLLOWUP_FACTOR, f"follow-up question to {seed.label}",
                        {"rel": "followup", "via": me})
                else:
                    add(other, base * NEXT_FACTOR, f"next question after {seed.label} (same session)",
                        {"rel": "next", "via": me})
            elif rel == "follows":   # seed is a section placed after question `other`
                add(other, base * SECTION_FACTOR, f"question just before {seed.label}",
                    {"rel": "follows", "via": me})
        for other, _, d in g.in_edges(me, data=True):
            rel = d.get("rel")
            if rel == "next":
                if g.has_edge(me, other) and g.edges[me, other].get("rel") == "depends_on":
                    continue   # already added as depends_on, with a higher factor
                add(other, base * PREV_FACTOR, f"previous question before {seed.label} (same session)",
                    {"rel": "prev", "via": me})
            elif rel == "follows":   # a section placed right after the seed question
                add(other, base * SECTION_FACTOR, f"passage right after {seed.label}",
                    {"rel": "section_after", "via": me})

    def _by_concept(self, seed: Result, query: str | None, add) -> None:
        mine = self.doc_concepts.get(seed.ref_id, {})
        weights: dict[str, float] = {}       # rare concept -> idf * focus in the seed * query boost
        for cnode, focus in mine.items():
            info = self.concepts.get(cnode)
            if not info or not info["rare"]:
                continue
            w = info["idf"] * focus
            if query and info["pattern"] is not None and info["pattern"].search(query):
                w *= QUERY_MATCH_BOOST
            weights[cnode] = w
        contrib: dict[str, dict[str, float]] = {}   # doc -> {concept: contribution}
        for cnode, w in weights.items():
            for doc, focus in self.concept_docs.get(cnode, {}).items():
                if doc != seed.ref_id:
                    contrib.setdefault(doc, {})[cnode] = w * focus
        scored = []
        for doc, cs in contrib.items():
            overlap = sum(cs.values())
            if overlap >= MIN_CONCEPT_OVERLAP and max(cs.values()) >= MIN_ANCHOR:
                scored.append((overlap, doc))
        scored.sort(key=lambda item: (-item[0], item[1]))
        for overlap, doc in scored[:MAX_CONCEPT_NEIGHBOURS]:
            factor = CONCEPT_FACTOR * min(1.0, overlap / CONCEPT_OVERLAP_FULL)
            cs = sorted(contrib[doc], key=lambda c: -contrib[doc][c])
            names = ", ".join(self.concepts[c]["name"] for c in cs[:MAX_REASON_CONCEPTS])
            if len(cs) > MAX_REASON_CONCEPTS:
                names += f" (+{len(cs) - MAX_REASON_CONCEPTS} more)"
            add(doc, seed.score * factor, f"shares concept {names} with {seed.label}",
                {"rel": "concept", "via": seed.ref_id, "concepts": cs,
                 "overlap": round(overlap, 2)})

    def query_concepts(self, query: str) -> list[str]:
        """Concept nodes named in the query text, in order of first appearance."""
        found = []
        for cnode, info in self.concepts.items():
            m = info["pattern"].search(query) if info["pattern"] is not None else None
            if m:
                found.append((m.start(), cnode))
        return [c for _, c in sorted(found)][:MAX_QUERY_CONCEPTS]

    def _by_query_concepts(self, query: str, qvec: np.ndarray, top: float,
                           results: dict[str, Result], add) -> None:
        """Questions that ask about the concepts the query names (see the module doc)."""
        named = self.query_concepts(query)
        if len(named) < MIN_QUERY_CONCEPTS:
            return
        # Q&A -> the named concepts its question asks about
        asks: dict[str, set[str]] = {}
        for cnode in named:
            for doc, focus in self.concept_docs.get(cnode, {}).items():
                if focus == IN_QUESTION_FOCUS and doc in self.qa:
                    asks.setdefault(doc, set()).add(cnode)
        if not asks:
            return
        sim = {doc: self._query_sim(qvec, doc) for doc in asks}
        name = {c: self.concepts[c]["name"] for c in named}

        # Runs of adjacent questions (consecutive seq) that all ask about a named concept.
        runs, run = [], []
        for doc in sorted(asks, key=lambda d: self.qa[d]["seq"]):
            if run and self.qa[doc]["seq"] != self.qa[run[-1]]["seq"] + 1:
                runs.append(run)
                run = []
            run.append(doc)
        runs.append(run)

        def covers(r: list[str]) -> set[str]:
            return set().union(*(asks[d] for d in r))

        def run_key(r: list[str]):   # most concepts covered, then shortest, then closest
            return (len(covers(r)), -len(r), sum(sim[d] for d in r) / len(r))

        best = max(runs, key=run_key)
        best_cover = covers(best)
        chosen: dict[str, tuple[str, float, str]] = {}   # concept -> (doc, factor, reason)
        if len(best_cover) >= MIN_RUN_COVERAGE:
            span = self._label(best[0])
            if len(best) > 1:
                span += "-" + self._label(best[-1])
            names = ", ".join(name[c] for c in named if c in best_cover)
            for cnode in named:
                docs = [d for d in best if cnode in asks[d]]
                if docs:   # the most focused question on it, then the closest to the query
                    doc = min(docs, key=lambda d: (len(asks[d]), -sim[d]))
                    chosen[cnode] = (doc, QUERY_RUN_FACTOR,
                                     f"asks about {name[cnode]}, named in the query "
                                     f"({span} together cover {names})")
        for cnode in named:
            if cnode in chosen:
                continue
            # A strong direct hit already asks about it: nothing to add.
            if any(cnode in asks.get(r.ref_id, ()) for r in results.values()
                   if r.vector_score is not None and r.vector_score >= top * QUERY_CONCEPT_FACTOR):
                continue
            docs = [d for d in asks if cnode in asks[d]]
            if docs:
                doc = max(docs, key=lambda d: sim[d])
                chosen[cnode] = (doc, QUERY_CONCEPT_FACTOR,
                                 f"asks about {name[cnode]}, named in the query")
        for cnode, (doc, factor, reason) in chosen.items():
            add(doc, top * factor, reason,
                {"rel": "query_concept", "via": "query", "concepts": [cnode]})

    def _by_topic(self, seed: Result, qvec: np.ndarray, add) -> None:
        g = self.graph
        for _, topic, d in g.out_edges(seed.ref_id, data=True):
            if d.get("rel") != "in_topic":
                continue
            members = [u for u, _, e in g.in_edges(topic, data=True)
                       if e.get("rel") == "in_topic" and u != seed.ref_id]
            members.sort(key=lambda u: -self._query_sim(qvec, u))
            label = self.topic_label.get(topic, topic)
            for u in members[:MAX_TOPIC_NEIGHBOURS]:
                add(u, seed.score * TOPIC_FACTOR,
                    f"same index topic '{label}' as {seed.label}",
                    {"rel": "topic", "via": seed.ref_id, "topic": topic})


# ------------------------------------------------------------------ CLI


def print_results(results: list[Result], width: int = 160) -> None:
    for rank, r in enumerate(results, 1):
        page = f"p{r.pdf_page}" if r.pdf_page is not None else "p?"
        stage = f"  (first {r.first_score:.3f})" if r.rerank_score is not None else ""
        print(f"\n{rank:2}. {r.score:.3f}{stage}  {r.label:<12} [{r.source}]  {page}  "
              f"{r.session or ''}")
        if r.question:
            print(f"    Q: {r.question[:width]}")
        for reason in r.reasons:
            print(f"    - {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help="text query (loads the BGE model)")
    group.add_argument("--like", help="offline: use a stored chunk vector of this ref_id "
                                      "(e.g. q148) as the query; no model needed")
    parser.add_argument("-k", type=int, default=8, help="results to return")
    parser.add_argument("--no-graph", action="store_true", help="no knowledge-graph expansion")
    parser.add_argument("--no-bm25", action="store_true", help="no BM25 keyword search")
    parser.add_argument("--no-rerank", action="store_true", help="no cross-encoder rerank")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    retriever = Retriever()
    if args.query:
        results = retriever.retrieve(args.query, k=args.k, use_graph=not args.no_graph,
                                     use_bm25=not args.no_bm25, rerank=not args.no_rerank)
    else:
        results = retriever.retrieve_by_vector(retriever.ref_vector(args.like), k=args.k,
                                               use_graph=not args.no_graph)
    print_results(results)


if __name__ == "__main__":
    main()
