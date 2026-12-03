"""BM25 keyword search over the index chunks, using the rank_bm25 library (BM25Okapi).

Complements the vector search: exact words and rare terms ("chitta", "Shishupal",
"prarabda") score highly even when the embedding finds the passage only vaguely.
845 chunks are indexed in memory in a few milliseconds when the Retriever starts.

    bm = BM25([chunk_text, ...])
    bm.search("dharma of chitta", n=20)   -> [(chunk_row, score), ...] best first
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

K1 = 1.5        # term-frequency saturation
B = 0.75        # length normalisation

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an the and or but so of to in on for with by from at as is are was were be
been being am do does did doing can could should would will shall may might must have has had
having what which who whom whose when where why how i me my mine we our us you your yours he him
his she her it its they them their this that these those there here then than not no yes very
just also about into over under only one any all some such too more most much many own same
swami please tell explain question answer""".split())


def stem(word: str) -> str:
    """Very light suffix stripping, so 'thoughts'/'thought', 'controlling'/'control' meet."""
    for suffix in ("ings", "ing", "edly", "ed", "ies", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in TOKEN_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]


class BM25:
    """rank_bm25.BM25Okapi over pre-tokenized chunk texts."""

    def __init__(self, texts: list[str]):
        # rank_bm25 divides by the corpus size; an empty token list is fine, an empty corpus not.
        self.model = BM25Okapi([tokenize(t) for t in texts] or [[]], k1=K1, b=B)

    def scores(self, query: str) -> dict[int, float]:
        """row -> BM25 score, for the rows with a positive score."""
        tokens = tokenize(query)
        if not tokens:
            return {}
        values = self.model.get_scores(tokens)
        return {i: float(s) for i, s in enumerate(values) if s > 0}

    def search(self, query: str, n: int = 20) -> list[tuple[int, float]]:
        scored = self.scores(query)
        return sorted(scored.items(), key=lambda item: (-item[1], item[0]))[:n]
