"""Embed the book's Q&As and sections with BGE and build a FAISS index.

Input : data/processed/qa_context.jsonl   (from context.py; falls back to qa.jsonl)
        data/processed/sections.jsonl     (from ingest.py)
Output: data/index/faiss.index            one vector per chunk (cosine via inner product)
        data/index/chunks.jsonl           chunk metadata and text, line i = vector i
        data/index/meta.json              model, dimension, counts, settings

What gets embedded:
  - Every Q&A becomes one or more chunks. Each chunk is the book's original question,
    plus the standalone rewrite when context.py made one, plus (part of) the answer.
    Never the rewrite alone, so an occasional bad rewrite can't hide the book's wording.
  - Sections (Atma Bodha, Swami's Message, ...) are split into chunks with their title.
  - BGE reads at most 512 tokens, so long answers/sections are split on sentence
    boundaries into chunks of about CHUNK_WORDS words, overlapping by one sentence.

Model: BAAI/bge-base-en-v1.5 (768 dims). Passages are embedded as they are; queries
get BGE's retrieval instruction (see QUERY_INSTRUCTION). Vectors are normalized, so
the inner product in IndexFlatIP is the cosine similarity.

Run:  python src/embed.py --dry-run             chunk only, print stats (no model needed)
      python src/embed.py                       build the index (first run downloads the model)
      python src/embed.py --query "how to control the mind" -k 5
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
QA_CONTEXT_PATH = PROC / "qa_context.jsonl"
QA_PATH = PROC / "qa.jsonl"
SECTIONS_PATH = PROC / "sections.jsonl"
INDEX_DIR = ROOT / "data" / "index"
INDEX_PATH = INDEX_DIR / "faiss.index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
META_PATH = INDEX_DIR / "meta.json"

MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
CHUNK_WORDS = 250          # body words per chunk; with the question prefix stays under 512 tokens
OVERLAP_SENTENCES = 1      # sentences repeated at the start of the next chunk
BATCH_SIZE = 32

SENTENCE_RE = re.compile(r"(?<=[.!?])[\"')]*\s+")

log = logging.getLogger("embed")


# ------------------------------------------------------------------------ chunks


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]


def chunk_text(text: str, max_words: int = CHUNK_WORDS,
               overlap: int = OVERLAP_SENTENCES) -> list[str]:
    """Split text into chunks of about max_words words on sentence boundaries.

    Paragraph breaks are kept inside a chunk. A sentence longer than max_words is cut
    into word slices. Consecutive chunks share `overlap` sentences.
    """
    units: list[str] = []
    for para in text.split("\n\n"):
        for sent in split_sentences(para):
            words = sent.split()
            if len(words) <= max_words:
                units.append(sent)
            else:
                units.extend(" ".join(words[i:i + max_words])
                             for i in range(0, len(words), max_words))
    if not units:
        return []

    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for unit in units:
        n = len(unit.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            count = sum(len(u.split()) for u in current)
        current.append(unit)
        count += n
    if current:
        chunks.append(" ".join(current))
    # The last chunk can be just the overlap of the one before: drop it.
    if len(chunks) > 1 and set(split_sentences(chunks[-1])) <= set(split_sentences(chunks[-2])):
        chunks.pop()
    return chunks


def clean_question(question: str) -> str:
    """Drop the leading/trailing address "Swami," that most questions carry."""
    q = re.sub(r"^\s*swami\s*,?\s*", "", question, flags=re.IGNORECASE)
    q = re.sub(r",?\s*swami\s*([?.!]*)\s*$", r"\1", q, flags=re.IGNORECASE)
    return q.strip() or question.strip()


def qa_chunks(rec: dict) -> list[dict]:
    question = clean_question(rec["question"])
    standalone = rec.get("standalone_question")
    head = f"Question: {question}"
    if standalone:
        head += f"\nIn context: {standalone}"
    bodies = chunk_text(rec["answer"]) or [""]
    out = []
    for part, body in enumerate(bodies):
        out.append({
            "chunk_id": f"{rec['id']}#{part}",
            "kind": "qa",
            "ref_id": rec["id"],
            "num": rec["num"],
            "title": None,
            "question": rec["question"],
            "standalone_question": standalone,
            "session": rec.get("session"),
            "pdf_page": rec.get("pdf_page"),
            "topics": rec.get("topics", []),
            "prev_id": rec.get("prev_id"),
            "part": part,
            "parts": len(bodies),
            "text": body,
            "embed_text": f"{head}\nAnswer: {body}".strip(),
        })
    return out


def section_chunks(sec: dict) -> list[dict]:
    title = sec.get("title")
    head = f"{title}\n" if title else ""
    bodies = chunk_text(sec["text"])
    return [{
        "chunk_id": f"{sec['id']}#{part}",
        "kind": "section",
        "ref_id": sec["id"],
        "num": None,
        "title": title,
        "question": None,
        "standalone_question": None,
        "session": sec.get("session"),
        "pdf_page": sec.get("pdf_page"),
        "topics": [],
        "prev_id": None,
        "part": part,
        "parts": len(bodies),
        "text": body,
        "embed_text": f"{head}{body}",
    } for part, body in enumerate(bodies)]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_chunks() -> list[dict]:
    if QA_CONTEXT_PATH.exists():
        qa = read_jsonl(QA_CONTEXT_PATH)
    else:
        log.warning("%s not found; using %s (no standalone rewrites)",
                    QA_CONTEXT_PATH.name, QA_PATH.name)
        qa = read_jsonl(QA_PATH)
    sections = read_jsonl(SECTIONS_PATH)
    chunks = [c for rec in qa for c in qa_chunks(rec)]
    chunks += [c for sec in sections for c in section_chunks(sec)]
    log.info("%d Q&As and %d sections -> %d chunks (%d with a standalone rewrite)",
             len(qa), len(sections), len(chunks),
             sum(1 for c in chunks if c["standalone_question"]))
    return chunks


# ------------------------------------------------------------------- embeddings


def load_model():
    from sentence_transformers import SentenceTransformer
    log.info("loading %s (downloaded on first use, ~440 MB)", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    log.info("model on %s", model.device)
    return model


def embed_passages(model, texts: list[str]):
    import numpy as np
    vectors = model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True)
    return np.ascontiguousarray(vectors, dtype="float32")


def embed_query(model, query: str):
    import numpy as np
    vector = model.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True,
                          convert_to_numpy=True)
    return np.ascontiguousarray(vector, dtype="float32")


def build_index(chunks: list[dict]) -> None:
    import faiss

    model = load_model()
    start = time.time()
    vectors = embed_passages(model, [c["embed_text"] for c in chunks])
    log.info("embedded %d chunks in %.0fs", len(chunks), time.time() - start)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    META_PATH.write_text(json.dumps({
        "model": MODEL_NAME,
        "query_instruction": QUERY_INSTRUCTION,
        "dimension": int(vectors.shape[1]),
        "chunks": len(chunks),
        "qa_chunks": sum(c["kind"] == "qa" for c in chunks),
        "section_chunks": sum(c["kind"] == "section" for c in chunks),
        "chunk_words": CHUNK_WORDS,
        "overlap_sentences": OVERLAP_SENTENCES,
        "built": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    log.info("wrote %s (%d vectors, %d dims), %s, %s", INDEX_PATH.relative_to(ROOT),
             index.ntotal, vectors.shape[1], CHUNKS_PATH.relative_to(ROOT),
             META_PATH.relative_to(ROOT))


# ------------------------------------------------------------------------ search


class Searcher:
    """Load the index once and run queries against it (also used by retrieve.py)."""

    def __init__(self, model=None):
        import faiss
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        if meta["model"] != MODEL_NAME:
            raise RuntimeError(f"index was built with {meta['model']}, not {MODEL_NAME}; "
                               "re-run embed.py")
        self.index = faiss.read_index(str(INDEX_PATH))
        self.chunks = read_jsonl(CHUNKS_PATH)
        if self.index.ntotal != len(self.chunks):
            raise RuntimeError("faiss.index and chunks.jsonl don't match; re-run embed.py")
        self.model = model or load_model()

    def search(self, query: str, k: int = 5) -> list[dict]:
        scores, ids = self.index.search(embed_query(self.model, query), k)
        return [{**self.chunks[i], "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i >= 0]


# -------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="build the chunks and print stats; no model, no index")
    parser.add_argument("--query", help="search the existing index instead of building it")
    parser.add_argument("-k", type=int, default=5, help="results to show for --query")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.query:
        for r in Searcher().search(args.query, args.k):
            where = r["title"] if r["kind"] == "section" else f"Q{r['num']}"
            print(f"\n{r['score']:.3f}  {where}  (p{r['pdf_page']}, {r['session']}, "
                  f"part {r['part'] + 1}/{r['parts']})")
            if r["question"]:
                print(f"  Q: {r['question']}")
            print(f"  {r['text'][:300]}{'...' if len(r['text']) > 300 else ''}")
        return

    chunks = build_chunks()
    if args.dry_run:
        words = sorted(len(c["embed_text"].split()) for c in chunks)
        print(f"chunks: {len(chunks)}  (qa {sum(c['kind'] == 'qa' for c in chunks)}, "
              f"section {sum(c['kind'] == 'section' for c in chunks)})")
        print(f"words per chunk: min {words[0]}, median {words[len(words) // 2]}, "
              f"max {words[-1]}")
        print(f"Q&As split into several chunks: "
              f"{len({c['ref_id'] for c in chunks if c['kind'] == 'qa' and c['parts'] > 1})}")
        sample = next(c for c in chunks if c["standalone_question"])
        print(f"\nexample ({sample['chunk_id']}):\n{sample['embed_text'][:600]}")
        return
    build_index(chunks)


if __name__ == "__main__":
    main()
