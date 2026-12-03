"""Build the knowledge graph of questions, sections, topics and concepts (GraphML).

Input : data/processed/qa_context.jsonl   questions (falls back to qa.jsonl)
        data/processed/sections.jsonl
        data/processed/topics.json        the book's own topic index
        data/processed/mentions.jsonl     from extract.py
        data/concepts.json
Output: data/graph/graph.graphml          open with networkx, Gephi, yEd, ...

Nodes (attribute "type"):
  question   q148            num, question, standalone_question, session, pdf_page
  section    sec_atma_bodha  title, session, pdf_page
  topic      topic_mind      label (the book's index; sub-topics too)
  concept    concept:manas   name, kind (concept/practice/person), documents, idf
Edges (attribute "rel"):
  question -> topic     in_topic      the book's index lists the question under the topic
  topic -> topic        subtopic_of
  doc -> concept        mentions      weight = times mentioned, in_question = in the question
  question -> question  next          the following question of the same session
  question -> question  depends_on    context.py: needs the previous one to be understood
  section -> question   follows       the section comes right after this question
Concept "idf" = log(documents / documents mentioning it): rare concepts weigh more,
so retrieve.py can follow "Indriya nigraha" further than "Manas" (in half the book).

Run:  python src/graph.py                 build and save the graph
      python src/graph.py --show q148     print a node's neighbours (after building)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
QA_CONTEXT_PATH = PROC / "qa_context.jsonl"
QA_PATH = PROC / "qa.jsonl"
SECTIONS_PATH = PROC / "sections.jsonl"
TOPICS_PATH = PROC / "topics.json"
MENTIONS_PATH = PROC / "mentions.jsonl"
CONCEPTS_PATH = ROOT / "data" / "concepts.json"
GRAPH_DIR = ROOT / "data" / "graph"
GRAPH_PATH = GRAPH_DIR / "graph.graphml"

log = logging.getLogger("graph")


def concept_node(cid: str) -> str:
    return f"concept:{cid}"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def add_node(g: nx.DiGraph, node: str, **attrs) -> None:
    """GraphML stores only scalars: drop None, join lists."""
    clean = {k: (", ".join(map(str, v)) if isinstance(v, list) else v)
             for k, v in attrs.items() if v is not None}
    g.add_node(node, **clean)


def build() -> nx.DiGraph:
    qa = read_jsonl(QA_CONTEXT_PATH if QA_CONTEXT_PATH.exists() else QA_PATH)
    sections = read_jsonl(SECTIONS_PATH)
    topics = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    mentions = read_jsonl(MENTIONS_PATH)
    concepts = json.loads(CONCEPTS_PATH.read_text(encoding="utf-8"))["concepts"]

    g = nx.DiGraph(name="Anjaneya's Command vol 1")
    by_num = {r["num"]: r["id"] for r in qa}

    for r in qa:
        add_node(g, r["id"], type="question", label=f"Q{r['num']}", num=r["num"],
                 question=r["question"], standalone_question=r.get("standalone_question"),
                 session=r.get("session"), pdf_page=r.get("pdf_page"))
    for s in sections:
        add_node(g, s["id"], type="section", label=s.get("title") or s["id"],
                 title=s.get("title"), session=s.get("session"), pdf_page=s.get("pdf_page"))

    for t in topics:
        add_node(g, t["id"], type="topic", label=t["label"], note=t.get("note") or None)
    for t in topics:
        if t.get("parent"):
            g.add_edge(t["id"], t["parent"], rel="subtopic_of")
        for n in t["questions"]:
            if n in by_num:
                g.add_edge(by_num[n], t["id"], rel="in_topic")

    docs = Counter(cid for m in mentions for cid in m["concepts"])
    n_docs = len(mentions)
    for c in concepts:
        add_node(g, concept_node(c["id"]), type="concept", label=c["name"], name=c["name"],
                 kind=c["type"], aliases=c["aliases"], documents=docs[c["id"]],
                 idf=round(math.log(n_docs / docs[c["id"]]), 4) if docs[c["id"]] else 0.0)
    for m in mentions:
        in_q = set(m["in_question"])
        for cid, count in m["concepts"].items():
            g.add_edge(m["ref_id"], concept_node(cid), rel="mentions", weight=count,
                       in_question=cid in in_q)

    for r in qa:
        prev = r.get("prev_id")
        if prev and r.get("same_session_as_prev"):
            g.add_edge(prev, r["id"], rel="next")
            if r.get("depends_on_previous"):
                g.add_edge(r["id"], prev, rel="depends_on")
    for s in sections:
        if s.get("after_question") in by_num:
            g.add_edge(s["id"], by_num[s["after_question"]], rel="follows")
    return g


def summary(g: nx.DiGraph) -> None:
    types = Counter(d["type"] for _, d in g.nodes(data=True))
    rels = Counter(d["rel"] for _, _, d in g.edges(data=True))
    log.info("nodes: %s", ", ".join(f"{t} {n}" for t, n in types.most_common()))
    log.info("edges: %s", ", ".join(f"{r} {n}" for r, n in rels.most_common()))
    no_topic = [n for n, d in g.nodes(data=True) if d["type"] == "question"
                and not any(g.edges[n, t]["rel"] == "in_topic" for t in g.successors(n))]
    log.info("questions without a book-index topic: %d", len(no_topic))


def show(node: str) -> None:
    g = nx.read_graphml(GRAPH_PATH)
    if node not in g:
        node = node if node.startswith("concept:") else f"concept:{node}"
    if node not in g:
        raise SystemExit(f"no node {node!r}")
    d = g.nodes[node]
    print(f"{node}  [{d['type']}]  {d.get('question') or d.get('label')}")
    for direction, edges in (("->", g.out_edges(node, data=True)), ("<-", g.in_edges(node, data=True))):
        rows = sorted(edges, key=lambda e: -float(e[2].get("weight", 0)))
        for u, v, e in rows[:25]:
            other = v if direction == "->" else u
            extra = f" x{e['weight']}" if "weight" in e else ""
            print(f"  {direction} {e['rel']:11} {other:24} {g.nodes[other].get('label', '')}{extra}")
        if len(rows) > 25:
            print(f"  {direction} ... {len(rows) - 25} more")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--show", help="print the neighbours of a node (q148, manas, topic_...)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.show:
        show(args.show)
        return
    g = build()
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(g, GRAPH_PATH)
    summary(g)
    log.info("wrote %s", GRAPH_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
