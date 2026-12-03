"""Find the concepts of data/concepts.json in every Q&A and section.

Input : data/concepts.json                curated concepts with aliases
        data/processed/qa_context.jsonl   (falls back to qa.jsonl)
        data/processed/sections.jsonl
Output: data/processed/mentions.jsonl     one line per Q&A / section:
          {"ref_id", "kind", "concepts": {concept_id: count}, "in_question": [concept_id]}
        data/processed/concept_stats.json per concept: documents and mentions

Matching: aliases are matched case-insensitively as whole words; spaces and hyphens
inside an alias are optional ("antah karana" = "antahkarana" = "antah-karana") and a
plural "s" is allowed. All aliases go into one pattern, longest first, so a longer
term wins over the shorter ones inside it ("atma jnana" counts as Atma Jnana, not
also as Atma).

Run:  python src/extract.py
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CONCEPTS_PATH = ROOT / "data" / "concepts.json"
QA_CONTEXT_PATH = PROC / "qa_context.jsonl"
QA_PATH = PROC / "qa.jsonl"
SECTIONS_PATH = PROC / "sections.jsonl"
MENTIONS_PATH = PROC / "mentions.jsonl"
STATS_PATH = PROC / "concept_stats.json"

log = logging.getLogger("extract")


def normalize(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'").lower()


def load_concepts(path: Path = CONCEPTS_PATH) -> list[dict]:
    concepts = json.loads(path.read_text(encoding="utf-8"))["concepts"]
    ids = Counter(c["id"] for c in concepts)
    if dup := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"duplicate concept ids in {path.name}: {dup}")
    return concepts


def alias_pattern(alias: str) -> str:
    """Regex for one alias: optional space/hyphen between its parts, optional plural s."""
    parts = re.split(r"[\s-]+", normalize(alias).strip())
    return r"[\s-]*".join(re.escape(p) for p in parts) + r"(?:s|es)?"


def build_matcher(concepts: list[dict]) -> tuple[re.Pattern, dict[str, str]]:
    """One regex with a named alternation per alias; returns (pattern, group -> concept id)."""
    owner: dict[str, str] = {}
    for c in concepts:
        for alias in [c["name"].split(" (")[0], *c["aliases"]]:
            key = normalize(alias).strip()
            if key in owner and owner[key] != c["id"]:
                log.warning("alias %r is listed for both %s and %s; keeping %s",
                            key, owner[key], c["id"], owner[key])
                continue
            owner[key] = c["id"]
    aliases = sorted(owner, key=len, reverse=True)
    groups = {f"a{i}": owner[a] for i, a in enumerate(aliases)}
    body = "|".join(f"(?P<a{i}>{alias_pattern(a)})" for i, a in enumerate(aliases))
    return re.compile(rf"(?<![\w'])(?:{body})(?![\w])"), groups


def find(text: str, pattern: re.Pattern, groups: dict[str, str]) -> Counter:
    return Counter(groups[m.lastgroup] for m in pattern.finditer(normalize(text)))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    concepts = load_concepts()
    pattern, groups = build_matcher(concepts)
    log.info("%d concepts, %d aliases", len(concepts), len(groups))

    qa = read_jsonl(QA_CONTEXT_PATH if QA_CONTEXT_PATH.exists() else QA_PATH)
    sections = read_jsonl(SECTIONS_PATH)

    rows = []
    for r in qa:
        in_q = find(r["question"], pattern, groups)
        found = in_q + find(r["answer"], pattern, groups)
        rows.append({"ref_id": r["id"], "kind": "qa", "concepts": dict(found.most_common()),
                     "in_question": sorted(in_q)})
    for s in sections:
        found = find(f"{s.get('title') or ''}\n{s['text']}", pattern, groups)
        rows.append({"ref_id": s["id"], "kind": "section", "concepts": dict(found.most_common()),
                     "in_question": []})

    with MENTIONS_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    docs, mentions, asked = Counter(), Counter(), Counter()
    for row in rows:
        docs.update(row["concepts"].keys())
        mentions.update(row["concepts"])
        asked.update(row["in_question"])
    by_id = {c["id"]: c for c in concepts}
    stats = {cid: {"name": by_id[cid]["name"], "type": by_id[cid]["type"],
                   "documents": docs[cid], "mentions": mentions[cid], "in_questions": asked[cid]}
             for cid in sorted(by_id, key=lambda i: -docs[i])}
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")

    n = len(rows)
    log.info("wrote %s (%d documents) and %s", MENTIONS_PATH.relative_to(ROOT), n,
             STATS_PATH.relative_to(ROOT))
    log.info("concepts per document: median %d; documents without any concept: %d",
             sorted(len(r["concepts"]) for r in rows)[n // 2],
             sum(not r["concepts"] for r in rows))
    log.info("most common: %s", ", ".join(f"{by_id[c]['name']} {d}" for c, d in docs.most_common(8)))
    unused = [by_id[c]["name"] for c in by_id if not docs[c]]
    if unused:
        log.info("never found (%d): %s", len(unused), ", ".join(unused))


if __name__ == "__main__":
    main()
