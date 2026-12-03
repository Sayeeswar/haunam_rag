"""Compare qa.jsonl / sections.jsonl with saved copies (_qa_before_dates.jsonl etc.)."""
import json
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"


def load(name):
    return {r["id"]: r for r in map(json.loads, (proc / name).read_text(encoding="utf-8").splitlines())}


old, new = load("_qa_before_dates.jsonl"), load("qa.jsonl")
print("== questions whose session changed")
for qid in new:
    a, b = old[qid], new[qid]
    if a["session"] != b["session"]:
        print(f"  {qid}: {a['session']} -> {b['session']}  (p{b['pdf_page']})")
print("== questions whose answer text changed")
for qid in new:
    a, b = old[qid]["answer"], new[qid]["answer"]
    if a != b:
        print(f"  {qid}: {len(a)} -> {len(b)} chars")
        if len(a) > len(b) and a.startswith(b):
            print(f"     removed tail: {a[len(b):][:200]!r}")
        elif len(b) > len(a) and b.startswith(a):
            print(f"     added tail: {b[len(a):][:200]!r}")

olds, news = load("_sections_before_dates.jsonl"), load("sections.jsonl")
print("== sections")
for sid in sorted(set(olds) | set(news)):
    a, b = olds.get(sid), news.get(sid)
    if a is None:
        print(f"  NEW {sid} {b['title']!r} ({len(b['text'])} chars): {b['text'][:200]!r}")
    elif b is None:
        print(f"  GONE {sid}")
    elif a["text"] != b["text"]:
        print(f"  CHANGED {sid}: {len(a['text'])} -> {len(b['text'])} chars")
