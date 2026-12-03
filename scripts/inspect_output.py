"""Summarize ingest output: sections, questions without topics, suspicious records."""
import json
import sys
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"
what = sys.argv[1] if len(sys.argv) > 1 else "sections"

if what == "sections":
    for line in (proc / "sections.jsonl").read_text(encoding="utf-8").splitlines():
        s = json.loads(line)
        print(f"[after Q{s['after_question']}] p{s['pdf_page']} {s['session']} | {(s['title'] or '(untitled)')[:60]!r} "
              f"| sessions={len(s['sessions'])} turns={len(s['turns'])} "
              f"| {len(s['text'])} chars | {s['text'][:120]!r}\n")
elif what == "qa":
    qas = [json.loads(l) for l in (proc / "qa.jsonl").read_text(encoding="utf-8").splitlines()]
    for n in sys.argv[2:]:
        q = next(q for q in qas if q["num"] == int(n))
        print(json.dumps(q, ensure_ascii=False, indent=2)[:2500], "\n")
elif what == "stats":
    qas = [json.loads(l) for l in (proc / "qa.jsonl").read_text(encoding="utf-8").splitlines()]
    lens = sorted((len(q["answer"]), q["num"]) for q in qas)
    print("shortest answers:", lens[:8])
    print("longest answers :", lens[-8:])
    print("questions w/o '?':", [(q["num"], q["question"][:60]) for q in qas if "?" not in q["question"]])
    print("follow-up hints :", [(q["num"], q["question"][:60]) for q in qas if q["maybe_depends_on_previous"]])
