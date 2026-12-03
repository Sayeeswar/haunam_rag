"""How long are the book's answers and sections? Shows how many a passage limit would cut.

Run: .venv/Scripts/python.exe -X utf8 scripts/passage_lengths.py [limit ...]
"""
import json
import sys
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"
docs = []
for name, field in (("qa.jsonl", "answer"), ("sections.jsonl", "text")):
    for line in (proc / name).read_text(encoding="utf-8").splitlines():
        if line:
            rec = json.loads(line)
            docs.append((rec["id"], len(rec[field])))
lengths = sorted(n for _, n in docs)
pct = lambda p: lengths[min(len(lengths) - 1, int(p / 100 * len(lengths)))]  # noqa: E731
print(f"{len(docs)} docs; median {pct(50)}, p90 {pct(90)}, p95 {pct(95)}, p99 {pct(99)}, max {lengths[-1]} chars")
for limit in [int(a) for a in sys.argv[1:]] or [3500, 6000, 8000, 10000, 12000]:
    over = [(i, n) for i, n in docs if n > limit]
    print(f"  limit {limit:>6}: {len(over):>3} docs cut  "
          + ", ".join(f"{i}({n})" for i, n in sorted(over, key=lambda x: -x[1])[:8]))
