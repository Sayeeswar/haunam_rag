"""Collect "term (gloss)" pairs from answers, questions and sections, most frequent first.

Run:  python scripts/harvest_glosses.py [min_count]
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"
min_count = int(sys.argv[1]) if len(sys.argv) > 1 else 2

texts = []
for line in (proc / "qa.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    texts += [r["question"], r["answer"]]
for line in (proc / "sections.jsonl").read_text(encoding="utf-8").splitlines():
    texts.append(json.loads(line)["text"])

# up to 3 words before "(", 1-6 words inside
PAIR = re.compile(r"((?:[A-Za-z][\w'-]*\s+){0,2}[A-Za-z][\w'-]*)\s*\(([^()]{2,60})\)")
pairs = Counter()
for t in texts:
    for m in PAIR.finditer(t):
        outside = m.group(1).strip()
        inside = m.group(2).strip().rstrip(",.;")
        pairs[(outside.lower(), inside.lower())] += 1

# group by the inside text (often the Sanskrit or the English gloss)
by_inside = defaultdict(Counter)
for (o, i), n in pairs.items():
    by_inside[i][o] += n
rows = sorted(by_inside.items(), key=lambda kv: -sum(kv[1].values()))
print(f"{len(pairs)} distinct pairs, {len(rows)} distinct glosses")
for inside, outs in rows:
    total = sum(outs.values())
    if total < min_count:
        continue
    print(f"{total:4}  ({inside})  <-  " + " | ".join(f"{o} x{n}" for o, n in outs.most_common(4)))
