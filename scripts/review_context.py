"""Review context.py results: dependency rate per provider and sample rewrites.

Run:  python scripts/review_context.py [N]     (N sample rewrites per provider, default 4)
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"
cache = json.loads((proc / "context_cache.json").read_text(encoding="utf-8"))
qa = {r["id"]: r for r in map(json.loads, (proc / "qa.jsonl").read_text(encoding="utf-8").splitlines())}
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4

groups = defaultdict(list)
for qid, v in cache.items():
    groups[v.get("provider", "openrouter")].append((qid, v))

for prov, items in sorted(groups.items()):
    dep = [x for x in items if x[1]["depends_on_previous"]]
    print(f"\n===== {prov}: {len(dep)}/{len(items)} depend ({100 * len(dep) // len(items)}%)")
    random.seed(1)
    for qid, v in random.sample(dep, min(n, len(dep))):
        print(f"\n[{qid}] PREV: {qa[qa[qid]['prev_id']]['question']}")
        print(f"       ORIG: {qa[qid]['question']}")
        print(f"       NEW : {v['standalone_question']}")
    no = [x for x in items if not x[1]["depends_on_previous"]]
    for qid, v in random.sample(no, min(2, len(no))):
        print(f"\n[{qid}] (kept) PREV: {qa[qa[qid]['prev_id']]['question']}")
        print(f"              ORIG: {qa[qid]['question']}")
