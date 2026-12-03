"""Count rewrites that are the original question minus 'Swami' / punctuation / case."""
import json
import re
from collections import Counter
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"
cache = json.loads((proc / "context_cache.json").read_text(encoding="utf-8"))
qa = {r["id"]: r for r in map(json.loads, (proc / "qa.jsonl").read_text(encoding="utf-8").splitlines())}


def norm(text: str) -> str:
    text = re.sub(r"\bswami\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


trivial, total = Counter(), Counter()
for qid, v in cache.items():
    if v["depends_on_previous"]:
        prov = v.get("provider", "openrouter")
        total[prov] += 1
        if norm(v["standalone_question"]) == norm(qa[qid]["question"]):
            trivial[prov] += 1
for prov in total:
    print(f"{prov:11} {trivial[prov]:3} of {total[prov]:3} 'dependent' rewrites only drop Swami/punctuation")
