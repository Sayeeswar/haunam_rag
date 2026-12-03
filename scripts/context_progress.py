"""Show how far context.py has got: questions done, per provider and model, and how many depend."""
import json
from collections import Counter
from pathlib import Path

cache_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "context_cache.json"
cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
print(f"questions done: {len(cache)} of 271")
print(f"depend on the previous one: {sum(v['depends_on_previous'] for v in cache.values())}")
by = Counter(f"{v.get('provider', 'openrouter')} / {v['model']}" for v in cache.values())
for name, n in by.most_common():
    print(f"  {n:4}  {name}")
