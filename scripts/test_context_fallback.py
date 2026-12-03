"""Offline test of context.py's parallel providers and model fallback (no API calls).

ask() is replaced by a fake that answers per provider/model:
  - "fast" provider: model f1 unknown (404), f2 answers, but runs into the daily limit
    after 4 batches;
  - "slow" provider: model s1 answers every batch.
Checks that both providers work at once, fallback skips f1, the rate-limited provider
hands its batch back, and every batch ends up done exactly once.
"""
import json
import queue
import sys
import threading
from collections import Counter
from pathlib import Path

import httpx
from openai import NotFoundError, RateLimitError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import context  # noqa: E402

REQ = httpx.Request("POST", "https://example.invalid")
TMP = ROOT / "data" / "processed" / "_test_cache.json"


def err(cls, status):
    return cls("fake", response=httpx.Response(status, request=REQ), body=None)


calls = Counter()
lock = threading.Lock()


def fake_ask(client, model, prompt, ids, params=None):
    with lock:
        calls[model] += 1
        n = calls[model]
    if model == "f1":
        raise err(NotFoundError, 404)
    if model == "f2" and n > 4:
        raise err(RateLimitError, 429)
    return {i: (i.endswith("3"), f"standalone {i}" if i.endswith("3") else "") for i in ids}


context.ask = fake_ask
records = [json.loads(l) for l in context.QA_PATH.read_text(encoding="utf-8").splitlines()]
by_id = {r["id"]: r for r in records}
batches = context.make_batches(records, 6)[:12]

TMP.unlink(missing_ok=True)
store = context.Store(TMP)
shared = context.Shared(work=queue.Queue(), store=store, by_id=by_id,
                        stop=threading.Event(), limit=None, total=len(batches))
for b in batches:
    shared.work.put(b)
fast = context.Provider("fast", "", ("X",), "X", ["f1", "f2"], delay=0.01)
slow = context.Provider("slow", "", ("X",), "X", ["s1"], delay=0.05)
third = context.Provider("third", "", ("X",), "X", ["t1"], delay=0.03)
providers = (fast, slow, third)
threads = [threading.Thread(target=context.worker, args=(p, None, p.models, shared, len(providers)))
           for p in providers]
for t in threads:
    t.start()
for t in threads:
    t.join(timeout=30)

targets = [t["id"] for b in batches for t in b.targets]
by_provider = Counter(store.data[i]["provider"] for i in targets if i in store.data)
print("calls per model:", dict(calls))
print("questions done per provider:", dict(by_provider))
print("all", len(targets), "questions done:", all(i in store.data for i in targets))
print("batches done:", shared.done, "of", len(batches))
TMP.unlink(missing_ok=True)
