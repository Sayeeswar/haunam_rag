"""How were sources found, and how are given docs linked in the graph? (offline, read-only)

Run: .venv/Scripts/python.exe -X utf8 scripts/diag_links.py [chat.json] q015 q016 q476 q416 ...
     chat.json defaults to the newest file in data/chats/.
"""
import json
import sys
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
args = sys.argv[1:]
chat_path = Path(args.pop(0)) if args and args[0].endswith(".json") else \
    max((ROOT / "data" / "chats").glob("*.json"), key=lambda p: p.stat().st_mtime)
refs = args or ["q015", "q016", "q476", "q416", "q411"]

chat = json.loads(chat_path.read_text(encoding="utf-8"))
print(f"chat: {chat_path.name}")
reply = next((m for m in reversed(chat["messages"]) if m["role"] == "assistant"), {})
for p in reply.get("parts") or []:
    print(f"  part: {p['question']}\n        -> {p['refs']}")
print("\nsources of the last answer:")
for s in reply.get("sources") or []:
    print(f"  {s['ref_id']:<8} {s.get('source'):<18} {s.get('score', 0):.3f}  for={s.get('found_for')}")
    for r in s.get("reasons") or []:
        print(f"           - {r}")

g = nx.read_graphml(ROOT / "data" / "graph" / "graph.graphml")
print("\ngraph edges between / around the given docs:")
for ref in refs:
    if ref not in g:
        print(f"  {ref}: not in graph")
        continue
    out = [(v, d.get("rel")) for _, v, d in g.out_edges(ref, data=True) if d.get("rel") != "mentions"]
    inc = [(u, d.get("rel")) for u, _, d in g.in_edges(ref, data=True) if d.get("rel") != "mentions"]
    concepts = sorted(v.split(":", 1)[1] for _, v, d in g.out_edges(ref, data=True)
                      if d.get("rel") == "mentions")
    print(f"  {ref}: out {out}\n         in  {inc}\n         concepts {concepts}")
for a in refs:
    for b in refs:
        if a < b and a in g and b in g:
            shared = {v for _, v, d in g.out_edges(a, data=True) if d.get("rel") in ("mentions", "in_topic")} & \
                     {v for _, v, d in g.out_edges(b, data=True) if d.get("rel") in ("mentions", "in_topic")}
            if shared:
                print(f"  {a} & {b} share: {sorted(shared)}")
