"""Spot-check extract.py output: given questions, rare concepts, documents without concepts."""
import json
import sys
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"
mentions = {r["ref_id"]: r for r in map(json.loads, (proc / "mentions.jsonl").read_text(encoding="utf-8").splitlines())}
stats = json.loads((proc / "concept_stats.json").read_text(encoding="utf-8"))
qa = {r["id"]: r for r in map(json.loads, (proc / "qa.jsonl").read_text(encoding="utf-8").splitlines())}

for qid in sys.argv[1:] or ["q148", "q082", "q085", "q151"]:
    m = mentions[qid]
    print(f"{qid}: {qa[qid]['question'][:70]}")
    print("   in question:", m["in_question"])
    print("   all:", ", ".join(f"{c} x{n}" for c, n in m["concepts"].items()))

print("\nrarest concepts (documents):")
for cid, s in sorted(stats.items(), key=lambda kv: kv[1]["documents"])[:15]:
    print(f"   {s['documents']:3}  {s['name']}")
print("\ndocuments without concepts:")
for rid, m in mentions.items():
    if not m["concepts"]:
        text = qa[rid]["question"] + " | " + qa[rid]["answer"][:120] if rid in qa else rid
        print("  ", rid, text)
