"""Show what the LLM actually receives for a passage (after the length budget).

Run: .venv/Scripts/python.exe -X utf8 scripts/diag_passage.py q370 [n_sources_in_prompt] [search words...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prompting  # noqa: E402

ref = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
words = sys.argv[3:]
rec = next(json.loads(line) for line in (ROOT / "data/processed/qa.jsonl").read_text(encoding="utf-8").splitlines()
           if line and json.loads(line)["id"] == ref)
src = {"kind": "qa", "num": rec["num"], "pdf_page": rec["pdf_page"], "session": rec.get("session"),
       "question": rec["question"], "text": rec["answer"]}
limit = min(prompting.PASSAGE_CHARS, max(800, prompting.TOTAL_CHARS // n))
sent = prompting.format_passage(src, limit)
print(f"{ref}: answer {len(rec['answer'])} chars; limit per passage with {n} sources = {limit}")
print(f"sent to the LLM: {len(sent)} chars; trimmed: {'[...]' in sent}")
for w in words:
    in_book = rec["answer"].count(w)
    in_sent = sent.count(w)
    print(f"  '{w}': {in_book}x in the book's answer, {in_sent}x in what the LLM saw")
if "[...]" in sent:
    cut_start = sent.index("[...]")
    print("\n--- text just before the cut ---\n" + sent[max(0, cut_start - 300):cut_start])
    print("--- text just after the cut ---\n" + sent[cut_start + 5:cut_start + 400])
