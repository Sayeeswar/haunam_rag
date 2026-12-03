"""Print book questions by number: .venv/Scripts/python.exe -X utf8 scripts/show_questions.py 199 200 ..."""
import json
import sys
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "data" / "processed" / "qa.jsonl"
qa = {}
for line in path.read_text(encoding="utf-8").splitlines():
    if line:
        rec = json.loads(line)
        qa[rec["num"]] = rec
full = "--full" in sys.argv
for arg in (a for a in sys.argv[1:] if a != "--full"):
    rec = qa.get(int(arg))
    if rec:
        answer = rec["answer"] if full else rec["answer"][:220]
        print(f"Q{rec['num']} p{rec['pdf_page']} | {rec['question']}\n    {answer}\n")
