"""Print the glossary built from the book (data/concepts.json), optionally filtered.

Run: .venv/Scripts/python.exe -X utf8 scripts/show_glossary.py [word ...]
"""
import json
import sys
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "data" / "concepts.json"
data = json.loads(path.read_text(encoding="utf-8"))
concepts = data if isinstance(data, list) else data.get("concepts", data)
words = [w.lower() for w in sys.argv[1:]]
rows = []
for c in concepts:
    text = " ".join([c.get("name", "")] + c.get("aliases", [])).lower()
    if not words or any(w in text for w in words):
        rows.append(c)
print(f"{len(rows)} of {len(concepts)} entries")
for c in sorted(rows, key=lambda c: c.get("name", "").lower()):
    aliases = ", ".join(a for a in c.get("aliases", []) if a.lower() != c.get("name", "").lower())
    print(f"- {c.get('name')}  [{c.get('type', '')}]" + (f"  · also: {aliases}" if aliases else ""))
