"""List answers/sections that still address 'my ... children' (possible missed verses)."""
import json
import re
from pathlib import Path

proc = Path(__file__).resolve().parents[1] / "data" / "processed"
CHILD = re.compile(r"\b(my|O)\s+((sweet|dear|naive|very)\s+)*(little\s+)?children", re.I)

for name, key in (("qa.jsonl", "answer"), ("sections.jsonl", "text")):
    for line in (proc / name).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        for m in CHILD.finditer(rec[key]):
            ctx = rec[key][max(0, m.start() - 260): m.end() + 40].replace("\n", " / ")
            print(f"[{rec['id']}] ...{ctx}\n")
