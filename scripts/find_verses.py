"""Show every verse message ending in "little children" with the lines before/after it."""
import re
import sys
import unicodedata
from pathlib import Path

lines = unicodedata.normalize("NFKC", Path(sys.argv[1]).read_text(encoding="utf-8")).splitlines()
before = int(sys.argv[2]) if len(sys.argv) > 2 else 14
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 999
hits = [i for i, l in enumerate(lines) if re.search(r"little\s+children", l, re.I)]
print("total lines mentioning 'little children':", len(hits))
for i in hits[:limit]:
    print(f"\n===== line {i + 1} =====")
    for j in range(max(0, i - before), min(len(lines), i + 3)):
        print(f"{j + 1:6}: {lines[j]!r}")
