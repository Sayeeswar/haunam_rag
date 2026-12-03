"""Print line ranges (or lines matching a regex, with context) from a text file."""
import re
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
for arg in sys.argv[2:]:
    if arg.startswith("re:"):
        pat = re.compile(arg[3:])
        for i, line in enumerate(lines):
            if pat.search(line):
                print(f"--- match at line {i + 1} ---")
                print("\n".join(f"{j + 1}: {lines[j]}" for j in range(max(0, i - 3), min(len(lines), i + 4))))
    else:
        a, b = (int(x) for x in arg.split("-"))
        print(f"--- lines {a}-{b} ---")
        print("\n".join(f"{j}: {lines[j - 1]}" for j in range(a, b + 1)))
