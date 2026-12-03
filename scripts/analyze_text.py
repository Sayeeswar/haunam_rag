"""Inspect the dumped book text: numbering gaps, special sections, ending."""
import re
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
start = int(sys.argv[2]) if len(sys.argv) > 2 else 200

print("--- lines 205-240 ---")
print("\n".join(lines[204:240]))

print("\n--- numbering gaps / duplicates ---")
prev = None
for i, line in enumerate(lines[start:], start=start + 1):
    m = re.match(r"^\s*(\d{1,3})\)\s", line)
    if m:
        n = int(m.group(1))
        if prev is not None and n != prev + 1:
            print(f"line {i}: {prev} -> {n} | {line[:80]}")
        prev = n

print("\n--- end of book ---")
print("\n".join(lines[-40:]))
