"""Find candidate verse blocks: text ending in '!' just before a date line or question.

For each, walk back to the previous sentence end and print the block, flagging
whether it addresses the "little children" and how many lines end with a comma.
"""
import re
import sys
import unicodedata
from pathlib import Path

raw = unicodedata.normalize("NFKC", Path(sys.argv[1]).read_text(encoding="utf-8")).splitlines()
show = sys.argv[2] if len(sys.argv) > 2 else "all"
# drop page markers, headers, page numbers so blocks are contiguous
lines = [l for l in raw if not (l.startswith("<<<PAGE") or re.match(r"^\s*Anjaneya.s Command", l)
                                or re.match(r"^\s*\d{1,3}\s*$", l))]

DATE = re.compile(r"^\s*\d{1,2}\s*[-–]\s*\d{1,2}\s*[-–]\s*\d{4}")
QUES = re.compile(r"^\s*\d{1,3}\)\.?\s")
SENT_END = re.compile(r"[.?!][\"')\s]*$")
CHILD = re.compile(r"\b(my|O)\s+(sweet\s+|dear\s+)?little\s+children", re.I)

found = 0
for i in range(1, len(lines)):
    if not (DATE.match(lines[i]) or QUES.match(lines[i])):
        continue
    end = i - 1
    while end > 0 and not lines[end].strip():
        end -= 1
    if not lines[end].rstrip().endswith("!"):
        continue
    start = end
    while start - 1 > 0 and not SENT_END.search(lines[start - 1]) and not lines[start - 1].startswith("\t") \
            and not DATE.match(lines[start - 1]) and end - start < 30:
        start -= 1
    block = lines[start:end + 1]
    child = any(CHILD.search(l) for l in block)
    commas = sum(l.rstrip().endswith(",") for l in block)
    if show == "nochild" and child:
        continue
    found += 1
    print(f"\n=== lines {start + 1}-{end + 1} | {len(block)} lines | child={child} | comma-ends={commas}")
    print("   PREV:", repr(lines[start - 1][-90:]))
    for l in block:
        print("   ", repr(l))
print("\ncandidates:", found)
