"""Count lines per dominant font across the whole PDF and sample lines of one font.

Usage: python font_survey.py BOOK.pdf [FONT_SUBSTRING]
"""
import sys
from collections import Counter, defaultdict

import pdfplumber

path = sys.argv[1]
target = sys.argv[2] if len(sys.argv) > 2 else None
counts: Counter = Counter()
blocks = defaultdict(list)  # page -> consecutive target-font runs

with pdfplumber.open(path) as pdf:
    for pno, page in enumerate(pdf.pages, start=1):
        run: list[str] = []
        for line in page.extract_text_lines(return_chars=True):
            chars = [c for c in line["chars"] if c["text"].strip()]
            if not chars:
                continue
            font = Counter(c["fontname"].split("+")[-1] for c in chars).most_common(1)[0][0]
            counts[font] += 1
            if target and target in font:
                run.append(line["text"])
            elif run:
                blocks[pno].append(run)
                run = []
        if run:
            blocks[pno].append(run)

print("lines per font:")
for font, n in counts.most_common():
    print(f"  {n:6}  {font}")
if target:
    total = sum(len(b) for b in blocks.values())
    print(f"\n{total} runs of '{target}' lines; first and last line of each:")
    for pno, runs in blocks.items():
        for r in runs:
            last = r[-1][-60:] if len(r) > 1 else ""
            print(f"  p{pno:3} {len(r):2} lines | {r[0][:60]!r} ... {last!r}")
