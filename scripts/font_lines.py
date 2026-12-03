"""Print each text line of the given PDF pages with its dominant font, size and x position."""
import sys
from collections import Counter

import pdfplumber

path = sys.argv[1]
pages = [int(p) for p in sys.argv[2:]]
with pdfplumber.open(path) as pdf:
    for p in pages:
        page = pdf.pages[p - 1]
        print(f"\n===== PAGE {p} =====")
        for line in page.extract_text_lines(return_chars=True):
            chars = [c for c in line["chars"] if c["text"].strip()]
            if not chars:
                continue
            font = Counter(c["fontname"] for c in chars).most_common(1)[0][0]
            size = Counter(round(c["size"], 1) for c in chars).most_common(1)[0][0]
            print(f"{font[:28]:28} {size:5} x={line['x0']:6.1f} | {line['text'][:80]}")
