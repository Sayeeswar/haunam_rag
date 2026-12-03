"""List runs of consecutive verse-font lines (HelveticaNeue-BoldItalic, size 12) in the PDF.

Also prints the lines that separate two runs when the gap is short (<= 3 lines), to spot
verses that are split by something unexpected.
"""
import sys
from collections import Counter
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "raw" / "anjaneyas-command-vol-1-english.pdf"

lines = []  # (page, font, size, x0, text)
with pdfplumber.open(path) as pdf:
    for pno, page in enumerate(pdf.pages, 1):
        for line in page.extract_text_lines(return_chars=True):
            chars = [c for c in line["chars"] if c["text"].strip()]
            if not chars:
                continue
            font = Counter(c["fontname"].split("+")[-1] for c in chars).most_common(1)[0][0]
            size = Counter(round(c["size"]) for c in chars).most_common(1)[0][0]
            t = line["text"].strip()
            if (t.startswith("Anjaneya") and "vol" in t) or set(t) <= set("….") \
                    or (t.isdigit() and len(t) <= 3):
                continue  # running header, its dotted rule, page number
            lines.append((pno, font, size, round(line["x0"], 1), t))

VERSE_FONTS = {"HelveticaNeue-BoldItalic", "Helvetica-BoldOblique"}
is_verse = [f in VERSE_FONTS and s == 12 for _, f, s, _, _ in lines]
runs = []  # (start, end) indexes, inclusive
i = 0
while i < len(lines):
    if is_verse[i]:
        j = i
        while j + 1 < len(lines) and is_verse[j + 1]:
            j += 1
        runs.append((i, j))
        i = j + 1
    else:
        i += 1

print(len(runs), "runs")
prev_end = None
for a, b in runs:
    if prev_end is not None and a - prev_end - 1 <= 3:
        for k in range(prev_end + 1, a):
            p, f, s, x, t = lines[k]
            print(f"      GAP p{p} {f} {s} x={x}: {t[:80]}")
    print(f"--- p{lines[a][0]}-{lines[b][0]} n={b - a + 1}: {lines[a][4][:60]} ... {lines[b][4][-45:]}")
    prev_end = b

print("\nLine count by (font, size):")
for (f, s), n in sorted(Counter((f, s) for _, f, s, _, _ in lines).items()):
    print(f"  {f} {s}: {n}")
print("\nVerse-style lines at other sizes:")
for p, f, s, x, t in lines:
    if ("BoldItalic" in f or "BoldOblique" in f) and s != 12:
        print(f"  p{p} {f} {s}: {t[:80]}")
