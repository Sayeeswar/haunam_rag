"""Check ingest.DATE_RE against every date-like line of the extracted book text.

Prints the lines that start like a date (d-m-yyyy) but don't match DATE_RE, plus
the glued ones (time stuck to the year) and how they parse.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ingest import DATE_RE, parse_date  # noqa: E402

DATE_START = re.compile(r"^\s*\d{1,2}\s*[-–]\s*\d{1,2}\s*[-–]\s*\d{4}")
GLUED = re.compile(r"^\s*\d{1,2}\s*[-–]\s*\d{1,2}\s*[-–]\s*\d{4}\d")

lines = (ROOT / "data" / "processed" / "book_text.txt").read_text(encoding="utf-8").splitlines()
date_like = [l for l in lines if DATE_START.match(l)]
misses = [l for l in date_like if not DATE_RE.match(l)]
print(f"date-like lines: {len(date_like)}, not matched: {len(misses)}")
for l in misses:
    print("  MISS", repr(l))
print("glued:")
for l in date_like:
    if GLUED.match(l):
        m = DATE_RE.match(l)
        print(f"  {l.strip():24} -> {parse_date(m) if m else 'NO MATCH'}")
