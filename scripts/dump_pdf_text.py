"""Dump the whole PDF's text to a file, with page markers, for inspection."""
import sys
from pathlib import Path
from pypdf import PdfReader

src, dst = sys.argv[1], sys.argv[2]
reader = PdfReader(src)
out = []
for i, page in enumerate(reader.pages, start=1):
    out.append(f"<<<PAGE {i}>>>")
    out.append(page.extract_text() or "")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
Path(dst).write_text("\n".join(out), encoding="utf-8")
print(f"wrote {len(reader.pages)} pages to {dst}")
