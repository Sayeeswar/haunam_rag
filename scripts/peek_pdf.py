"""Print the extracted text of selected PDF pages, to inspect the book's layout."""
import sys
from pypdf import PdfReader

path = sys.argv[1]
pages = [int(p) for p in sys.argv[2:]] or [1, 2, 3]
reader = PdfReader(path)
print("total pages:", len(reader.pages))
for p in pages:
    if 1 <= p <= len(reader.pages):
        print(f"\n===== PAGE {p} =====")
        print(reader.pages[p - 1].extract_text())
