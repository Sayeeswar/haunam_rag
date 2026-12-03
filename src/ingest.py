"""Parse the source book into structured, ordered records.

Input : data/raw/anjaneyas-command-vol-1-english.pdf
Output: data/processed/qa.jsonl        one record per numbered question
        data/processed/sections.jsonl  non-Q&A sections (e.g. "Atma Bodha")
        data/processed/topics.json     the book's topic index -> question numbers

Book layout (observed):
  - Every page starts with a running header "Anjaneya's Command vol 1 ......"
    and most end with a printed page number on its own line.
  - Questions are numbered "N) question text?" (once "N). ..."), 1..491, in order.
    Numbered lists also appear inside answers, so a numbered line only counts
    as a question when its number is the next one expected.
  - Answers follow the question, usually starting on a tab-indented line.
  - Date lines ("05-08-2015    7:20 PM") mark the session a question was asked in.
  - The topic index ("Table of Contents") maps topics to question numbers.

Run:  python src/ingest.py
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "data" / "raw" / "anjaneyas-command-vol-1-english.pdf"
OUT_DIR = ROOT / "data" / "processed"

# Sections that are not Q&A and are not introduced by a date line.
EXTRA_SECTION_TITLES = {"Important things"}
# Parsing stops at this line (the back matter after it is not content).
END_MARKER = "(Continued"
# How far ahead the next question number may jump (the book skips Q263).
MAX_NUMBER_GAP = 2

HEADER_RE = re.compile(r"^\s*Anjaneya.s Command\s+vol", re.IGNORECASE)
# Line starts that identify the publisher/imprint page.
PUBLISHER_KEYS = ("First Print:", "Second Print:", "Copyrights:", "Author Address:",
                  "English Translation:", "Phone:", "Printing:")
# Verse messages are set in their own font (see find_verse_runs). Body text is
# HelveticaNeue, questions and dates HelveticaNeue-Bold.
# From about p274 the book switches to Helvetica: verses are then Helvetica-BoldOblique.
VERSE_FONTS = {"HelveticaNeue-BoldItalic", "Helvetica-BoldOblique"}
VERSE_SIZE = 12          # other sizes in that font are headings (16), Sanskrit lines (14), a note (13)
VERSE_TAIL_SIZE = 13     # a size-13 line right after a verse closes it (p140)
VERSE_MIN_LINES = 2      # a single verse-font line is a heading ("* One without doubts ... *")
# Verse-font runs that are not verse messages, by the start of their first line.
VERSE_KEEP = (
    "Drushaa draghee yasyaa",       # p121: quoted Sanskrit shloka
    "pacifier of all suffering",    # p193: prayer to the Sun quoted in an answer
)
# First line of the preface's opening page.
PREFACE_START_RE = re.compile(r"^(Aanjaeyuni Aanathi|Foreword|Preface)\b", re.IGNORECASE)
PAGE_NUM_RE = re.compile(r"^\s*\d{1,3}\s*$")
DATE_RE = re.compile(
    r"^\s*(\d{1,2})\s*[-–]\s*(\d{1,2})\s*[-–]\s*(\d{4})"
    # The time may be glued to the year ("06-03-20189:45 AM" = 06-03-2018 9:45 AM).
    r"(?:\s*(\d{1,2})[:.](\d{2})\s*([AaPp])\.?\s*[Mm]\.?)?\s*$"
)
QUESTION_RE = re.compile(r"^\s*(\d{1,3})\)\.?\s+(.*\S)\s*$")
# Openers that suggest a question leans on the previous one. Only a hint:
# context.py makes the real decision with the LLM.
FOLLOW_UP_RE = re.compile(
    r"^(swami,?\s*)?(then|so|but|and|also|if so|in that case|what about|how about|"
    r"is that|does that|is it|does it|why is that|that|this|those|these|such)\b",
    re.IGNORECASE,
)

log = logging.getLogger("ingest")


# --------------------------------------------------------------------------- text


def normalize(text: str) -> str:
    """Unicode-normalize (turns ligatures like 'ﬁ' into 'fi') and tidy quotes/spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return text.replace(" ", " ")


# A page is a (pdf_page_number, lines) pair.
Page = tuple[int, list[str]]


def extract_pages(pdf_path: Path) -> list[Page]:
    """Read the PDF and return the normalized text lines of every page."""
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(str(pdf_path))
    return [
        (page_no, [l.rstrip() for l in normalize(page.extract_text() or "").splitlines()])
        for page_no, page in enumerate(reader.pages, start=1)
    ]


def remove_running_header(pages: list[Page]) -> list[Page]:
    """Drop the "Anjaneya's Command vol 1 ......" header line at the top of each page."""
    cleaned = []
    for page_no, lines in pages:
        if lines and HEADER_RE.match(lines[0]):
            lines = lines[1:]
        cleaned.append((page_no, lines))
    return cleaned


def remove_page_number(pages: list[Page]) -> list[Page]:
    """Drop the printed page number on its own line at the bottom of each page."""
    cleaned = []
    for page_no, lines in pages:
        lines = list(lines)
        while lines and not lines[-1].strip():
            lines.pop()
        if lines and PAGE_NUM_RE.match(lines[-1]):
            lines.pop()
        cleaned.append((page_no, lines))
    return cleaned


def remove_publisher_details(pages: list[Page]) -> list[Page]:
    """Drop the publisher/imprint page(s): print dates, copyright, addresses, phones."""
    def is_publisher_page(lines: list[str]) -> bool:
        hits = sum(any(line.strip().startswith(key) for line in lines) for key in PUBLISHER_KEYS)
        return hits >= 2

    kept = [(n, lines) for n, lines in pages if not is_publisher_page(lines)]
    for n, _ in pages:
        if all(n != k for k, _ in kept):
            log.info("removed publisher details: page %d", n)
    return kept


def remove_preface(pages: list[Page]) -> list[Page]:
    """Drop the preface: from its first page up to (not including) the first dated page.

    The preface starts with the "Aanjaeyuni Aanathi" acrostic or a "Foreword"/"Preface"
    heading, and runs until the Q&A body begins (the first page with a session date).
    """
    def first_content_line(lines: list[str]) -> str:
        return next((l.strip() for l in lines if l.strip()), "")

    start = next((i for i, (_, lines) in enumerate(pages)
                  if PREFACE_START_RE.match(first_content_line(lines))), None)
    if start is None:
        log.warning("no preface found; nothing removed")
        return pages
    end = next((i for i in range(start, len(pages))
                if any(DATE_RE.match(l) for l in pages[i][1])), len(pages))
    log.info("removed preface: pages %d-%d", pages[start][0], pages[end - 1][0])
    return pages[:start] + pages[end:]


def remove_mantra_page(pages: list[Page]) -> list[Page]:
    """Drop the opening Gayatri mantra page ("... Vidmahe ... Prachodayat")."""
    def is_mantra_page(lines: list[str]) -> bool:
        text = " ".join(lines)
        return "Vidmahe" in text and "Prachodayat" in text and len(text.split()) < 60

    kept = []
    for n, lines in pages:
        if is_mantra_page(lines):
            log.info("removed mantra page: page %d", n)
        else:
            kept.append((n, lines))
    return kept


VerseLine = tuple[int, str]  # (pdf_page_number, text)


def find_verse_runs(pdf_path: Path) -> list[list[VerseLine]]:
    """Find the verse messages from the PDF's fonts.

    Hanuman's verse messages are set centred in bold italic at size 12
    (HelveticaNeue-BoldItalic, later Helvetica-BoldOblique), a font no other body
    text uses at that size. Consecutive lines in that font form
    one run; the running header, its dotted rule and the page number don't break a
    run, so a verse continuing onto the next page stays whole. A run is a verse
    message unless it is a single line (a heading) or listed in VERSE_KEEP.
    """
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    runs: list[list[VerseLine]] = []
    current: list[VerseLine] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            for line in page.extract_text_lines(return_chars=True):
                chars = [c for c in line["chars"] if c["text"].strip()]
                text = normalize(line["text"]).strip()
                if not chars or HEADER_RE.match(text) or PAGE_NUM_RE.match(text) \
                        or set(text) <= set("…."):
                    continue  # running header, its dotted rule, page number
                font = Counter(c["fontname"].split("+")[-1] for c in chars).most_common(1)[0][0]
                size = Counter(round(c["size"]) for c in chars).most_common(1)[0][0]
                if font in VERSE_FONTS and (size == VERSE_SIZE
                                            or (size == VERSE_TAIL_SIZE and current)):
                    current.append((page_no, text))
                elif current:
                    runs.append(current)
                    current = []
    if current:
        runs.append(current)

    verses = []
    for run in runs:
        first = run[0][1]
        if len(run) < VERSE_MIN_LINES or first.startswith(VERSE_KEEP):
            log.info("kept verse-font text on page %d: %r", run[0][0], first)
        else:
            verses.append(run)
    return verses


def remove_verse_messages(pages: list[Page], verses: list[list[VerseLine]]) -> list[Page]:
    """Drop the verse-message lines (found by find_verse_runs) from the extracted text.

    Each verse line is matched, ignoring whitespace, to a line on the same page, after
    the previous match on that page. Lines that can't be matched are logged.
    Removed verses are written to data/processed/removed_verses.txt for review.
    """
    def key(text: str) -> str:
        return "".join(text.split())

    keys = {n: [key(line) for line in lines] for n, lines in pages}
    cursor = {n: 0 for n in keys}
    remove: set[tuple[int, int]] = set()   # (page, line index)
    report: list[str] = []
    unmatched = 0

    for run in verses:
        if all(n not in keys for n, _ in run):
            continue  # on a page already dropped (the preface)
        out = []
        for n, text in run:
            page_keys = keys.get(n, [])
            k = key(text)
            idx = next((i for i in range(cursor.get(n, 0), len(page_keys)) if page_keys[i] == k),
                       None)
            if idx is None:
                unmatched += 1
                log.warning("verse line not found on page %d: %r", n, text)
                out.append(f"[NOT FOUND] {text}")
                continue
            remove.add((n, idx))
            cursor[n] = idx + 1
            out.append(text)
        pages_of_run = f"{run[0][0]}" if run[0][0] == run[-1][0] else f"{run[0][0]}-{run[-1][0]}"
        report.append(f"=== page {pages_of_run} ===\n" + "\n".join(out) + "\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "removed_verses.txt").write_text("\n".join(report), encoding="utf-8")
    log.info("removed verse messages: %d verses, %d lines (%d lines not found)",
             len(report), len(remove), unmatched)
    return [(n, [line for i, line in enumerate(lines) if (n, i) not in remove])
            for n, lines in pages]


def clean_pages(pages: list[Page], pdf_path: Path) -> list[Page]:
    """Apply every cleaning step, in order.

    The header and page number go first, so the later steps see each page's real
    first and last lines. Verse removal runs last, on the cleaned text.
    """
    for step in (remove_running_header, remove_page_number, remove_publisher_details,
                 remove_mantra_page, remove_preface):
        pages = step(pages)
    return remove_verse_messages(pages, find_verse_runs(pdf_path))


def load_lines(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract and clean the book; return (pdf_page, line) for every remaining line."""
    pages = clean_pages(extract_pages(pdf_path), pdf_path)
    return [(page_no, line) for page_no, lines in pages for line in lines]


def join_lines(lines: list[str]) -> str:
    """Join wrapped PDF lines into paragraphs.

    A tab-indented line starts a new paragraph; a word broken with a hyphen
    at a line end is rejoined.
    """
    paragraphs: list[str] = []
    current = ""
    for raw in lines:
        if not raw.strip():
            continue
        starts_paragraph = raw.startswith("\t") and current
        line = " ".join(raw.split())
        if starts_paragraph:
            paragraphs.append(current)
            current = line
        elif current.endswith("-") and line[:1].islower() and current[-2:-1].isalpha():
            current = current[:-1] + line
        else:
            current = f"{current} {line}" if current else line
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs).strip()


def parse_date(match: re.Match) -> str:
    """Date-line match -> ISO string ('2015-08-05T19:20' or '2015-08-05')."""
    day, month, year, hour, minute, ampm = match.groups()
    date = datetime(int(year), int(month), int(day))
    if hour is None:
        return date.strftime("%Y-%m-%d")
    h = int(hour) % 12 + (12 if ampm.lower() == "p" else 0)
    return date.replace(hour=h, minute=int(minute)).strftime("%Y-%m-%dT%H:%M")


# ---------------------------------------------------------------------- topic index


@dataclass
class Topic:
    id: str
    label: str
    parent: str | None = None
    aliases: list[str] = field(default_factory=list)
    questions: list[int] = field(default_factory=list)
    note: str = ""
    _numbers: str = ""  # raw number text, parsed at the end


NUMBERS_TAIL_RE = re.compile(r"(?:(?<=\s)|^)((?:to\s+)?\d[\d\s,.]*(?:to\s+\d[\d\s,.]*)*)$")


def split_label_numbers(text: str) -> tuple[str, str]:
    """'Mind control   21, 24, 37,' -> ('Mind control', '21, 24, 37,')."""
    text = " ".join(text.split())
    m = NUMBERS_TAIL_RE.search(text)
    if not m:
        return text, ""
    return text[: m.start()].strip(), m.group(1).strip()


def parse_number_list(text: str) -> list[int]:
    """'27 to 33, 222, 188,189.' -> [27..33, 188, 189, 222] (sorted, unique)."""
    numbers: set[int] = set()
    for token in re.split(r",", text.replace(".", ",")):
        token = token.strip()
        if not token:
            continue
        rng = re.fullmatch(r"(\d+)\s*to\s*(\d+)", token)
        if rng:
            numbers.update(range(int(rng.group(1)), int(rng.group(2)) + 1))
        elif token.isdigit():
            numbers.add(int(token))
        else:
            log.warning("index: could not parse number token %r", token)
    return sorted(numbers)


def slug(text: str) -> str:
    return "topic_" + re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_topic_index(lines: list[str]) -> list[Topic]:
    """Parse the 'Table of Contents' topic index into a two-level topic list."""
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == "Table of Contents")
    except StopIteration:
        log.warning("no 'Table of Contents' found; topic index skipped")
        return []

    topics: list[Topic] = []
    main: Topic | None = None   # current top-level topic
    last: Topic | None = None   # entry that continuation lines attach to
    last_was_alias = False

    for raw in lines[start + 1:]:
        text = raw.strip()
        if not text or text.startswith("Preface"):
            continue
        m = re.match(r"^(\d+)\)\s+(.*)$", text)
        if not m and not raw[:1].isspace() and not text[:1].isdigit() and not text.startswith("to "):
            break  # first non-indented, non-numbered line ends the index
        if m:
            body = m.group(2)
            if "Pages No" in body:  # e.g. "Atma Bodha 08-03-2016 to ... (Pages No. 50 - 63)"
                label = re.split(r"\s\d", body, maxsplit=1)[0].strip()
                main = last = Topic(slug(label), label, note=body[len(label):].strip())
            else:
                label, numbers = split_label_numbers(body)
                main = last = Topic(slug(label), label, _numbers=numbers)
            topics.append(main)
            last_was_alias = False
            continue

        label, numbers = split_label_numbers(text)
        if not label:                        # numbers only: continues the last entry
            last._numbers += " " + numbers
            last_was_alias = False
        elif not numbers:                    # label only: alias / wrapped label
            if last.label.endswith("/"):
                last.label = f"{last.label} {label}"
            elif last_was_alias and last.aliases:
                last.aliases[-1] = f"{last.aliases[-1]} {label}"
            else:
                last.aliases.append(label)
            last_was_alias = True
        elif last._numbers.rstrip().endswith(","):  # alias whose numbers continue the list
            last.aliases.append(label)
            last._numbers += " " + numbers
            last_was_alias = False
        else:                                # sub-topic of the current main topic
            last = Topic(slug(f"{main.label} {label}"), label, parent=main.id, _numbers=numbers)
            topics.append(last)
            last_was_alias = False

    for t in topics:
        t.questions = parse_number_list(t._numbers)
    return topics


# ------------------------------------------------------------------------ Q&A body


@dataclass
class QA:
    id: str
    num: int
    seq: int
    prev_id: str | None
    session: str | None
    pdf_page: int
    question: str
    answer: str
    same_session_as_prev: bool
    maybe_depends_on_previous: bool
    depends_on_previous: bool | None = None   # filled in by context.py
    standalone_question: str | None = None    # filled in by context.py
    topics: list[str] = field(default_factory=list)


@dataclass
class Section:
    id: str
    title: str | None
    session: str | None
    pdf_page: int
    after_question: int | None
    text: str
    sessions: list[str] = field(default_factory=list)  # every session the section spans
    turns: list[dict] = field(default_factory=list)    # dialogue turns, if any


SPEAKER_RE = re.compile(r"^\s*([QAHV]):\s*(.*)$")


def parse_turns(lines: list[str]) -> list[dict]:
    """Split dialogue lines ("Q: ...", "A: ...", "H: ...", "V: ...") into speaker turns."""
    turns: list[dict] = []
    for line in lines:
        m = SPEAKER_RE.match(line)
        if m:
            turns.append({"speaker": m.group(1), "lines": [m.group(2)]})
        elif turns and line.strip():
            turns[-1]["lines"].append(line)
    return [{"speaker": t["speaker"], "text": join_lines(t["lines"])} for t in turns]


def is_title_line(line: str) -> bool:
    """Short heading-like line, e.g. "Atma Bodha", "Swami's Message"."""
    text = line.strip()
    return 0 < len(text.split()) <= 4 and not re.search(r"[.,!?;:]$", text)


def is_question_line(line: str, expected: int, following: list[str],
                     require_qmark: bool = True) -> re.Match | None:
    """A numbered line is a question if its number is next in sequence and it reads like one.

    Normally a '?' must appear within the next few lines. Right after a session date,
    the number alone is enough (a few questions end in '.' or '!').
    """
    m = QUESTION_RE.match(line)
    if not m:
        return None
    n = int(m.group(1))
    if not expected <= n <= expected + MAX_NUMBER_GAP - 1:
        return None
    if not require_qmark:
        return m
    window = " ".join([m.group(2)] + [l.strip() for l in following[:4]])
    return m if "?" in window else None


def split_question(first: str, rest: list[str]) -> tuple[str, int]:
    """Return (question text, number of lines from `rest` it consumed).

    The question runs until a line ending in '?' (max 5 lines), or until the
    first tab-indented line, which starts the answer.
    """
    parts = [first]
    if re.search(r"\?[\s\"')]*$", first):
        return " ".join(" ".join(parts).split()), 0
    for i, line in enumerate(rest[:4], start=1):
        if line.startswith("\t"):
            return " ".join(" ".join(parts).split()), i - 1
        parts.append(line)
        if re.search(r"\?[\s\"')]*$", line):
            return " ".join(" ".join(parts).split()), i
    return " ".join(first.split()), 0


def parse_body(lines: list[tuple[int, str]]) -> tuple[list[QA], list[Section]]:
    texts = [l for _, l in lines]

    # The body starts at the first "1)" question that is preceded by a date line.
    body_start = None
    for i, t in enumerate(texts):
        if DATE_RE.match(t):
            nxt = next((j for j in range(i + 1, len(texts)) if texts[j].strip()), None)
            if nxt is not None and is_question_line(texts[nxt], 1, texts[nxt + 1:]):
                body_start = i
                break
    if body_start is None:
        raise RuntimeError("could not find the first question (1) after a date line")

    qas: list[QA] = []
    sections: list[Section] = []
    expected = 1
    session: str | None = None
    after_date = False           # the previous non-empty line was a session date
    current: dict | None = None  # the record being filled: {"kind", "obj", "lines"}

    def flush():
        if current is None:
            return
        text = join_lines(current["lines"])
        if current["kind"] == "qa":
            current["obj"].answer = text
            qas.append(current["obj"])
        elif text:  # skip sections left empty (e.g. a verse-only passage)
            current["obj"].text = text
            current["obj"].turns = parse_turns(current["lines"])
            sections.append(current["obj"])

    def open_section(title: str | None, page: int) -> dict:
        sec_id = (slug(title).replace("topic_", "sec_") if title
                  else f"sec_after_q{expected - 1:03d}")
        sec = Section(sec_id, title, session, page, expected - 1, "",
                      sessions=[session] if session else [])
        return {"kind": "section", "obj": sec, "lines": []}

    i = body_start
    while i < len(texts):
        page, line = lines[i]
        stripped = line.strip()
        if stripped.startswith(END_MARKER):
            break
        if not stripped:
            i += 1
            continue

        date = DATE_RE.match(line)
        if date:
            session = parse_date(date)
            after_date = True
            nxt = next((j for j in range(i + 1, len(texts)) if texts[j].strip()), None)
            if nxt is not None and DATE_RE.match(texts[nxt]):
                i += 1  # another date follows (e.g. after a removed verse): use the later one
                continue
            if nxt is not None and not is_question_line(texts[nxt], expected, texts[nxt + 1:],
                                                        require_qmark=False):
                if current is not None and current["kind"] == "section":
                    # A new date inside a section (e.g. Atma Bodha's daily parts): continue it.
                    current["obj"].sessions.append(session)
                else:
                    # A date followed by non-question text opens a non-Q&A section.
                    flush()
                    title = texts[nxt].strip() if is_title_line(texts[nxt]) else None
                    current = open_section(title, lines[nxt][0])
                    if title:
                        i = nxt  # skip the title line; the text starts after it
            i += 1
            continue

        if stripped in EXTRA_SECTION_TITLES:
            flush()
            session = None  # these sections are not dated in the book
            current = open_section(stripped, page)
            after_date = False
            i += 1
            continue

        qm = is_question_line(line, expected, texts[i + 1:], require_qmark=not after_date)
        after_date = False
        if qm:
            flush()
            num = int(qm.group(1))
            if num != expected:
                log.warning("question number jumps from %d to %d (page %d)", expected - 1, num, page)
            question, used = split_question(qm.group(2), texts[i + 1:])
            prev = qas[-1] if qas else None
            obj = QA(
                id=f"q{num:03d}",
                num=num,
                seq=len(qas) + 1,
                prev_id=prev.id if prev else None,
                session=session,
                pdf_page=page,
                question=question,
                answer="",
                same_session_as_prev=bool(prev and prev.session == session),
                maybe_depends_on_previous=bool(prev and prev.session == session
                                               and FOLLOW_UP_RE.match(question)),
            )
            current = {"kind": "qa", "obj": obj, "lines": []}
            expected = num + 1
            i += 1 + used
            continue

        if current is not None:
            current["lines"].append(line)
        i += 1

    flush()
    return qas, sections


# ---------------------------------------------------------------------------- main


def write_jsonl(path: Path, rows: list) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = load_lines(PDF_PATH)
    topics = parse_topic_index([l for _, l in lines])
    qas, sections = parse_body(lines)

    # Attach topic ids to each question from the book's own index.
    by_num = {q.num: q for q in qas}
    for t in topics:
        for n in t.questions:
            if n in by_num:
                by_num[n].topics.append(t.id)
            else:
                log.warning("index topic %r lists Q%d, which was not found", t.label, n)

    write_jsonl(OUT_DIR / "qa.jsonl", [asdict(q) for q in qas])
    write_jsonl(OUT_DIR / "sections.jsonl", [asdict(s) for s in sections])
    topic_rows = [{k: v for k, v in asdict(t).items() if not k.startswith("_")} for t in topics]
    (OUT_DIR / "topics.json").write_text(json.dumps(topic_rows, ensure_ascii=False, indent=2),
                                         encoding="utf-8")

    log.info("questions: %d (Q%d..Q%d)", len(qas), qas[0].num, qas[-1].num)
    log.info("sections : %s", [s.title for s in sections])
    log.info("topics   : %d (%d top-level)", len(topics), sum(t.parent is None for t in topics))
    log.info("without topic: %d questions", sum(not q.topics for q in qas))
    log.info("same session as previous: %d, follow-up hints: %d",
             sum(q.same_session_as_prev for q in qas), sum(q.maybe_depends_on_previous for q in qas))


if __name__ == "__main__":
    main()
