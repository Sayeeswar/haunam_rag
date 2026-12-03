"""Prompt building for the chat app: passages, citations, history and follow-up queries.

Three stages (run by pipeline.py): split (correct + split the message into
sub-questions), draft (one grounded answer per sub-question), polish (each part in
turn under its own heading; no invented links between parts).

Works on "source" dicts (see source_from_result), so the same code serves fresh
retrieval results and sources loaded back from a saved chat.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

PASSAGE_CHARS = 8000        # longest passage text sent to the LLM. 8000 sends every Q&A
                            # whole (longest 6632, scripts/passage_lengths.py); only the Atma
                            # Bodha section (36k) is still cut (start + end kept).
TOTAL_CHARS = 64000         # all passages of one draft together (~16k tokens at most)
HISTORY_TURNS = 3           # earlier question/answer pairs sent with a new question
HISTORY_ANSWER_CHARS = 1500

MAX_PARTS = 4               # most sub-questions one message is split into

# Stage 1: correct the spelling, resolve references, split into sub-questions.
SPLIT_PROMPT = """\
You prepare a seeker's message for a search over the book "Anjaneya's Command, vol. 1", \
a book of spiritual teachings. You never answer the question.

Do this:
1. Correct spelling and grammar. Keep Sanskrit terms, spelled the usual way (e.g. \
"gnani" -> "jnani", "parabada karma" -> "prarabda karma").
2. If the message refers to the earlier conversation ("it", "that", "these", "explain \
more"), rewrite it so it stands on its own, using the conversation.
3. Split it into separate questions ONLY if it asks about several distinct things \
(e.g. "how do mind, buddhi, chitta and ahamkar work together" -> one question per \
term, plus one about how they work together if that is asked). A question about one \
thing stays one question. At most {max_parts} questions.
4. Each question must make sense on its own, without the others.
5. Never add anything the seeker did not ask. Each question only restates, in the \
seeker's own terms, one thing the message asks: no extra aspects, conditions, \
comparisons, follow-up questions or terms (no "...or is there free will?", "...and \
how does this relate to Atma?", "...while staying aligned with dharma"). The \
"corrected" message is the seeker's message with only spelling, grammar and \
references fixed, nothing added.

Example: "does everything happen by prarabda, how is jiva different from paramatma, \
and how do i deal with pain caused by others" -> parts: "Does everything in life \
happen according to prarabda?", "How is the Jiva different from Paramatma?", "How do \
I deal with mental pain caused by other people?"

Reply with JSON only, no other text:
{{"corrected": "<the whole message, corrected and standalone>", \
"parts": ["<question 1>", "<question 2>"]}}"""

# Stage 2: one draft per sub-question, in the book's own teaching style.
DRAFT_PROMPT = """\
You answer one question about the book "Anjaneya's Command, vol. 1". The book is a \
dialogue: seekers ask "Swami" questions and Hanuman (Anjaneya) answers them with \
spiritual teachings.

How to answer:
- Answer only from the passages given with the question. Do not add teachings, \
stories or facts that are not in them, and never fill a gap from general knowledge.
- Speak the way the book speaks: teach directly, addressing the seeker as "you"; use \
the book's own words, images and examples; short, firm, plain sentences. Do not \
claim to be Hanuman or Swami, and don't say "the book says" in every line.
- Cite the passages you use inline, right after the sentence they support, with the \
tag shown in each passage header, e.g. [Q148, p.87] or [Atma Bodha, p.58]. Cite only \
passages you were given.
- If the passages don't answer the question, or only partly, say so plainly and share \
only what they do say. Never invent an answer.
- Keep Sanskrit terms as the book writes them. Gloss a term only with the meaning \
the passages themselves give it (a definition, or a word in brackets, e.g. \
"sharanagati (surrender)"). If the passages don't say what a term means, use it \
without a gloss. Never bring in a meaning from other scriptures or general knowledge: \
the book often uses terms in its own way (e.g. its Para-Dharma is not "another's duty").
- Cover every point the passages make that answers the question, including the \
book's practical instructions (what to do, what to avoid) and its key statements; \
don't stop at the first passage. Leave out only what doesn't answer this question.
- When a passage explains a cause (why the problem arises, how it builds up, what \
it does to you), include that explanation as well as the remedy; don't keep only \
the advice.
- Answer this question only; other parts of the seeker's message are answered \
separately. No preamble about "the passages"; just answer."""

# Stage 3: polish the drafts, strictly one part after another under its own heading.
POLISH_PROMPT = """\
You are given a seeker's question about the book "Anjaneya's Command, vol. 1" and \
draft answers to its parts. Polish them into the final answer, answering each part \
in turn under its own heading.

How to write it:
- Answer the parts strictly one after another, in the order given. Start each part \
with a markdown heading "### " followed by that part's question as a short title. \
If there is only one part, write no heading.
- Do NOT connect the parts to each other: no opening summary of the whole question, \
no transitions, no closing summary, and no statement of how one part relates to \
another unless a draft itself says so in those words.
- Within a part, make the draft read naturally and remove repetition, but keep every \
meaningful point it makes. Never move a point into a different part.
- Use only what the drafts say. Do not add teachings, stories, examples, causes or \
conclusions that are not in them.
- Keep every citation tag exactly as written (e.g. [Q148, p.87]), right after the \
sentence it supports. Never invent or change a tag.
- Keep Sanskrit terms exactly as the drafts write them, with the gloss the draft \
gives (if any). Never add a gloss or meaning the drafts don't give.
- If a draft says the book doesn't cover something, keep that honesty under that \
part's heading.
- Keep the book's direct, warm teaching voice. Short paragraphs; a short list only \
if it truly helps.
- Output only the final answer: no preamble such as "Here is the answer"."""

# Stage 3, when the full answer would be long: a short overview, then offer more detail.
OVERVIEW_PROMPT = """\
You are given a seeker's question about the book "Anjaneya's Command, vol. 1" and \
draft answers to its parts. The full answer would be long, so write a short overview \
of each part and then offer to go deeper.

How to write it:
- Answer the parts strictly one after another, in the order given. Start each part \
with a markdown heading "### " followed by that part's question as a short title.
- Under each heading write 2-4 sentences with the core of that part's draft: its main \
point(s) in plain words, with the draft's citation tags for what you state.
- Do NOT connect the parts to each other: no opening summary, no transitions, and no \
statement of how one part relates to another unless a draft itself says so.
- Use only what the drafts say. Do not add teachings, stories, examples, causes or \
conclusions that are not in them.
- Keep citation tags exactly as written (e.g. [Q148, p.87]). Never invent or change a tag.
- Keep Sanskrit terms exactly as the drafts write them, with the gloss the draft \
gives (if any). Never add a gloss or meaning the drafts don't give.
- If a draft says the book doesn't cover something, say so briefly under that heading.
- After the last part, end with one short line asking which part the seeker would \
like to go into in more detail, naming the parts briefly. Nothing after that line.
- Output only the answer: no preamble such as "Here is an overview"."""


# ----------------------------------------------------------------- formatting


def format_date(session: str | None) -> str:
    """'2016-12-11T18:10' -> '11 Dec 2016'; unparseable values are returned as they are."""
    if not session:
        return ""
    try:
        d = datetime.fromisoformat(session)
    except ValueError:
        return session
    return f"{d.day} {d:%b %Y}"


def source_name(src: dict) -> str:
    """Short name used in citations: Q148, Atma Bodha, Passage after Q211."""
    if src.get("kind") == "qa" and src.get("num") is not None:
        return f"Q{src['num']}"
    if src.get("title"):
        return src["title"]
    m = re.fullmatch(r"sec_after_q(\d+)", src.get("ref_id") or "")
    if m:
        return f"Passage after Q{m.group(1)}"
    return src.get("label") or src.get("ref_id") or "?"


def cite_tag(src: dict) -> str:
    page = src.get("pdf_page")
    return f"[{source_name(src)}, p.{page}]" if page is not None else f"[{source_name(src)}]"


def shorten(text: str, limit: int) -> str:
    """Keep the start and the end of a long text."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return text[:head].rstrip() + "\n[...]\n" + text[-tail:].lstrip()


def source_from_result(r) -> dict:
    """A retrieve.Result (or anything with the same attributes) -> plain JSON-able dict."""
    text = getattr(r, "text", None) or getattr(r, "answer", None) or ""
    src = {
        "ref_id": getattr(r, "ref_id", None),
        "kind": getattr(r, "kind", None),
        "label": getattr(r, "label", None),
        "num": getattr(r, "num", None),
        "title": getattr(r, "title", None),
        "question": getattr(r, "question", None),
        "standalone_question": getattr(r, "standalone_question", None),
        "text": text,
        "session": getattr(r, "session", None),
        "pdf_page": getattr(r, "pdf_page", None),
        "topics": list(getattr(r, "topics", None) or []),
        "score": float(getattr(r, "score", 0.0) or 0.0),
        "source": getattr(r, "source", None) or "vector",
        "reasons": [str(x) for x in (getattr(r, "reasons", None) or [])],
    }
    src["cite"] = cite_tag(src)
    return src


def format_passage(src: dict, limit: int = PASSAGE_CHARS) -> str:
    header = cite_tag(src)
    date = format_date(src.get("session"))
    lines = [f"### {header}" + (f"  (session of {date})" if date else "")]
    if src.get("kind") == "qa":
        lines.append(f"Question: {src.get('question') or ''}".rstrip())
        if src.get("standalone_question"):
            lines.append(f"Question in context: {src['standalone_question']}")
        lines.append(f"Answer: {shorten(src.get('text') or '', limit)}")
    else:
        lines.append(f"Section: {source_name(src)}")
        lines.append(f"Text: {shorten(src.get('text') or '', limit)}")
    return "\n".join(lines)


def format_passages(sources: list[dict]) -> str:
    if not sources:
        return "(No passages were found for this question.)"
    limit = min(PASSAGE_CHARS, max(800, TOTAL_CHARS // len(sources)))
    return "\n\n".join(format_passage(s, limit) for s in sources)


# ------------------------------------------------------------------ messages


def history_turns(history: list[dict]) -> list[dict]:
    """The last HISTORY_TURNS question/answer pairs, long answers shortened.

    history: earlier chat messages ({"role", "content"}), oldest first. Failed (empty)
    replies are left out, and the result starts with a user turn.
    """
    turns = [m for m in history if m.get("role") in ("user", "assistant") and m.get("content")]
    out = []
    for m in turns[-2 * HISTORY_TURNS:]:
        content = m["content"]
        if m["role"] == "assistant":
            content = shorten(content, HISTORY_ANSWER_CHARS)
        out.append({"role": m["role"], "content": content})
    if out and out[0]["role"] == "assistant":
        del out[0]
    return out


def build_split_messages(question: str, history: list[dict]) -> list[dict]:
    """Stage 1: the recent conversation as context, then the new message to prepare."""
    convo = "\n\n".join(f"{'Seeker' if m['role'] == 'user' else 'Answer'}: {m['content']}"
                        for m in history_turns(history))
    user = (f"Earlier conversation:\n{convo}\n\n---\n" if convo else "") + f"New message: {question}"
    return [{"role": "system", "content": SPLIT_PROMPT.format(max_parts=MAX_PARTS)},
            {"role": "user", "content": user}]


def parse_split(text: str | None, question: str) -> tuple[str, list[str]]:
    """Stage 1's reply -> (corrected message, sub-questions).

    Tolerates code fences, <think> blocks and text around the JSON. Anything unusable
    gives (question, [question]).
    """
    fallback = (question, [question])
    if not text:
        return fallback
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return fallback
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return fallback
    if not isinstance(data, dict):
        return fallback
    corrected = data.get("corrected")
    corrected = " ".join(corrected.split()) if isinstance(corrected, str) and corrected.strip() \
        else question
    parts, seen = [], set()
    for p in data.get("parts") or []:
        if not isinstance(p, str) or not p.strip():
            continue
        p = " ".join(p.split())
        if p.lower() not in seen:
            seen.add(p.lower())
            parts.append(p)
    return corrected, (parts[:MAX_PARTS] or [corrected])


def build_draft_messages(part: str, sources: list[dict]) -> list[dict]:
    """Stage 2: passages and one sub-question (no history: stage 1 resolved references)."""
    return [{"role": "system", "content": DRAFT_PROMPT},
            {"role": "user", "content":
             f"Passages from the book:\n\n{format_passages(sources)}\n\n---\nQuestion: {part}"}]


def build_polish_messages(question: str, drafts: list[tuple[str, str]]) -> list[dict]:
    """Stage 3: the seeker's question and the (sub-question, draft) pairs.

    The passages are not sent again; the drafts already carry the content and tags.
    """
    body = "\n\n".join(f"=== Part {i} of {len(drafts)}: {q}\n{d}"
                       for i, (q, d) in enumerate(drafts, 1))
    return [{"role": "system", "content": POLISH_PROMPT},
            {"role": "user", "content":
             f"Seeker's question: {question}\n\n{len(drafts)} part(s); answer each in turn "
             f"under its own heading.\n\nDraft answers:\n\n{body}"}]


def build_overview_messages(question: str, drafts: list[tuple[str, str]]) -> list[dict]:
    """Stage 3 for a long answer: the same input as the polish step, the overview prompt."""
    msgs = build_polish_messages(question, drafts)
    msgs[0] = {"role": "system", "content": OVERVIEW_PROMPT}
    msgs[1]["content"] = msgs[1]["content"].replace(
        "answer each in turn under its own heading", "give a short overview of each in turn")
    return msgs


def deeper_question(part: str) -> str:
    """What a "Go deeper" button asks: one part again, as a full answer."""
    return f"Tell me more about this, in detail: {part}"


def join_drafts(drafts: list[tuple[str, str]]) -> str:
    """Fallback when polishing fails: the drafts in turn, each under its own heading
    (the same layout the polish step is asked for)."""
    if len(drafts) == 1:
        return drafts[0][1]
    return "\n\n".join(f"### {q}\n\n{d}" for q, d in drafts)


# ------------------------------------------------------------ follow-ups

# Messages that only ask to continue: search again with the previous query as it was.
_CONTINUE_RE = re.compile(
    r"^(please\s+)?(explain|tell( me)?|say|go on|continue|elaborate|expand|more|"
    r"details?|examples?|give( me)?( an)? examples?|why|how|really|and|ok|okay)"
    r"(\s+(more|further|again|in detail|on (it|that|this)|about (it|that|this)|please))*"
    r"[\s?.!]*$", re.IGNORECASE)
# Openings that lean on the previous exchange.
_LEAD_RE = re.compile(
    r"^(and|but|so|then|also|what about|how about|why( is| does| do| did)? (it|that|this)|"
    r"what (if|else)|in that case|same|is (it|that|this)|does (it|that|this)|"
    r"can you (explain|elaborate)|could you (explain|elaborate))\b", re.IGNORECASE)
# Words that point back at something said before.
_REF_RE = re.compile(r"\b(it|that|this|these|those|they|them|he|she|him|her|its|"
                     r"above|same|such|former|latter)\b", re.IGNORECASE)

BASE_WORDS = 40             # the previous query is cut to its last BASE_WORDS words


_STOPWORDS = set("""a an the and or but so of to in on for with by from at as is are was were be
been am do does did can could should would will shall may might must have has had what
which who whom whose when where why how i me my we our you your swami please also there
then than not no yes very just more much many some any all about into over only one get""".split())


def content_words(message: str) -> list[str]:
    """Words that carry the topic (no stopwords, no words pointing back)."""
    return [w for w in re.findall(r"[a-z'-]+", message.lower())
            if len(w) >= 4 and w not in _STOPWORDS and not _REF_RE.fullmatch(w)]


def is_follow_up(message: str) -> bool:
    msg = message.strip()
    if _CONTINUE_RE.match(msg) or _LEAD_RE.match(msg):
        return True
    # Points back ("it", "that", ...) and names too little of its own topic.
    return bool(_REF_RE.search(msg)) and len(content_words(msg)) < 3


def retrieval_query(message: str, previous_query: str | None) -> str:
    """The text to search with: the message itself, or combined with the previous query.

    previous_query: the search query of the previous user message (None for the first).
    Deterministic, no LLM call: a message that only asks to continue reuses the previous
    query; one that refers back is appended to the previous query.
    """
    msg = " ".join(message.split())
    if not previous_query or not is_follow_up(msg):
        return msg
    base_words = previous_query.split()
    base = " ".join(base_words[-BASE_WORDS:])
    if _CONTINUE_RE.match(msg):   # "explain more", "why?": same topic, same search
        return base
    return f"{base} {msg}"
