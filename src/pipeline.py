"""Three-stage answering, without any UI (app.py shows the progress).

All three steps use only the selected model (no fallback to other models).

1. split:  the model corrects the message, resolves references to the earlier
           conversation and splits it into 1..MAX_PARTS standalone sub-questions.
2. draft:  each sub-question gets its own search and its own grounded draft, written
           in the book's voice. Several parts: one worker process per part
           (run_parts_in_processes, workers.py), all at the same time. One part, or no
           worker pool: in the app's own process (retrieve_parts + draft_parts).
   Long answers (use_overview): a short overview of each part instead, ending with an
   offer to go deeper; app.py adds a "Go deeper" button per part.
3. polish: the model polishes the drafts, each part in turn under its own heading,
           without linking the parts (app.py streams it, using
           prompting.build_polish_messages).

Every stage degrades instead of failing: no split -> the rule-based follow-up query
as the only part; a failed draft -> that part is reported and skipped; no polish ->
the drafts are shown joined (prompting.join_drafts).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

import llm
import prompting

MIN_PART_K = 6                                  # passages per sub-question, at least
                                                 # (4 cut Q16, Q15's follow-up, from a 3-part answer)
# Long answers: with 2+ parts whose drafts together exceed this, the answer is a short
# overview per part plus an offer to go deeper (prompting.OVERVIEW_PROMPT), unless the
# seeker asked for detail.
LONG_ANSWER_CHARS = 5000
DETAIL_RE = re.compile(r"\b(in detail|detailed|in depth|in-depth|fully|full answer|"
                       r"elaborate|elaborately|completely|step by step|everything about)\b",
                       re.IGNORECASE)

# Split: deterministic for chat models; little reasoning needed for GPT-5.
SPLIT_PARAMS = {"temperature": 0.0, "max_tokens": 1024, "reasoning_effort": "minimal"}


@dataclass
class Split:
    corrected: str
    parts: list[str]
    model: str | None = None          # None: the split call failed, fallback used
    errors: list[str] = field(default_factory=list)


@dataclass
class Part:
    question: str
    sources: list[dict] = field(default_factory=list)
    draft: str | None = None
    model: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        """What the chat stores for this part (sources by ref_id; the full ones are
        kept once, on the reply)."""
        return {"question": self.question, "refs": [s.get("ref_id") for s in self.sources],
                "draft": self.draft, "model": self.model, "error": self.error}


# ------------------------------------------------------------------ stage 1


def split_question(question: str, history: list[dict], candidates: list,
                   fallback_query: str | None = None) -> Split:
    """Correct + split. On failure: one part, the rule-based follow-up query."""
    info = llm.StreamInfo()
    fallback = fallback_query or question
    if not candidates:
        return Split(question, [fallback], None, ["no model available"])
    try:
        text = llm.complete_chat(prompting.build_split_messages(question, history),
                                 candidates, info=info, params=SPLIT_PARAMS)
    except llm.AllModelsFailed as err:
        return Split(question, [fallback], None, err.errors)
    corrected, parts = prompting.parse_split(text, question)
    if parts == [question] and corrected == question:   # reply was unusable
        return Split(question, [fallback], info.used, info.errors + ["split reply not usable"])
    return Split(corrected, parts, info.used, info.errors)


# ------------------------------------------------------------------ stage 2


def part_k(k: int, n_parts: int) -> int:
    """Passages per sub-question: the total k shared out, never fewer than MIN_PART_K."""
    if n_parts <= 1:
        return k
    return max(MIN_PART_K, math.ceil(k / n_parts) + 1)


def retrieve_parts(search: Callable[[str, int], list], questions: list[str], k: int) -> list[Part]:
    """One search per sub-question. search(query, k) -> retrieve.Result list."""
    kk = part_k(k, len(questions))
    return [Part(q, [prompting.source_from_result(r) for r in search(q, kk)]) for q in questions]


def draft_one(part: Part, candidates: list) -> None:
    """Fill part.draft / part.model, or part.error."""
    info = llm.StreamInfo()
    try:
        part.draft = llm.complete_chat(prompting.build_draft_messages(part.question, part.sources),
                                       candidates, info=info)
        part.model = info.used
        if not part.draft.strip():
            part.draft, part.error = None, "empty draft"
    except llm.AllModelsFailed as err:
        part.error = "; ".join(err.errors) or "no model answered"


def check_drafted(parts: list[Part]) -> None:
    """Raises AllModelsFailed if no part got a draft."""
    if not any(p.draft for p in parts):
        raise llm.AllModelsFailed([f"{p.question}: {p.error}" for p in parts])


def draft_parts(parts: list[Part], candidates: list) -> None:
    """Draft the parts here, in this process, one after another (one-part questions,
    or when there is no worker pool). Raises AllModelsFailed if no part got a draft."""
    for p in parts:
        draft_one(p, candidates)
    check_drafted(parts)


def run_parts_in_processes(pool, questions: list[str], k: int, search_options: dict,
                           candidates: list) -> list[Part]:
    """Several parts at once: each part's search + draft in its own worker process
    (workers.run_part). Parts come back in question order; a part whose process failed
    is reported in part.error, not raised (check_drafted() tells if any part worked)."""
    import workers
    kk = part_k(k, len(questions))
    futures = [pool.submit(workers.run_part, q, kk, search_options, candidates) for q in questions]
    parts = []
    for q, f in zip(questions, futures):
        try:
            parts.append(f.result())
        except Exception as err:   # noqa: BLE001  (a crashed worker, BrokenProcessPool, ...)
            parts.append(Part(q, error=f"worker process failed: {type(err).__name__}: {err}"))
    return parts


# ------------------------------------------------------------------ stage 3 + results


def wants_detail(message: str) -> bool:
    """The seeker asked for a full answer ("in detail", "explain fully", ...)."""
    return bool(DETAIL_RE.search(message))


def use_overview(message: str, drafts: list[tuple[str, str]]) -> bool:
    """Overview first: 2+ parts, long drafts, and no request for detail."""
    return (len(drafts) >= 2 and sum(len(d) for _, d in drafts) > LONG_ANSWER_CHARS
            and not wants_detail(message))


def drafted(parts: list[Part]) -> list[tuple[str, str]]:
    """(sub-question, draft) pairs of the parts that got a draft, for the polish step."""
    return [(p.question, p.draft) for p in parts if p.draft]


def merge_sources(parts: list[Part]) -> list[dict]:
    """All parts' sources, each once (best score kept), labelled with its sub-questions
    when there is more than one part. Sorted by score."""
    merged: dict[str, dict] = {}
    for p in parts:
        for s in p.sources:
            ref = s.get("ref_id")
            have = merged.get(ref)
            if have is None:
                have = merged[ref] = dict(s, found_for=[])
            elif s.get("score", 0) > have.get("score", 0):
                have.update({k: v for k, v in s.items() if k != "found_for"})
            if len(parts) > 1 and p.question not in have["found_for"]:
                have["found_for"].append(p.question)
    return sorted(merged.values(), key=lambda s: -s.get("score", 0))


def models_caption(split: Split, parts: list[Part], polished_by: str | None) -> str:
    draft_models = sorted({p.model for p in parts if p.model})
    bits = [f"split: {split.model or 'skipped'}",
            f"drafts: {', '.join(draft_models) or '-'}",
            f"polished by {polished_by}" if polished_by else "not polished"]
    return " · ".join(bits)
