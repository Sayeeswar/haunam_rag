# Current Tasks

Status of the ingestion step (`src/ingest.py`) and the work planned next.

## Answer-quality fixes (2026-12-03)

From checking the prarabda / Jiva–Paramatma / "pain caused by others" answer (`scripts/diag_links.py`, `scripts/diag_passage.py`).

- [x] **Task 1 — Draft prompt** (`DRAFT_PROMPT` in `src/prompting.py` only):
  - gloss a Sanskrit term only with the meaning the passages give; otherwise no gloss; never a meaning from other scriptures (it glossed Para-Dharma as "others' duty", the Gita meaning; Q370's own definition is "forgetting oneself completely")
  - when a passage explains a cause (why it arises, how it builds up), include it with the remedy (Q476's "you became your own enemy" was dropped)
- [x] **Task 2 — Split adds no new questions** (`SPLIT_PROMPT`): parts may only restate what the message asks; no added aspects ("…and how does this relate to Atma and Brahman?", "…while staying aligned with dharma and the path of surrender?"). The added "dharma" pulled in Q416 and Q370 and made the reranker score that part ≈0. Done: new rule 5 (never add aspects, conditions, comparisons, follow-ups or terms; "corrected" = spelling, grammar and references only), a worked example using this very question, and the topic list "(mind, buddhi, karma, sadhana, surrender, Atma…)" removed from the opening, since it invited additions like "the path of surrender".
- [x] **Task 3 — Longer passages** (`src/prompting.py`): Q370 (5,783 chars) was cut in the middle and lost the definition of Para-Dharma. Done: `PASSAGE_CHARS` 3500 → 8000, `TOTAL_CHARS` 26000 → 64000; every Q&A now reaches the LLM whole (45 were cut before; `scripts/passage_lengths.py`). Out of scope for now: the Atma Bodha section (36k chars) is still cut to start + end; trimming it around the matched chunks instead would help when its middle matches.
- [x] **Task 4 — More passages per part**: k=8 over 3 parts gave 4 each, and Q16 (Q15's follow-up, found via the graph and the query-concept run) was cut. Done: `MIN_PART_K` 3 → 6 (`src/pipeline.py`), and `Retriever._keep_top_context` (`src/retrieve.py`, `KEEP_TOP_CONTEXT = 2`): the best hit's premise (depends_on) and direct follow-up are never cut from the top k; they replace the lowest unrelated results (reason "kept: same exchange as the best match …"). Tests in `scripts/test_retrieve.py` (also fixed the BM25/rerank tests, which first ran once `rank_bm25` was installed: their stand-in vector was unrelated to the query).
- [ ] **Task 5 — Polish prompt glosses** (`POLISH_PROMPT`): it still says "Keep Sanskrit terms as written, with their short gloss the first time", so the polish step could add an outside gloss after the draft left one out. Same rule as Task 1.
- [x] **Task 7 — Overview first for long answers (option A)**: done with these choices: overview when there are ≥ 2 drafted parts and their drafts total > `LONG_ANSWER_CHARS` = 5000 (`src/pipeline.py`), never for one part, and not when the message asks for detail (`DETAIL_RE`: "in detail", "fully", "elaborate", …). `OVERVIEW_PROMPT` + `build_overview_messages` (`src/prompting.py`): `###` heading per part, 2–4 sentences, citations, no links between parts, no added glosses, ends by asking which part to go deeper into. `render_deeper` (`src/app.py`): one button per part under the latest answer only; it asks "Tell me more about this, in detail: <part>" (so the follow-up gets the full answer). Drafts are not reused (the follow-up searches again). Original plan: when the drafts are long (e.g. > ~4,000 chars in total, or ≥ 3 parts), the polish step writes an overview instead: each part keeps its `###` heading with 2–4 sentences and its main citations, and the answer ends by asking which part to go deeper into. Under the answer, "Go deeper: <part>" buttons send that follow-up (same mechanism as the example buttons). Pieces: length check in `pipeline.py`; `OVERVIEW_PROMPT` next to `POLISH_PROMPT`; buttons in `app.py`; follow-ups already resolve via the split step (optional: reuse the saved part draft instead of re-searching); tests. To decide: threshold; reuse drafts or not; skip the overview when the seeker asks for detail ("in detail", "explain fully").
- [x] **Processes for multi-part questions** (user request, 2026-12-03): a question split into 2+ parts runs each part's search + draft in its own worker process (`src/workers.py`, `pipeline.run_parts_in_processes`); a one-part question stays in the app's process (`retrieve_parts` + `draft_parts`, now sequential; the thread pool is gone). The pool starts once (`app.get_pool`, `st.cache_resource`), and every worker loads its own Retriever + models at start-up. Resources (`plan_workers`): one core left for the app, `(cores-1)//workers` torch/OMP threads per worker; workers capped by RAM (≤ 60 % of RAM, ~2.5 GB per worker plus the app), max 4. This machine (12 cores, 23.6 GB): 4 workers × 2 threads, about 12.5 GB with the app. Falls back to the app's process if the pool can't start. Tests: `scripts/test_workers.py` (real processes, offline), `test_app_parts.py`, `smoke_app.py`.
- [ ] **Task 6 — Glossary** (optional; parked). **Finding:** the book uses Para-Dharma in two different senses: Q370 "forgetting oneself completely, running after the outer world", and Q313 ("What does Para Dharma mean?") "sharing the essence of one's experience in a responsible way" (spiritual seva to society, after Swadharma). One gloss per term would be wrong for one of them; a glossary would need meanings per passage (with the Q number), or none. Original plan: add Swa-Dharma, Para-Dharma, Chitta, Prarabda with the book's own glosses to `data/concepts.json`; pass the entries for the terms in a draft's passages to the draft prompt; check the glosses against `scripts/harvest_glosses.py`.

## Done

- [x] Parse the book into 490 numbered Q&A records (Q1–Q491; the book has no Q263) → `data/processed/qa.jsonl`
- [x] Parse the book's topic index (30 topics + sub-topics) → `data/processed/topics.json`
- [x] Parse non-Q&A sections (Atma Bodha with its `Q:`/`A:` turns, Hanuman–Amma conversation, Swami's Message, Important things, untitled passages) → `data/processed/sections.jsonl`
- [x] Cleaning functions, bundled by `clean_pages()`:
  - [x] `remove_running_header()`
  - [x] `remove_page_number()`
  - [x] `remove_publisher_details()` (page 2)
  - [x] `remove_mantra_page()` (page 3)
  - [x] `remove_preface()` (pages 6–8)
  - [x] `remove_verse_messages()` + `find_verse_runs()`: font-based (Task 1). Removes 144 verses / 1382 lines, 0 unmatched.
- [x] Glued date lines fixed (Task 2)

## Task 1 — Remove verse messages (only verse messages) — DONE

**Result (differs from the plan below):**
- Verse fonts: `HelveticaNeue-BoldItalic` **and** `Helvetica-BoldOblique` (the book switches to Helvetica from ~p274), size 12.
- Rule: every run of ≥2 verse-font lines is a verse, except the `VERSE_KEEP` list (p121 shloka, p193 Sun prayer). The "≥3 lines" rule was dropped: p88 has a real 2-line verse.
- A size-13 line directly after a verse is part of it (p140 "Anjaneya inviting to kingdom of Atma !"). The p137 note (size 13, after a date) is kept.
- p116 "Doubts associated with good sadhana…" is **removed** as a verse (centred, at the end of Q295's answer, before the date). To keep it, add it to `VERSE_KEEP`.
- All "Keep" items below verified present in the output.
- **Out of scope / known gap:** q424's closing verse (p236) is set in HelveticaNeue-Bold (not italic), so it is not removed. There may be others like it.
- Helper scripts: `scripts/verse_runs.py` (font survey), `scripts/font_lines.py`.

**Finding:** in the PDF, verse messages are set in a distinct font, **HelveticaNeue-BoldItalic, size 12, centred**. Body text is HelveticaNeue, and questions and dates are HelveticaNeue-Bold. The font identifies verses far more reliably than text patterns. The text-based version missed about 70 verses.

**Scope: remove the verse messages and nothing else.** Some other text uses the same font family and must be **kept**:

| Keep | Where | How to tell it apart |
|---|---|---|
| Heading "\* One without doubts is a sadhak \*" | p113 | single line |
| Heading "Sadhana" | p206 | size 16, not 12 |
| Sanskrit shloka "Drushaa draghee yasyaa …" (4 lines) | p121 | quoted shloka, not a verse message |
| Sun prayer "pacifier of all suffering … obeisance to you O Sun!" (2 lines) | p193 | introduced by "we praise him as follows:"; 2 lines |
| Sanskrit lines "Tadapya-nugrah-deva … Naanyatha" | p286 | size 14, not 12 |
| Note "Today for the first time after Swami left his body …" (2 lines) | p137 | 2 lines |

**Plan**
1. Use `pdfplumber` (already installed in `.venv`) **only to find verse lines**. Collect lines whose main font is `HelveticaNeue-BoldItalic` **at size 12**.
2. Group consecutive verse-font lines into runs, joining a run that continues onto the next page (e.g. p96 → p97, p226 → p227).
3. A run counts as a verse message if it has **at least 3 lines**. That keeps the single-line headings and the 2-line prayer and note.
4. Explicitly keep the Sanskrit shloka on p121. It is 4 lines long, so the 3-line rule alone would remove it. I'll add a small "keep" list for quoted shlokas instead of guessing.
5. Remove the matching lines from the existing `pypdf` text, keeping the rest of the pipeline unchanged. Log any verse line that can't be matched.
6. Write every removed verse to `data/processed/removed_verses.txt` for review.

**Open question for you:** p116 "Doubts associated with good sadhana / without letting go even one, directly Anjaneya explaining with great / patience, in this ongoing life,." is 3 lines. It looks like a heading followed by a short verse fragment. Remove it as a verse, or keep it?

## Task 2 — Fix glued date lines — DONE

`DATE_RE` now allows the time glued to the year. All 233 date lines parse (`scripts/check_dates.py`). Effect: 18 glued dates fixed, 29 questions got the correct session, 18 answers lost a trailing date string, and a new section "Sixteen Skills" is split out of Q441's answer.

Some session dates are extracted without a space, e.g. `06-03-20189:45 AM`, which means `06-03-2018 9:45 AM`. The date pattern misses these, so:
- those questions get the wrong session (the previous one), and
- verse/section boundaries next to them are missed.

Fix: let the date pattern accept a time glued straight onto the year.

## Task 3 — Re-run and verify

- [x] Re-run `python src/ingest.py`
- [x] Still 490 questions, all index references found
- [~] `scripts/leftover_verses.py`: remaining hits are answer prose, except q424 (see Task 1 known gap)
- [x] Keep items verified present in output (full manual review of `removed_verses.txt` still open)
- [x] Check the sessions on the questions that had glued dates

## Next steps after ingestion

- [~] `src/context.py`: written. Uses OpenRouter (OpenAI-compatible) to check the 271 same-session questions, and rewrites the dependent ones as standalone → `data/processed/qa_context.jsonl` (cached in `context_cache.json`). Sends batches of up to 6 questions per call, one session at a time (121 calls in total instead of 271). OpenRouter and NVIDIA run in parallel from a shared queue, each with its own model fallback list. A provider that hits its limit hands its batch back to the other. Keys: `OPENROUTER_API_KEY`, `NVDIA_BUILD_API_KEY` (or `NVIDIA_API_KEY`). **Status:** 269/271 checked (165 by OpenAI gpt-4o-mini, 53 by NVIDIA nemotron-3-ultra, 51 by OpenRouter nemotron-3-ultra:free). 124 rewrites kept; 29 "rewrites" that only dropped "Swami"/punctuation now count as standalone (applied when the output is written). gpt-4o-mini over-flags and some of its rewrites add things not in the book (e.g. q419, q456). We decided to keep its results; see the `embed.py` note. To do: one batch (q396–q397) failed on every model; re-run once to finish it. Review: `scripts/review_context.py`, progress: `scripts/context_progress.py`.
- [ ] Check that `faiss-cpu` and `torch` support Python 3.15; if not, decide on an older Python for `.venv`
- [x] `src/embed.py`: index built; test query "how to control the mind" → Q148, Q355, Q85, Q461, Q480 (all relevant). BGE (`BAAI/bge-base-en-v1.5`) → FAISS `IndexFlatIP` in `data/index/` (`faiss.index`, `chunks.jsonl`, `meta.json`). 845 chunks (≈250 words, sentence boundaries, 1-sentence overlap). `--dry-run` checked; to do: build the index and try `--query`. Input `qa_context.jsonl`. **Embed the original question together with `standalone_question` (when there is one), plus the answer**, never the rewrite alone, so an occasional bad rewrite can't hide the book's wording. The app always displays the original question.
- [x] `src/extract.py` + `src/graph.py`: curated concept list `data/concepts.json` (130 concepts, 665 aliases, from `scripts/harvest_glosses.py`) → `data/processed/mentions.jsonl` → `data/graph/graph.graphml` (672 nodes: 490 questions, 130 concepts, 44 topics, 8 sections; edges: mentions, in_topic, next, depends_on, subtopic_of, follows). Concepts carry an `idf` weight. Check with `python src/graph.py --show q148`. To improve the concepts: edit `concepts.json`, re-run both.
- [x] `src/retrieve.py`: combined graph + vector search. (Tuned on the real query "how to control the mind": `AGREEMENT_BONUS` 0.05 → 0.02, so the graph adds context such as Q147 without pushing the best match Q148 down.) FAISS top 4k chunks are merged per Q&A/section (best chunk score). The top 5 hits are expanded one hop in the graph (depends_on, next/prev, section↔question, shared rare concepts with idf ≥ 2 weighted by focus, same index topic). A neighbour scores parent × relation factor (0.95 depends_on … 0.75 topic). A doc found both ways scores max(vector, graph) + 0.05 × graph. Each result carries `reasons`/`links`. **Query concepts** (added 2026-12-03): when the query names 2+ concepts from `concepts.json`, the questions *asking about* them are added (`rel: query_concept`): first the run of adjacent questions covering the most named concepts (score = top seed × 0.98), then the closest question for any concept left (× 0.92). Fixes "How do the mind, buddhi, chitta and ahamkar work together…", where vector search missed Q241–Q244 and the LLM said chitta was undefined. **Hybrid + rerank** (added 2026-12-03): BM25 keyword search (`src/bm25.py`, `rank_bm25.BM25Okapi`, chunks indexed in memory at start-up; a BM25-only doc starts from its cosine, every BM25 hit gets +0.05 × relative BM25), then a cross-encoder rerank (`FlagEmbedding.FlagReranker`, `BAAI/bge-reranker-base`) of the top max(24, 2k): final = 0.7 × rerank + 0.3 × first stage. Reranking switches itself off (logged) if the model can't load. Sidebar toggles: graph / BM25 / rerank. CLI: `--no-bm25`, `--no-rerank`. To do: install `rank-bm25` + `FlagEmbedding`, download the reranker, check the latency per sub-question on CPU. API: `Retriever(model).retrieve(query, k)` → `list[Result]`. CLI: `python src/retrieve.py --query "..." -k 8 [--no-graph]`; offline: `--like q148`. Test: `scripts/test_retrieve.py` (stored vectors, no model): passes.
- [x] `src/app.py`: ChatGPT-style Streamlit chat. Run: `.venv/Scripts/python.exe -m streamlit run src/app.py`. Helpers: `src/llm.py` (providers, streaming, `<think>` stripping; **since 2026-12-03 OpenAI GPT-5 for every step** (split, drafts, polish): `DEFAULT_ORDER` is GPT-5 only, needs `OPENAI_API_KEY`; `adapt_params()` gives reasoning models `max_completion_tokens` ≥ 8000 and `reasoning_effort` (low; split: minimal) and no temperature; if streaming is refused (unverified org) the reply is fetched in one piece. NVIDIA/OpenRouter providers are still defined but unused; `context.py` still has its own providers), `src/prompting.py` (split/draft/polish prompts, passages with `[Q148, p.87]` tags, last 3 turns, deterministic follow-up queries as fallback), `src/pipeline.py` (**three stages, since 2026-12-03**: (1) a free model corrects the message, resolves references to the last 3 turns and splits it into ≤4 standalone sub-questions (JSON); (2) one search per sub-question (k shared out, min 3) and one grounded draft each in the book's voice (no Hanuman persona), drafted in parallel on a thread pool with the sidebar model; (3) a free model polishes the drafts, streamed: strictly each part in turn under its own `###` heading, with no opening/closing summary or links between parts (they invented claims such as "only the Guru can uproot vasanas"); drafts must cover every relevant point (no "be concise"). Fallbacks: split fails → rule-based query as one part; a draft fails → that part skipped; polish fails → drafts shown joined. Replies store `parts` (question, refs, draft, model, error); sources show which sub-question they were found for), `src/chat_store.py` (one JSON per chat in `data/chats/`). Sidebar: new chat, saved chats (open/delete), model, k, "Use knowledge graph". Each answer has a "Sources" expander (page, date, question, why included, text). Tests: `scripts/test_app_parts.py` (67 checks, offline) and `scripts/smoke_app.py` (headless AppTest with fake retriever/LLM): pass. To do: try it with the real index and API keys.
- [x] Project files: `.gitignore`, `.env.example`, `requirements.txt` now has `pdfplumber`
