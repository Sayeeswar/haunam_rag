"""Offline tests for the chat app's parts (no API calls, no model, no Streamlit server).

Run:  .venv/Scripts/python.exe scripts/test_app_parts.py
Covers prompting.py (passages, citations, history, follow-up queries), llm.py
(<think> stripping, streaming filter, candidate order, fallback with fake clients)
and chat_store.py (save / load / list / delete in a temporary folder).
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chat_store  # noqa: E402
import llm  # noqa: E402
import prompting  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, what: str) -> None:
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        FAILS.append(what)


# --------------------------------------------------------------- prompting


def fake_result(**kw):
    base = dict(ref_id="q148", kind="qa", label="Q148", num=148, title=None,
                question="Swami, how to control the mind?",
                standalone_question=None, text="Control the mind by sadhana. " * 5,
                session="2016-12-11T18:10", pdf_page=87, topics=["Mind"], score=0.71,
                source="vector", reasons=[], matched_chunks=[])
    base.update(kw)
    return SimpleNamespace(**base)


def test_prompting() -> None:
    q = prompting.source_from_result(fake_result())
    check(q["cite"] == "[Q148, p.87]", "qa citation tag")
    check(prompting.format_date("2016-12-11T18:10") == "11 Dec 2016", "date with time")
    check(prompting.format_date("2017-01-05") == "5 Jan 2017", "date only")
    check(prompting.format_date("garbage") == "garbage", "unparseable date kept")
    check(prompting.format_date(None) == "", "no date")

    sec = prompting.source_from_result(fake_result(
        ref_id="sec_atma_bodha", kind="section", label="Atma Bodha", num=None,
        title="Atma Bodha", question=None, pdf_page=58, session="2016-03-08T18:10"))
    check(sec["cite"] == "[Atma Bodha, p.58]", "section citation tag")
    untitled = prompting.source_from_result(fake_result(
        ref_id="sec_after_q211", kind="section", label="sec_after_q211", num=None,
        title=None, question=None, pdf_page=99))
    check(untitled["cite"] == "[Passage after Q211, p.99]", "untitled section tag")

    # `answer` instead of `text` (defensive getattr)
    alt = SimpleNamespace(ref_id="q5", kind="qa", num=5, question="Q?", answer="An answer.",
                          pdf_page=3, session=None)
    alt_src = prompting.source_from_result(alt)
    check(alt_src["text"] == "An answer." and alt_src["cite"] == "[Q5, p.3]",
          "result with .answer and missing fields")

    dep = prompting.source_from_result(fake_result(
        ref_id="q149", num=149, question="Swami, then how?",
        standalone_question="How to gain control of the mind?", source="graph",
        reasons=["depends on Q148"]))
    passages = prompting.format_passages([q, dep, sec])
    check("### [Q148, p.87]  (session of 11 Dec 2016)" in passages, "passage header")
    check("Question: Swami, then how?" in passages
          and "Question in context: How to gain control of the mind?" in passages,
          "original and standalone question both sent")
    check("Section: Atma Bodha" in passages, "section passage")

    long_src = dict(q, text="word " * 3000)
    one = prompting.format_passage(long_src, limit=1000)
    check("[...]" in one and len(one) < 1300, "long passage shortened")
    many = prompting.format_passages([long_src] * 15)
    check(len(many) < prompting.TOTAL_CHARS + 15 * 300, "total passage budget respected")

    history = [
        {"role": "user", "content": "first?"}, {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "second?"}, {"role": "assistant", "content": "a2 " * 2000},
        {"role": "user", "content": "third?"}, {"role": "assistant", "content": "a3"},
        {"role": "user", "content": "fourth?"}, {"role": "assistant", "content": "", "error": "x"},
    ]
    turns = prompting.history_turns(history)
    contents = [m["content"] for m in turns]
    check("first?" not in contents and "fourth?" in contents, "only the last turns kept")
    check(turns[0]["role"] == "user", "history starts with a user turn")
    check(all(len(m["content"]) <= prompting.HISTORY_ANSWER_CHARS + 20
              for m in turns if m["role"] == "assistant"), "long history answers shortened")
    check(not any(m["content"] == "" for m in turns), "empty (failed) replies left out")

    # stage 1: split
    sp = prompting.build_split_messages("Which of these causes ego?", history)
    check(sp[0]["role"] == "system" and "JSON only" in sp[0]["content"]
          and str(prompting.MAX_PARTS) in sp[0]["content"] and "{max_parts}" not in sp[0]["content"],
          "split: system prompt formatted")
    check("Earlier conversation" in sp[1]["content"] and "fourth?" in sp[1]["content"]
          and sp[1]["content"].endswith("New message: Which of these causes ego?"),
          "split: history + new message")
    check("Earlier conversation" not in prompting.build_split_messages("x?", [])[1]["content"],
          "split: no history section on the first question")
    check("Never add anything the seeker did not ask" in prompting.SPLIT_PROMPT
          and "surrender" not in prompting.SPLIT_PROMPT,
          "split: adds nothing; no topic list that invites additions")

    # stage 2: draft
    msgs = prompting.build_draft_messages("What is chitta?", [q])
    check(msgs[0]["content"] == prompting.DRAFT_PROMPT and "only from the passages" in msgs[0]["content"]
          and "Do not claim to be Hanuman" in msgs[0]["content"],
          "draft: grounded book-voice prompt, no persona")
    check(len(msgs) == 2 and msgs[1]["content"].endswith("Question: What is chitta?")
          and "[Q148, p.87]" in msgs[1]["content"], "draft: passages + sub-question")
    empty = prompting.build_draft_messages("x?", [])
    check("No passages were found" in empty[-1]["content"], "no passages note")

    # stage 3: polish
    pol = prompting.build_polish_messages("How do mind and buddhi work?",
                                          [("What is mind?", "Flow [Q153, p.88]."),
                                           ("What is buddhi?", "Shore [Q242, p.104].")])
    check(pol[0]["content"] == prompting.POLISH_PROMPT, "polish: system prompt")
    check("each part in turn" in prompting.POLISH_PROMPT and "### " in prompting.POLISH_PROMPT
          and "Do NOT connect the parts" in prompting.POLISH_PROMPT
          and "Open with a direct answer" not in prompting.POLISH_PROMPT,
          "polish: one heading per part, no linking or summary")
    check("Seeker's question: How do mind and buddhi work?" in pol[1]["content"]
          and "=== Part 1 of 2: What is mind?" in pol[1]["content"]
          and "=== Part 2 of 2: What is buddhi?" in pol[1]["content"]
          and "Shore [Q242, p.104]." in pol[1]["content"], "polish: question and all drafts sent")
    check("Be concise" not in prompting.DRAFT_PROMPT and "Cover every point" in prompting.DRAFT_PROMPT,
          "draft: covers every relevant point")
    check("only with the meaning the passages themselves give" in prompting.DRAFT_PROMPT
          and "with a brief gloss the first time" not in prompting.DRAFT_PROMPT,
          "draft: glosses only from the passages")
    check("explains a cause" in prompting.DRAFT_PROMPT, "draft: keeps the passage's explanation of the cause")
    check("Never add a gloss or meaning the drafts don't give" in prompting.POLISH_PROMPT
          and "short gloss the first time" not in prompting.POLISH_PROMPT,
          "polish: adds no glosses of its own")
    ov = prompting.build_overview_messages("How do mind and buddhi work?",
                                           [("What is mind?", "Flow [Q153, p.88]."),
                                            ("What is buddhi?", "Shore [Q242, p.104].")])
    check(ov[0]["content"] == prompting.OVERVIEW_PROMPT and "2-4 sentences" in ov[0]["content"]
          and "which part the seeker would like to go into" in ov[0]["content"]
          and "Never add a gloss" in ov[0]["content"], "overview: prompt (short parts, offer, no glosses)")
    check("=== Part 2 of 2: What is buddhi?" in ov[1]["content"]
          and "give a short overview of each in turn" in ov[1]["content"]
          and pol[0]["content"] == prompting.POLISH_PROMPT, "overview: same drafts, polish messages untouched")
    check(prompting.deeper_question("What is chitta?") == "Tell me more about this, in detail: What is chitta?",
          "deeper question asks for detail")
    check(prompting.join_drafts([("a?", "A.")]) == "A.", "join_drafts: one draft as is")
    check(prompting.join_drafts([("a?", "A."), ("b?", "B.")]) == "### a?\n\nA.\n\n### b?\n\nB.",
          "join_drafts: drafts in turn under their own headings")


def test_parse_split() -> None:
    ps = prompting.parse_split
    q = "how to diiferntiale a gnani"
    check(ps('{"corrected": "How to differentiate a jnani?", "parts": ["How to differentiate a jnani?"]}', q)
          == ("How to differentiate a jnani?", ["How to differentiate a jnani?"]), "split: clean JSON")
    fenced = '```json\n{"corrected": "C", "parts": ["A?", "B?"]}\n```'
    check(ps(fenced, q) == ("C", ["A?", "B?"]), "split: fenced JSON")
    check(ps('<think>{"x": 1} hmm</think>Sure: {"corrected": "C", "parts": ["A?"]} done', q)
          == ("C", ["A?"]), "split: think block and text around JSON")
    check(ps("I cannot do that.", q) == (q, [q]), "split: no JSON -> fallback")
    check(ps('{"corrected": "C", "parts": [}', q) == (q, [q]), "split: broken JSON -> fallback")
    check(ps(None, q) == (q, [q]), "split: no reply -> fallback")
    check(ps('["A?"]', q) == (q, [q]), "split: not an object -> fallback")
    many = '{"corrected": "C", "parts": ["1?", "2?", "3?", "4?", "5?", "6?"]}'
    check(ps(many, q)[1] == ["1?", "2?", "3?", "4?"], "split: capped at MAX_PARTS")
    dup = '{"corrected": "C", "parts": ["A?", " a? ", "", 7, "B?"]}'
    check(ps(dup, q)[1] == ["A?", "B?"], "split: duplicates, blanks, non-strings dropped")
    check(ps('{"corrected": "C", "parts": []}', q) == ("C", ["C"]), "split: no parts -> corrected")
    check(ps('{"parts": ["A?"]}', q) == (q, ["A?"]), "split: missing corrected -> question")


def test_follow_up() -> None:
    prev = "How do I control the mind?"
    rq = prompting.retrieval_query
    check(rq("What is Prarabda karma?", None) == "What is Prarabda karma?", "first question unchanged")
    check(rq("What is Prarabda karma?", prev) == "What is Prarabda karma?", "standalone question unchanged")
    check(rq("What are vasanas and how do they affect life?", prev)
          == "What are vasanas and how do they affect life?",
          "'they' in a long self-contained question not combined")
    check(rq("explain more", prev) == prev, "'explain more' reuses previous query")
    check(rq("Why?", prev) == prev, "'Why?' reuses previous query")
    check(rq("tell me more about it", prev) == prev, "'tell me more about it' reuses previous query")
    check(rq("what about that?", prev) == f"{prev} what about that?", "'what about that?' combined")
    check(rq("And what role does surrender play?", prev)
          == f"{prev} And what role does surrender play?", "leading 'And' combined")
    check(rq("Is it possible for householders?", prev)
          == f"{prev} Is it possible for householders?", "'Is it ...' combined")
    check(rq("How can I practice it daily?", prev) == f"{prev} How can I practice it daily?",
          "short question with 'it' combined")
    check(rq("What does that mean?", prev) == f"{prev} What does that mean?",
          "'What does that mean?' combined")
    check(rq("Is surrender the same as giving up effort in this life?", prev)
          == "Is surrender the same as giving up effort in this life?",
          "topic-rich question with 'this' not combined")
    check(rq("  explain   more ", prev) == prev, "whitespace normalised")
    long_prev = " ".join(f"w{i}" for i in range(100))
    out = rq("what about that?", long_prev)
    check(len(out.split()) == prompting.BASE_WORDS + 3, "previous query capped")
    # chained follow-ups don't grow: "explain more" twice gives the same query
    q1 = rq("explain more", prev)
    check(rq("explain more", q1) == prev, "repeated 'explain more' stays stable")


# --------------------------------------------------------------- llm


def test_think() -> None:
    s = llm.strip_think
    check(s("<think>hmm\nlots</think>\n\nThe answer.") == "The answer.", "strip think block")
    check(s("A <think>x</think>B") == "A B", "strip inline think")
    check(s("reasoning only</think>Answer") == "Answer", "orphan closing tag")
    check(s("Answer<think>never closed") == "Answer", "unclosed think")
    check(s("plain") == "plain", "no think")

    def run(chunks):
        f = llm.ThinkFilter()
        return "".join(f.feed(c) for c in chunks) + f.flush()

    check(run(["<th", "ink>secret", " stuff</th", "ink>\n\nHel", "lo"]) == "Hello",
          "stream: tags split across chunks")
    check(run(["Hello ", "<", "b>world"]) == "Hello <b>world", "stream: '<' that is not a tag")
    check(run(["Hi <think>x</think> there"]) == "Hi  there", "stream: inline think")
    check(run(["<think>only thinking"]) == "", "stream: unclosed think hidden")
    check(run(["a", "<thi"]) == "a<thi", "stream: partial tag at end flushed")


def chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class FakeCompletions:
    def __init__(self, behaviour):
        self.behaviour = behaviour   # model -> list of chunks, or an Exception, or callable
        self.calls = []

    def create(self, model, messages, stream, **params):
        self.calls.append(model)
        b = self.behaviour.get(model, RuntimeError(f"404 {model} not found"))
        if isinstance(b, Exception):
            raise b
        return iter(b() if callable(b) else [chunk(t) for t in b])


def fake_factory(behaviour, made):
    def factory(provider):
        made.append(provider)
        comp = FakeCompletions(behaviour)
        return SimpleNamespace(chat=SimpleNamespace(completions=comp))
    return factory


def test_fallback() -> None:
    class RateLimit(Exception):
        pass

    def broken_mid():
        yield chunk("Partial ")
        raise TimeoutError("read timed out")

    behaviour = {
        "m1": RateLimit("429 rate limited"),
        "m2": ["<think>reasoning</think>", "   "],      # only reasoning: empty reply
        "m3": ["<think>r</think>Sharan", "agati is ", "surrender [Q1, p.2]."],
        "m4": ["never used"],
    }
    made: list[str] = []
    info = llm.StreamInfo()
    cands = [("p1", "m1"), ("p1", "m2"), ("p2", "m3"), ("p2", "m4")]
    text = "".join(llm.stream_chat([{"role": "user", "content": "x"}], cands, info=info,
                                   client_factory=fake_factory(behaviour, made)))
    check(text == "Sharanagati is surrender [Q1, p.2].", "fallback reaches the working model")
    check(info.used == "p2 / m3", "info.used names the model that answered")
    check(len(info.errors) == 2 and "429" in info.errors[0] and "empty reply" in info.errors[1],
          "errors recorded for skipped models")
    check(made == ["p1", "p2"], "one client per provider")

    info = llm.StreamInfo()
    try:
        list(llm.stream_chat([], [("p1", "m1"), ("p1", "nope")], info=info,
                             client_factory=fake_factory(behaviour, [])))
        check(False, "all failed raises")
    except llm.AllModelsFailed as err:
        check(len(err.errors) == 2 and "not found" in err.errors[1], "all failed raises with errors")

    info = llm.StreamInfo()
    out = "".join(llm.stream_chat([], [("p1", "mid"), ("p1", "m3")], info=info,
                                  client_factory=fake_factory({"mid": broken_mid,
                                                               **behaviour}, [])))
    check(out.startswith("Partial ") and "cut off" in out and "Sharan" not in out,
          "failure after visible text: note, no switch")

    info = llm.StreamInfo()
    full = llm.complete_chat([], [("p1", "m1"), ("p2", "m3")], info=info,
                             client_factory=fake_factory(behaviour, []))
    check(full == "Sharanagati is surrender [Q1, p.2]." and info.used == "p2 / m3",
          "complete_chat: whole reply, think removed, fallback")
    try:
        llm.complete_chat([], [("p1", "m1")], client_factory=fake_factory(behaviour, []))
        check(False, "complete_chat: all failed raises")
    except llm.AllModelsFailed:
        check(True, "complete_chat: all failed raises")

    # candidates: only the selected model, never another one
    nv, orr, oa = llm.BY_NAME["nvidia"], llm.BY_NAME["openrouter"], llm.BY_NAME["openai"]
    check(llm.candidates_for(("openai", "gpt-5"), [nv, orr, oa]) == [("openai", "gpt-5")],
          "chosen GPT-5 only")
    nemo = ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")
    check(llm.candidates_for(nemo, [nv, orr, oa]) == [nemo], "chosen NVIDIA model only")
    check(llm.candidates_for(nemo, [orr, oa]) == [], "chosen provider without a key: none")
    check(llm.candidates_for(("openrouter", "paid/model"), [orr, oa]) == [],
          "a non-free OpenRouter choice is refused")
    check(llm.candidates_for(None, [nv, orr, oa]) == [], "no choice: none")

    # GPT-5 / reasoning-model parameters
    ap = llm.adapt_params
    g5 = ap("gpt-5", llm.DEFAULT_PARAMS)
    check("temperature" not in g5 and "max_tokens" not in g5
          and g5["max_completion_tokens"] == llm.REASONING_MIN_TOKENS
          and g5["reasoning_effort"] == llm.REASONING_EFFORT, "gpt-5: no temperature, completion tokens, effort")
    check(ap("gpt-5", {"max_tokens": 20000, "reasoning_effort": "minimal"})
          == {"max_completion_tokens": 20000, "reasoning_effort": "minimal"},
          "gpt-5: larger budget and the caller's effort kept")
    check(ap("gpt-4o-mini", {"temperature": 0, "max_tokens": 9, "reasoning_effort": "minimal"})
          == {"temperature": 0, "max_tokens": 9}, "chat model: reasoning_effort dropped, rest kept")
    check(llm.DEFAULT_PARAMS == {"temperature": 0.3, "max_tokens": 2048}, "adapt_params copies")

    # Streaming refused (unverified organization): same model, whole reply at once.
    class NoStream:
        def __init__(self):
            self.calls = []

        def create(self, model, messages, stream, **params):
            self.calls.append((stream, params))
            if stream:
                raise RuntimeError("Your organization must be verified to stream this model.")
            msg = SimpleNamespace(content="<think>x</think>Whole answer [Q1, p.1].")
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    ns = NoStream()
    info = llm.StreamInfo()
    out = "".join(llm.stream_chat([], [("openai", "gpt-5")], info=info,
                                  client_factory=lambda p: SimpleNamespace(
                                      chat=SimpleNamespace(completions=ns))))
    check(out == "Whole answer [Q1, p.1]." and info.used == "openai / gpt-5"
          and [c[0] for c in ns.calls] == [True, False],
          "streaming refused: retried without streaming, think removed")
    check(all("temperature" not in p and "max_completion_tokens" in p for _, p in ns.calls),
          "gpt-5 calls get the adapted parameters")


# --------------------------------------------------------------- pipeline


def test_pipeline() -> None:
    import threading

    import pipeline

    real_complete = llm.complete_chat
    calls: list[tuple[str, str]] = []
    lock = threading.Lock()

    def fake_complete(messages, candidates, info=None, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("You prepare"):
            with lock:
                calls.append(("split", user))
            if info is not None:
                info.used = "fake / splitter"
            return BEHAVIOUR["split"]
        part = user.rsplit("Question: ", 1)[-1]
        with lock:
            calls.append(("draft", part))
        time.sleep(0.3)
        if "fail" in part:
            raise llm.AllModelsFailed([f"fake: 429 on {part}"])
        if info is not None:
            info.used = "fake / drafter"
        return f"Draft for {part} [Q1, p.1]."

    BEHAVIOUR = {"split": '{"corrected": "C?", "parts": ["A?", "B?", "C?"]}'}
    llm.complete_chat = fake_complete
    try:
        cands = [("nvidia", "m")]
        s = pipeline.split_question("q", [], cands)
        check((s.corrected, s.parts, s.model) == ("C?", ["A?", "B?", "C?"], "fake / splitter"),
              "pipeline: split parsed, model recorded")
        BEHAVIOUR["split"] = "no json at all"
        s = pipeline.split_question("explain more", [], cands, fallback_query="mind explain more")
        check(s.parts == ["mind explain more"] and s.corrected == "explain more",
              "pipeline: unusable split -> rule-based follow-up query")
        s = pipeline.split_question("q", [], [], fallback_query="fq")
        check(s.parts == ["fq"] and s.model is None, "pipeline: no free model -> fallback, no call")

        check(pipeline.part_k(8, 1) == 8 and pipeline.part_k(8, 3) == 6 and pipeline.part_k(20, 2) == 11
              and pipeline.part_k(3, 3) == pipeline.MIN_PART_K == 6, "pipeline: k shared out, at least 6 per part")

        searched = []

        def search(query, k):
            searched.append((query, k))
            shared = fake_result(ref_id="q148", score=0.5 if query == "A?" else 0.9)
            own = fake_result(ref_id=f"q_{query}", num=1, score=0.6)
            return [shared, own]

        parts = pipeline.retrieve_parts(search, ["A?", "B?", "C?"], 8)
        check(searched == [("A?", 6), ("B?", 6), ("C?", 6)], "pipeline: one search per part")
        merged = pipeline.merge_sources(parts)
        q148 = [m for m in merged if m["ref_id"] == "q148"]
        check(len(merged) == 4 and len(q148) == 1, "pipeline: sources merged, each once")
        check(q148[0]["score"] == 0.9 and q148[0]["found_for"] == ["A?", "B?", "C?"]
              and merged[0]["ref_id"] == "q148", "pipeline: best score kept, parts listed, sorted")
        one = pipeline.merge_sources(pipeline.retrieve_parts(search, ["A?"], 8))
        check(all(m["found_for"] == [] for m in one), "pipeline: no part labels for one part")

        calls.clear()
        t0 = time.perf_counter()
        pipeline.draft_parts(parts[:1], cands)
        took = time.perf_counter() - t0
        check(parts[0].draft == "Draft for A? [Q1, p.1]." and took < 0.6,
              "pipeline: one part drafted in this process")

        # Several parts: one job per part on the pool (here a thread pool stands in for
        # the process pool; scripts/test_workers.py tests real processes).
        import workers
        from concurrent.futures import ThreadPoolExecutor

        class FakeRetriever:
            def retrieve(self, query, k=8, **opts):
                searched.append((query, k, opts))
                if query == "boom?":
                    raise RuntimeError("index gone")
                return search(query, k)

        workers._RETRIEVER = FakeRetriever()
        searched.clear()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(3) as pool:
            got = pipeline.run_parts_in_processes(pool, ["A?", "B?", "C?"], 8, {"rerank": False}, cands)
        took = time.perf_counter() - t0
        check(took < 0.6, f"pipeline: parts run at the same time ({took:.2f}s for 3 x 0.3s)")
        check([p.draft for p in got] == [f"Draft for {x} [Q1, p.1]." for x in ("A?", "B?", "C?")]
              and all(p.model == "fake / drafter" for p in got), "pipeline: parts in question order")
        check(sorted(q for q, *_ in searched if q.endswith("?")) == ["A?", "A?", "B?", "B?", "C?", "C?"]
              and all(s[1] == 6 for s in searched if len(s) == 3)
              and all(s[2] == {"rerank": False} for s in searched if len(s) == 3),
              "pipeline: each job searches its own part (k per part, search options passed)")
        with ThreadPoolExecutor(2) as pool:
            bad = pipeline.run_parts_in_processes(pool, ["A?", "boom?"], 8, {}, cands)
        check(bad[0].draft and bad[1].draft is None and "index gone" in bad[1].error,
              "pipeline: a part whose search failed is reported, the other kept")

        class DeadPool:
            def submit(self, *a, **k):
                from concurrent.futures import Future
                f = Future()
                f.set_exception(RuntimeError("worker died"))
                return f
        dead = pipeline.run_parts_in_processes(DeadPool(), ["A?", "B?"], 8, {}, cands)
        check(all("worker process failed" in p.error for p in dead), "pipeline: a dead worker is reported")
        try:
            pipeline.check_drafted(dead)
            check(False, "pipeline: no draft at all raises")
        except llm.AllModelsFailed:
            check(True, "pipeline: no draft at all raises")
        workers._RETRIEVER = None

        mixed = pipeline.retrieve_parts(search, ["A?", "fail?"], 8)
        pipeline.draft_parts(mixed, cands)
        check(mixed[0].draft and mixed[1].draft is None and "429" in mixed[1].error,
              "pipeline: a failed part is reported, the others kept")
        check(pipeline.drafted(mixed) == [("A?", "Draft for A? [Q1, p.1].")],
              "pipeline: only drafted parts go to polish")
        d = mixed[1].to_dict()
        check(d["refs"] == ["q148", "q_fail?"] and d["draft"] is None and d["error"],
              "pipeline: part saved with refs and error")
        try:
            pipeline.draft_parts(pipeline.retrieve_parts(search, ["fail1?", "fail2?"], 8), cands)
            check(False, "pipeline: all drafts failed raises")
        except llm.AllModelsFailed as err:
            check(len(err.errors) == 2, "pipeline: all drafts failed raises")

        long_d = [("A?", "x" * 3000), ("B?", "y" * 3000)]
        check(pipeline.use_overview("Tell me about A and B", long_d), "overview: 2 long parts")
        check(not pipeline.use_overview("Tell me about A", [("A?", "x" * 9000)]),
              "overview: never for one part, however long")
        check(not pipeline.use_overview("Explain A and B in detail", long_d)
              and not pipeline.use_overview("explain fully A and B", long_d),
              "overview: not when the seeker asks for detail")
        check(not pipeline.use_overview("A and B?", [("A?", "short"), ("B?", "short")]),
              "overview: not for short answers")
        check(pipeline.wants_detail(prompting.deeper_question("A?")),
              "a 'Go deeper' question asks for the full answer")
        s = pipeline.Split("C?", ["A?"], "fake / splitter")
        cap = pipeline.models_caption(s, parts, "fake / polisher")
        check(cap == "split: fake / splitter · drafts: fake / drafter · polished by fake / polisher",
              "pipeline: caption names every stage")
        check("not polished" in pipeline.models_caption(pipeline.Split("q", ["q"]), [], None)
              and "split: skipped" in pipeline.models_caption(pipeline.Split("q", ["q"]), [], None),
              "pipeline: caption for skipped stages")
    finally:
        llm.complete_chat = real_complete


def test_available(monkey_env: dict) -> None:
    import os
    saved = {k: os.environ.get(k) for k in monkey_env}
    try:
        for k, v in monkey_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        names = [p.name for p in llm.available_providers()]
        check(names == ["openai", "nvidia"], "providers shown only with a key (NVDIA_BUILD alias)")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------- storage


def test_store() -> None:
    folder = ROOT / "scripts" / "_tmp_chats_test"
    shutil.rmtree(folder, ignore_errors=True)
    try:
        check(chat_store.list_chats(folder) == [] and folder.exists(), "folder created, empty list")
        a = chat_store.new_chat()
        a["messages"] = [{"role": "user", "content": "How do I control the mind?", "query": "x"},
                         {"role": "assistant", "content": "By sadhana [Q148, p.87].",
                          "sources": [{"ref_id": "q148", "cite": "[Q148, p.87]"}],
                          "model": "nvidia / m"}]
        chat_store.save_chat(a, folder)
        check(a["title"] == "How do I control the mind?", "title from first question")
        time.sleep(0.05)   # Windows clock resolution: make the two saves distinguishable
        b = chat_store.new_chat()
        b["id"] += "b"
        b["messages"] = [{"role": "user", "content": "Q" * 200}]
        chat_store.save_chat(b, folder)
        check(len(b["title"]) == chat_store.TITLE_CHARS and b["title"].endswith("…"), "long title cut")
        loaded = chat_store.load_chat(a["id"], folder)
        check(loaded == a, "load returns what was saved (incl. sources)")
        ids = [c["id"] for c in chat_store.list_chats(folder)]
        check(set(ids) == {a["id"], b["id"]} and ids[0] == b["id"], "list, newest first")
        (folder / "broken.json").write_text("{not json", encoding="utf-8")
        check(len(chat_store.list_chats(folder)) == 2, "broken file skipped")
        check(chat_store.delete_chat(a["id"], folder) and chat_store.load_chat(a["id"], folder) is None,
              "delete")
        check(not chat_store.delete_chat("../evil", folder), "path traversal refused")
        check(chat_store.load_chat("missing", folder) is None, "missing chat -> None")
        check(not list(folder.glob("*.tmp")), "no temp files left")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    test_prompting()
    test_parse_split()
    test_follow_up()
    test_think()
    test_fallback()
    test_pipeline()
    test_available({"NVIDIA_API_KEY": None, "NVDIA_BUILD_API_KEY": "x",
                    "OPENROUTER_API_KEY": None, "OPENAI_API_KEY": "y"})
    test_store()
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED'}")
    sys.exit(1 if FAILS else 0)
