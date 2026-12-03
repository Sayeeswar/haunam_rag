"""Headless smoke test of src/app.py with Streamlit's AppTest (no server, no network).

A fake `retrieve` module and a fake LLM stream replace the real ones, and chats are
written to a temporary folder. Run: .venv/Scripts/python.exe scripts/smoke_app.py
"""
from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chat_store  # noqa: E402
import llm  # noqa: E402
import pipeline  # noqa: E402
import prompting  # noqa: E402

TMP = ROOT / "scripts" / "_tmp_chats_smoke"


class FakeRetriever:
    instances: list = []

    def __init__(self, model=None):
        self.queries = []
        FakeRetriever.instances.append(self)

    def retrieve(self, query, k=8, use_graph=True, **opts):
        self.queries.append((query, k, use_graph))
        return [SimpleNamespace(ref_id="q148", kind="qa", label="Q148", num=148, title=None,
                                question="Swami, how to control the mind?",
                                standalone_question=None, text="Through sadhana. " * 60,
                                session="2016-12-11T18:10", pdf_page=87, topics=[],
                                score=0.7, source="vector+graph",
                                reasons=["shares concept Mind with Q82"], matched_chunks=[])]


FAIL = {"split": False, "polish": False}   # set True to make that call fail
MODEL_CANDIDATES = []
SPLIT_REPLY = ('```json\n{"corrected": "How do I control the mind?", '
               '"parts": ["How do I control the mind?", "What is sadhana?"]}\n```')


def fake_stream(messages, candidates, info=None, **kw):
    MODEL_CANDIDATES.append(list(candidates))
    system = messages[0]["content"] if messages else ""
    if system.startswith("You prepare"):            # stage 1: split
        if FAIL["split"]:
            raise llm.AllModelsFailed(["fake / splitter: 429"])
        if info is not None:
            info.used = "fake / splitter"
        yield "<think>SECRET-REASONING</think>" + SPLIT_REPLY
        return
    if system == prompting.OVERVIEW_PROMPT:         # stage 3 for long answers: overview
        if info is not None:
            info.used = "fake / polisher"
        yield "### How do I control the mind?\nOVERVIEW: by sadhana [Q148, p.87].\n\n"
        yield "Which part would you like to go into in more detail?"
        return
    if system == prompting.POLISH_PROMPT:           # stage 3: polish
        if FAIL["polish"]:
            raise llm.AllModelsFailed(["fake / polisher: 429"])
        if info is not None:
            info.used = "fake / polisher"
        yield "<think>SECRET-REASONING</think>The mind settles "
        yield "naturally through sadhana [Q148, p.87]."
        return
    if info is not None:                            # stage 2: draft
        info.used = "fake / model"
    yield "<think>SECRET-REASONING</think>DRAFT: control the mind "
    yield "through sadhana [Q148, p.87]."


def main() -> int:
    from streamlit.testing.v1 import AppTest

    sys.modules["retrieve"] = types.SimpleNamespace(Retriever=FakeRetriever)
    # Stand-in for the worker processes: a thread pool whose jobs use the fake retriever.
    from concurrent.futures import ThreadPoolExecutor
    pools_made = []

    def fake_run_part(question, k, search_options, candidates):
        part = pipeline.Part(question)
        part.sources = [prompting.source_from_result(r)
                        for r in FakeRetriever.instances[-1].retrieve(question, k=k, **search_options)]
        pipeline.draft_one(part, candidates)
        return part

    def fake_make_pool(n, threads, load=True):
        pools_made.append((n, threads))
        return ThreadPoolExecutor(n)

    sys.modules["workers"] = types.SimpleNamespace(
        plan_workers=lambda: (2, 3), make_pool=fake_make_pool, start=lambda pool, n: None,
        total_memory_gb=lambda: 16.0, WORKER_MEMORY_GB=2.5, run_part=fake_run_part)
    llm.stream_chat = fake_stream
    llm.load_env = lambda: None
    llm.available_providers = lambda: [llm.BY_NAME["openai"]]
    shutil.rmtree(TMP, ignore_errors=True)
    chat_store.CHATS_DIR = TMP
    for fn in ("save_chat", "load_chat", "list_chats", "delete_chat"):
        f = getattr(chat_store, fn)
        setattr(chat_store, fn, (lambda f: lambda *a, **k: f(*a, folder=TMP, **k))(f))

    fails = []
    try:
        at = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=30).run()
        if at.exception:
            fails.append(f"first run: {at.exception}")
        if not at.selectbox or at.selectbox[0].options != [
                "OpenAI: gpt-5", "OpenAI: gpt-4o-mini"]:
            fails.append(f"model choices missing: {[s.options for s in at.selectbox]}")
        else:
            at.selectbox[0].select("OpenAI: gpt-4o-mini").run()
            if at.exception:
                fails.append(f"selecting GPT-4o-mini: {at.exception}")
        labels = [b.label for b in at.button]
        if "How do I control the mind?" not in labels:
            fails.append(f"example buttons missing: {labels}")
        if not any(t.label == "Use knowledge graph" for t in list(at.toggle) + list(at.checkbox)):
            fails.append("graph toggle missing")
        if pools_made != [(2, 3)]:
            fails.append(f"worker pool not started once with the plan: {pools_made}")

        at.button(key="example_0").click().run()
        if at.exception:
            fails.append(f"after example click: {at.exception}")
        if not MODEL_CANDIDATES or any(
                candidates != [("openai", "gpt-4o-mini"), ("openai", "gpt-5")]
                for candidates in MODEL_CANDIDATES):
            fails.append(f"selected model not used for every stage: {MODEL_CANDIDATES}")
        retriever = FakeRetriever.instances[-1] if FakeRetriever.instances else None
        searched = [q for q, _, _ in retriever.queries] if retriever else []
        if searched != ["How do I control the mind?", "What is sadhana?"]:
            fails.append(f"expected one search per part, got {searched}")
        md = " ".join(m.value for m in at.markdown)
        if "naturally through sadhana [Q148, p.87]" not in md or "SECRET-REASONING" in md:
            fails.append("polished answer not rendered / think not stripped")
        if "DRAFT:" in md:
            fails.append("draft shown although the polish worked")
        if not any("split: fake / splitter" in c.value and "polished by fake / polisher" in c.value
                   for c in at.caption):
            fails.append(f"caption does not name every stage: {[c.value for c in at.caption]}")
        if not any(e.label.startswith("Sources (1)") for e in at.expander):
            fails.append("sources expander missing (q148 should be merged into one)")
        saved = chat_store.list_chats()
        if len(saved) != 1 or saved[0]["title"] != "How do I control the mind?":
            fails.append(f"chat not saved: {saved}")
        chat = chat_store.load_chat(saved[0]["id"])
        reply = chat["messages"][1]
        if not reply["content"].startswith("The mind settles"):
            fails.append("polished answer not saved")
        if [p["question"] for p in reply.get("parts", [])] != ["How do I control the mind?",
                                                               "What is sadhana?"] \
                or not all(p["draft"].startswith("DRAFT:") for p in reply["parts"]):
            fails.append(f"parts not saved: {reply.get('parts')}")
        if chat["messages"][0]["query"] != "How do I control the mind? | What is sadhana?":
            fails.append(f"user query not the parts: {chat['messages'][0].get('query')}")

        # Split and polish both fail: rule-based follow-up query, drafts shown as they are.
        FAIL.update(split=True, polish=True)
        at.chat_input[0].set_value("explain more").run()
        if at.exception:
            fails.append(f"after follow-up: {at.exception}")
        chat = chat_store.load_chat(saved[0]["id"])
        users = [m for m in chat["messages"] if m["role"] == "user"]
        if len(users) != 2 or users[1]["query"] != "How do I control the mind? | What is sadhana?":
            fails.append(f"follow-up query wrong: {[u.get('query') for u in users]}")
        last = chat["messages"][-1]
        if not last["content"].startswith("DRAFT:") or last.get("error"):
            fails.append(f"polish failure did not fall back to the draft: {last}")
        if "split: skipped" not in last.get("model", "") or "not polished" not in last["model"]:
            fails.append(f"caption for the fallbacks wrong: {last.get('model')}")

        # Long answer: overview + "Go deeper" buttons; a button asks for that part in full.
        FAIL.update(split=False, polish=False)
        pipeline.LONG_ANSWER_CHARS = 10            # the fake drafts count as long
        at.chat_input[0].set_value("How do I control the mind, and what is sadhana?").run()
        if at.exception:
            fails.append(f"after long question: {at.exception}")
        md = " ".join(m.value for m in at.markdown)
        if "OVERVIEW: by sadhana" not in md:
            fails.append("overview not shown for a long answer")
        deeper = [b for b in at.button if b.key and b.key.startswith("deeper_")]
        if [b.label for b in deeper] != ["How do I control the mind?", "What is sadhana?"]:
            fails.append(f"go-deeper buttons wrong: {[b.label for b in deeper]}")
        chat = chat_store.load_chat(saved[0]["id"])
        if chat["messages"][-1].get("deeper") != ["How do I control the mind?", "What is sadhana?"] \
                or "short overview" not in chat["messages"][-1].get("model", ""):
            fails.append(f"overview reply not saved with its parts: {chat['messages'][-1]}")
        pipeline.LONG_ANSWER_CHARS = 10 ** 9
        if deeper:
            deeper[1].click().run()
            if at.exception:
                fails.append(f"after go-deeper click: {at.exception}")
            chat = chat_store.load_chat(saved[0]["id"])
            asked = [m["content"] for m in chat["messages"] if m["role"] == "user"][-1]
            if asked != "Tell me more about this, in detail: What is sadhana?":
                fails.append(f"go-deeper asked the wrong question: {asked}")
            if "deeper" in chat["messages"][-1]:
                fails.append("a full (go-deeper) answer offered go-deeper again")
            if any(b.key and b.key.startswith("deeper_") for b in at.button):
                fails.append("old go-deeper buttons still shown after the next answer")

        at.button(key="new_chat").click().run()
        if at.exception or not any(b.label == "What is Prarabda karma?" for b in at.button):
            fails.append("new chat did not show the empty state")
        at.button(key=f"del_{saved[0]['id']}").click().run()
        if chat_store.list_chats():
            fails.append("delete did not remove the chat")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)

    for f in fails:
        print("FAIL", f)
    print("SMOKE OK" if not fails else f"{len(fails)} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
