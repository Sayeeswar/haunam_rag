"""Streamlit chat over "Anjaneya's Command vol 1", with citations.

Run:  .venv/Scripts/python.exe -m streamlit run src/app.py

Each question: split (the selected model corrects it and splits it into sub-questions) ->
search + draft per sub-question (drafts in parallel, same model) -> polish (same model;
each part in turn under its own heading; streamed). Long multi-part answers come as a short
overview per part with "Go deeper" buttons that ask for one part in full.

Pieces: pipeline.py (the three stages), retrieve.py (graph + vector search),
prompting.py (prompts, passages, history, follow-up queries), llm.py (providers,
streaming, fallback), chat_store.py (saved chats in data/chats/). This file is only the UI.
"""
from __future__ import annotations

import html
import inspect
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat_store  # noqa: E402
import llm  # noqa: E402
import pipeline  # noqa: E402
import prompting  # noqa: E402

APP_TITLE = "Anjaneya's Command — Ask the book"
EXAMPLES = [
    "How do I control the mind?",
    "What is surrender (sharanagati)?",
    "What are vasanas and how do they affect life?",
    "What is Prarabda karma?",
]
PREVIEW_CHARS = 450

CSS = """
<style>
.block-container {max-width: 860px; padding-top: 2rem; padding-bottom: 6rem;}
section[data-testid="stSidebar"] .stButton button {
    width: 100%; justify-content: flex-start; text-align: left;
    border: none; background: transparent; padding: 0.3rem 0.6rem;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
section[data-testid="stSidebar"] .stButton button:hover {background: rgba(128,128,128,0.15);}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: rgba(128,128,128,0.22); color: inherit;
}
.stButton button {width: 100%;}
.empty-state {text-align: center; margin: 3rem 0 1.5rem 0;}
.empty-state h1 {font-size: 2rem; margin-bottom: 0.3rem;}
.empty-state p {opacity: 0.7;}
.src-head {font-weight: 600;}
.src-why {font-size: 0.82rem; opacity: 0.7; margin: 0.1rem 0 0.3rem 0;}
.src-body {font-size: 0.9rem; white-space: pre-wrap;}
details.src-full summary {cursor: pointer; font-size: 0.85rem; opacity: 0.8;}
</style>
"""


# ------------------------------------------------------------------ resources


@st.cache_resource(show_spinner="Loading the book index and the embedding model (first time only)...")
def get_retriever():
    from retrieve import Retriever   # imported lazily: the module is built separately
    return Retriever()


def load_retriever():
    """(retriever, None) or (None, friendly error message)."""
    try:
        return get_retriever(), None
    except ImportError as err:
        return None, ("The search module `src/retrieve.py` (class `Retriever`) isn't available "
                      f"yet ({err}). Finish or fix `src/retrieve.py`, then reload this page.")
    except (FileNotFoundError, OSError) as err:
        return None, ("The search index or graph is missing "
                      f"({err}). Build it with `.venv/Scripts/python.exe src/embed.py` and "
                      "`.venv/Scripts/python.exe src/graph.py`, then reload.")
    except Exception as err:   # noqa: BLE001 - show anything else instead of crashing
        return None, f"Could not load the search index: {type(err).__name__}: {err}"


@st.cache_resource(show_spinner="Starting the worker processes for multi-part questions "
                                "(each loads its own copy of the models; first time only)...")
def get_pool() -> dict:
    """The worker processes for multi-part questions (workers.py), started once.

    Returns {"pool", "workers", "threads", "memory_gb"}, or {"error"} if they could not
    start (multi-part questions then run in the app's own process).
    """
    import workers
    try:
        n, threads = workers.plan_workers()
        if n == 0:
            return {"error": "Not enough container memory for separate worker processes"}
        pool = workers.make_pool(n, threads)
        workers.start(pool, n)
        return {"pool": pool, "workers": n, "threads": threads,
                "memory_gb": workers.total_memory_gb()}
    except Exception as err:   # noqa: BLE001
        return {"error": f"{type(err).__name__}: {err}"}


RETRIEVE_OPTIONS = {   # retrieve() keyword -> (sidebar label, help)
    "use_graph": ("Use knowledge graph", "Also bring in related questions found through the "
                                         "concept graph (follow-ups, shared concepts, topics)."),
    "use_bm25": ("Keyword search (BM25)", "Also find passages that contain the exact words "
                                          "of the question, e.g. rare Sanskrit terms or names."),
    "rerank": ("Rerank with cross-encoder", "Rescore the candidates with a cross-encoder "
                                            "(bge-reranker) that reads question and passage "
                                            "together. More accurate, a little slower."),
}


def retrieve_options(retriever) -> list[str]:
    """The RETRIEVE_OPTIONS this retriever's retrieve() accepts."""
    try:
        params = inspect.signature(retriever.retrieve).parameters
    except (TypeError, ValueError, AttributeError):
        return []
    return [name for name in RETRIEVE_OPTIONS if name in params]


# ------------------------------------------------------------------ state


def init_state() -> None:
    if "env_loaded" not in st.session_state:
        llm.load_env()
        try:
            secrets = st.secrets
        except FileNotFoundError:
            secrets = {}
        for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "NVIDIA_API_KEY",
                    "NVDIA_BUILD_API_KEY"):
            value = secrets.get(key)
            if value and not os.environ.get(key):
                os.environ[key] = str(value)
        st.session_state.env_loaded = True
    st.session_state.setdefault("chat", chat_store.new_chat())
    st.session_state.setdefault("pending", None)


def open_chat(chat_id: str) -> None:
    chat = chat_store.load_chat(chat_id)
    if chat:
        st.session_state.chat = chat


def start_new_chat() -> None:
    st.session_state.chat = chat_store.new_chat()


def remove_chat(chat_id: str) -> None:
    chat_store.delete_chat(chat_id)
    if st.session_state.chat.get("id") == chat_id:
        st.session_state.chat = chat_store.new_chat()


def ask_example(question: str) -> None:
    st.session_state.pending = question


# ------------------------------------------------------------------ sidebar


def sidebar(retriever) -> dict:
    """Draw the sidebar; return the settings."""
    with st.sidebar:
        st.markdown("### Anjaneya's Command")
        st.button("New chat", key="new_chat", type="secondary", on_click=start_new_chat)

        st.caption("Chats")
        current = st.session_state.chat.get("id")
        chats = chat_store.list_chats()
        if not chats:
            st.caption("No saved chats yet.")
        for c in chats:
            left, right = st.columns([0.85, 0.15])
            with left:
                st.button(c.get("title") or "Untitled", key=f"open_{c['id']}",
                          type="primary" if c["id"] == current else "secondary",
                          on_click=open_chat, args=(c["id"],), help=c.get("title"))
            with right:
                st.button("✕", key=f"del_{c['id']}", help="Delete this chat",
                          on_click=remove_chat, args=(c["id"],))

        st.divider()
        with st.expander("Settings", expanded=False):
            providers = llm.available_providers()
            names = {p.name for p in providers}
            options = {f"{llm.BY_NAME[prov].label}: {m}": (prov, m)
                       for prov, m in llm.MODEL_CHOICES if prov in names}
            label = st.selectbox("Model", list(options) or ["(no API key found)"], index=0,
                                 help="Used for every step: understanding the question, "
                                      "drafting each part, and polishing the answer. "
                                      "Only this model is used; if it fails, pick another.")
            if not options:
                st.error(NO_KEY_ERROR)
            for name in sorted(llm.REJECTED):
                st.warning(f"The {llm.BY_NAME[name].label} API key was rejected (401); "
                           "its models are skipped. Put a new key in `.env` and restart.")
            k = st.slider("Passages to retrieve", 3, 15, 8)
            search_options = {}
            if retriever is not None:
                toggle = getattr(st, "toggle", st.checkbox)
                for name in retrieve_options(retriever):
                    text, tip = RETRIEVE_OPTIONS[name]
                    search_options[name] = toggle(text, value=True, help=tip, key=f"opt_{name}")
            procs = st.session_state.get("procs") or {}
            if procs.get("workers"):
                mem = procs.get("memory_gb")
                st.caption(f"Multi-part questions: {procs['workers']} worker processes × "
                           f"{procs['threads']} CPU threads, ~{workers_memory_gb():.1f} GB each"
                           + (f" (of {mem:.0f} GB RAM)" if mem else "")
                           + ". One-part questions run in the app's own process.")
            elif procs.get("error"):
                st.caption(f"Worker processes unavailable ({procs['error']}); "
                           "multi-part questions run in the app's own process.")
        st.caption("Answers come only from the book; check the cited pages.")
    return {"providers": providers, "choice": options.get(label), "k": k,
            "search_options": search_options}


def workers_memory_gb() -> float:
    import workers
    return workers.WORKER_MEMORY_GB


# ------------------------------------------------------------------ messages


SOURCE_NAMES = {"vector": "meaning search", "bm25": "keyword search",
                "graph": "the knowledge graph"}


def why_text(src: dict) -> str:
    ways = [SOURCE_NAMES[s] for s in (src.get("source") or "vector").split("+") if s in SOURCE_NAMES]
    how = "found by " + " and ".join(ways or ["meaning search"])
    parts = [f"{how} (score {src.get('score', 0):.2f})"] + list(src.get("reasons") or [])
    if src.get("found_for"):
        parts.insert(0, "for: " + " / ".join(src["found_for"]))
    return " · ".join(parts)


def render_sources(sources: list[dict], query: str | None = None, question: str | None = None) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        if query and question and query.strip() != question.strip():
            st.caption(f"Searched for: {query}")
        for i, src in enumerate(sources):
            if i:
                st.markdown("---")
            head = [prompting.source_name(src)]
            if src.get("pdf_page") is not None:
                head.append(f"p.{src['pdf_page']}")
            date = prompting.format_date(src.get("session"))
            if date:
                head.append(date)
            st.markdown(f"<div class='src-head'>{html.escape(' · '.join(head))}</div>",
                        unsafe_allow_html=True)
            if src.get("question"):
                st.markdown(f"*{html.escape(src['question'])}*", unsafe_allow_html=True)
            st.markdown(f"<div class='src-why'>{html.escape(why_text(src))}</div>",
                        unsafe_allow_html=True)
            text = src.get("text") or ""
            if len(text) <= PREVIEW_CHARS:
                st.markdown(f"<div class='src-body'>{html.escape(text)}</div>",
                            unsafe_allow_html=True)
            else:
                preview = text[:PREVIEW_CHARS].rsplit(" ", 1)[0] + " ..."
                st.markdown(
                    f"<div class='src-body'>{html.escape(preview)}</div>"
                    f"<details class='src-full'><summary>Show the full text</summary>"
                    f"<div class='src-body'>{html.escape(text)}</div></details>",
                    unsafe_allow_html=True)


def render_deeper(parts: list[str]) -> None:
    """Under a short overview: one button per part that asks for it in full."""
    st.caption("Go deeper into one part:")
    for i, part in enumerate(parts):
        st.button(part, key=f"deeper_{i}", on_click=ask_example,
                  args=(prompting.deeper_question(part),))


def render_history(messages: list[dict]) -> None:
    last_user = None
    last_index = len(messages) - 1
    for i, m in enumerate(messages):
        with st.chat_message(m["role"]):
            st.markdown(m.get("content") or "")
            if m["role"] == "user":
                last_user = m
                continue
            if m.get("error"):
                st.error(m["error"])
            if i == last_index and m.get("deeper"):
                render_deeper(m["deeper"])
            render_sources(m.get("sources") or [], (last_user or {}).get("query"),
                           (last_user or {}).get("content"))
            if m.get("model"):
                st.caption(f"Answered by {m['model']}")


def empty_state() -> None:
    st.markdown("<div class='empty-state'><h1>Anjaneya's Command</h1>"
                "<p>Ask anything about the teachings in volume 1. "
                "Answers cite the questions and pages they come from.</p></div>",
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        with cols[i % 2]:
            st.button(q, key=f"example_{i}", on_click=ask_example, args=(q,))


# ------------------------------------------------------------------ answering


NO_MODEL_ERROR = ("The selected model did not answer right now (rate limit, timeout or "
                  "unavailable). Wait a minute and try again, or pick another model in Settings.")
NO_KEY_ERROR = ("No API key found. Add OPENAI_API_KEY, NVIDIA_API_KEY (or NVDIA_BUILD_API_KEY) "
                "or OPENROUTER_API_KEY to `.env` and restart the app.")
KEY_REJECTED_ERROR = ("The API key was rejected (401). Replace it in `.env` with a valid key "
                      "and restart the app, or add NVIDIA / OpenRouter keys for the free models.")


def run_pipeline(question: str, history: list[dict], prev_query: str | None, retriever,
                 settings: dict, user_msg: dict, reply: dict) -> None:
    """Split -> search + draft each part -> stream the polished answer. Fills reply."""
    # Only the selected model is used, for every step.
    candidates = llm.candidates_for(settings["choice"], settings["providers"])
    if not candidates:
        reply["error"] = KEY_REJECTED_ERROR if llm.REJECTED else NO_KEY_ERROR
        st.error(reply["error"])
        return

    def search(query: str, k: int) -> list:
        return retriever.retrieve(query, k=k, **settings.get("search_options", {}))

    with st.status("Understanding the question...", expanded=False) as status:
        split = pipeline.split_question(question, history, candidates,
                                        fallback_query=prompting.retrieval_query(question, prev_query))
        user_msg["corrected"] = split.corrected
        user_msg["query"] = " | ".join(split.parts)
        if split.corrected != question:
            status.write(f"Read as: {split.corrected}")
        if len(split.parts) > 1:
            status.write("Parts:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(split.parts, 1)))

        pool = (st.session_state.get("procs") or {}).get("pool")
        try:
            if len(split.parts) > 1 and pool is not None:
                # several parts: each part's search + draft in its own worker process
                status.update(label=f"Searching the book and drafting {len(split.parts)} parts, "
                                    "one process each...")
                parts = pipeline.run_parts_in_processes(
                    pool, split.parts, settings["k"], settings.get("search_options", {}),
                    candidates)
                pipeline.check_drafted(parts)
            else:
                # one part (or no worker pool): here, in the app's own process
                status.update(label="Searching the book...")
                try:
                    parts = pipeline.retrieve_parts(search, split.parts, settings["k"])
                except Exception as err:   # noqa: BLE001
                    reply["error"] = f"Search failed: {type(err).__name__}: {err}"
                    status.update(label="Search failed", state="error")
                    st.error(reply["error"])
                    return
                status.update(label="Drafting the answer...")
                pipeline.draft_parts(parts, candidates)
            reply["sources"] = pipeline.merge_sources(parts)
        except llm.AllModelsFailed as err:   # no part got a draft (parts is set by now)
            reply["sources"] = pipeline.merge_sources(parts)
            reply["parts"] = [p.to_dict() for p in parts]
            head = (KEY_REJECTED_ERROR if err.errors and all("API key rejected" in e for e in err.errors)
                    else NO_MODEL_ERROR)
            reply["error"] = head + "\n\n" + "\n".join(f"- {e}" for e in err.errors)
            status.update(label="No model answered", state="error")
            st.error(reply["error"])
            render_sources(reply["sources"], user_msg["query"], question)
            return
        for p in parts:
            if p.error:
                status.write(f"Could not draft “{p.question}”: {p.error}")
        status.update(label="Read the book and drafted the answer", state="complete")
    reply["parts"] = [p.to_dict() for p in parts]

    drafts = pipeline.drafted(parts)
    overview = pipeline.use_overview(question, drafts)
    build = prompting.build_overview_messages if overview else prompting.build_polish_messages
    polish_info = llm.StreamInfo()
    try:
        text = st.write_stream(llm.stream_chat(build(split.corrected, drafts), candidates,
                                               info=polish_info))
        text = llm.strip_think(text if isinstance(text, str) else "".join(map(str, text)))
    except llm.AllModelsFailed:
        text = ""
    if not text:   # polishing failed: the drafts are still good answers (in full)
        text = prompting.join_drafts(drafts)
        st.markdown(text)
        polish_info.used = None
        overview = False
    reply["content"] = text
    reply["model"] = pipeline.models_caption(split, parts, polish_info.used)
    if overview:
        reply["model"] += " · short overview"
        reply["deeper"] = [q for q, _ in drafts]   # "Go deeper" buttons (render_history)
    render_sources(reply["sources"], user_msg["query"], question)
    st.caption(f"Answered by {reply['model']}")


def answer(question: str, retriever, retriever_error: str | None, settings: dict) -> None:
    chat = st.session_state.chat
    history = list(chat["messages"])
    prev_query = next((m.get("query") or m.get("content") for m in reversed(history)
                       if m.get("role") == "user"), None)
    user_msg = {"role": "user", "content": question, "query": question}
    chat["messages"].append(user_msg)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        reply = {"role": "assistant", "content": "", "sources": []}
        if retriever is None:
            reply["error"] = retriever_error or "The search index is not available."
            st.error(reply["error"])
        elif not settings["providers"]:
            reply["error"] = NO_KEY_ERROR
            st.error(reply["error"])
        else:
            run_pipeline(question, history, prev_query, retriever, settings, user_msg, reply)
        chat["messages"].append(reply)
    chat_store.save_chat(chat)


# ------------------------------------------------------------------ main


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()

    retriever, retriever_error = load_retriever()
    if retriever is not None:   # worker processes for multi-part questions (started once)
        st.session_state.procs = get_pool()
    settings = sidebar(retriever)

    chat = st.session_state.chat
    prompt = st.chat_input("Ask a question about the teachings...")
    pending = st.session_state.pending
    st.session_state.pending = None
    question = prompt or pending

    if not chat["messages"] and not question:
        if retriever_error:
            st.error(retriever_error)
        empty_state()
        return

    render_history(chat["messages"])
    if question:
        answer(question, retriever, retriever_error, settings)
        st.rerun()   # refresh the sidebar (new chat title, order)


if __name__ == "__main__":
    main()
