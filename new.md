# Hanuman RAG — Project Context

## Overview

This project is a **chat-based Retrieval-Augmented Generation (RAG) application written in Python**. Its source material is a **single question-and-answer book about people's interactions with Hanuman**. The book is written literally as questions followed by answers.

The main goal is to build a **knowledge graph** from this book, based on **keywords and context**. The graph is the retrieval layer of a chat interface: users ask questions in a conversation, and the bot answers from connected, grounded passages and not just from text-similarity search.

## Decisions So Far

| Area | Decision |
|---|---|
| Application type | Chat-based (multi-turn conversation) |
| Chat UI | A normal, Claude-like chat interface built with **Streamlit** (see [Chat Interface](#chat-interface)) |
| Source | **One book** |
| Source format | Plain text marked `Q ...` / `A ...` |
| Book language | **English** |
| Q&A dependency | Some questions depend on the context of the previous question(s) |
| Embedding model | **BGE**, English: `BAAI/bge-base-en-v1.5` |
| LLM | **OpenAI** API |
| API key | Stored in a `.env` file (`OPENAI_API_KEY`), git-ignored |
| Vector store | **FAISS**, saved locally (`data/vectors/`) |
| Graph storage | **Local**: NetworkX, saved as **GraphML** (`data/graph/hanuman_kg.graphml`) |
| Graph nodes & relationship types | **Open research topic** (see below) |

## Source Data Characteristics

- The book is structured literally as **Question / Answer** pairs, marked with `Q` and `A`:

  ```
  Q. When did you first feel Hanuman's presence?
  A. It was during my visit to ... (the answer may run over several lines
     or paragraphs, until the next Q)
  Q. What did he say to you?
  A. ...
  ```

  Parsing rule (draft): a line starting with `Q` followed by `.`, `:`, `)` or a space opens a new question. A line starting with `A` the same way opens its answer. Every line until the next `Q` belongs to that answer. We still need to check for edge cases in the real book: numbering (`Q1.`), page headers and footers, and answers that contain lines starting with "A " as an ordinary word.
- **Some questions are not self-contained.** They refer back to the previous question or answer, for example "What did he do after that?" or "Why did that happen?".
- So the order of the Q&A pairs is meaningful and must be kept. A question can't always be embedded or indexed on its own.

### Handling context-dependent questions

Ingestion must keep the conversational thread inside each book:

1. **Keep the order:** store each pair with its position (`book`, `seq`) and a link to the previous pair.
2. **Detect dependency:** flag questions that rely on earlier context. Signals include pronouns without a clear subject ("he", "that", "this") and phrases like "after that", "then" or "why". An LLM classifier can also be used.
3. **Resolve the context:** for dependent questions, add a short summary of the previous Q&A, or rewrite the question as a standalone version (`standalone_question`) with the LLM. Embed and extract from the resolved text, not the raw question.
4. **Link in the graph:** connect dependent pairs to the pair they depend on, for example `FOLLOWS_UP` or `CONTINUES`, so retrieval can pull in the whole thread.

## Objectives

1. **Ingest** the Q&A book, keeping the question/answer structure, the order, and the dependencies between questions.
2. **Extract** keywords, entities and concepts from each (context-resolved) Q&A pair.
3. **Build a knowledge graph** from these keywords and contexts. The schema is a research topic.
4. **Retrieve** with both the graph and semantic search: find the relevant nodes for a user's question, expand to connected context (including the Q&A pairs a question depends on), and collect the supporting passages.
5. **Chat:** generate answers with an API-based LLM, grounded in the retrieved passages, citing the sources, and aware of the conversation so far.

## High-Level Architecture

```
 Q&A book
      │
      ▼
 1. Parse into ordered Q&A pairs (book, seq, prev link)
      │
      ▼
 2. Context resolution ──► detect dependent questions, rewrite them as standalone
      │
      ├──► 3a. BGE embeddings ──► vector store
      │
      └──► 3b. Keyword / entity / relation extraction
                      │
                      ▼
             4. Knowledge graph (schema = research)
                      │
                      ▼
 ┌─────────────── Chat loop ───────────────┐
 │ user message + chat history             │
 │   → rewrite follow-up as standalone     │
 │   → hybrid retrieval (graph + vector)   │
 │   → LLM answer with citations           │
 └─────────────────────────────────────────┘
```

Note the same problem shows up twice: **in the book** (questions that depend on the previous one) and **in the chat** (user follow-ups that depend on earlier turns). The same "rewrite as standalone" step can handle both.

## Tech Stack (Python)

| Concern | Choice / candidates |
|---|---|
| Document parsing | `pypdf` / `pdfplumber`, plain text readers, regex for Q/A markers |
| Embeddings | **BGE English**: `BAAI/bge-base-en-v1.5` (768-dim, good balance of speed and quality). Upgrade to `bge-large-en-v1.5` if retrieval quality needs it. Run with `sentence-transformers`. For retrieval queries, add the BGE prefix `"Represent this sentence for searching relevant passages: "`; passages need no prefix |
| Reranking (optional) | `BAAI/bge-reranker-*` |
| Vector store | **FAISS** (`faiss-cpu`): `IndexFlatIP` on normalized BGE vectors (cosine similarity). Saved as `data/vectors/index.faiss`, plus `ids.json` that maps each row to a Q&A id |
| Keyword extraction | KeyBERT (can use the BGE model), YAKE |
| Entity & relation extraction | spaCy NER, and/or LLM-based extraction |
| Knowledge graph | **NetworkX**, local, saved as **GraphML** in `data/graph/` |
| LLM | **OpenAI** API through the official `openai` Python SDK |
| Config / secrets | `python-dotenv` loads `OPENAI_API_KEY` (and the model name) from `.env` |
| Orchestration (optional) | LlamaIndex (`PropertyGraphIndex`) or LangChain |
| Chat UI | **Streamlit** (`st.chat_message`, `st.chat_input`, `st.write_stream`) |
| Graph visualisation | pyvis (inside Streamlit), or open the GraphML file in Gephi / Cytoscape / yEd |

## Chat Interface

The goal is a **normal, Claude-like chat experience**:

- A single conversation view: user messages on one side, assistant messages on the other
- **Streaming** responses, shown token by token
- Markdown rendering (lists, bold, quotes)
- Multi-turn memory: follow-up questions use earlier turns
- **Sources** under each answer: book, Q&A id, and the question/answer it came from (expandable)
- A "New chat" button that clears the history
- (Optional) A sidebar with past conversations and a model selector for OpenAI models

Built with **Streamlit's chat elements**:

| Feature | Streamlit building block |
|---|---|
| Message bubbles | `st.chat_message("user" / "assistant")` |
| Input box pinned to the bottom | `st.chat_input("Ask about Hanuman...")` |
| Streaming answers | `st.write_stream(...)` on the OpenAI stream |
| Conversation memory | `st.session_state.messages` |
| Sources under each answer | `st.expander("Sources")` |
| New chat / settings | `st.sidebar` with a button and a model selector |

Sketch:
```python
import streamlit as st

st.title("Hanuman Q&A Chat")
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask about Hanuman..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        answer = st.write_stream(answer_stream(prompt, st.session_state.messages))  # retrieval + LLM
    st.session_state.messages.append({"role": "assistant", "content": answer})
```

Run with `streamlit run src/app.py`.

## OpenAI Configuration

`.env` (never committed):
```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=<model-name>
```

Usage sketch:
```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()  # reads OPENAI_API_KEY from the environment
resp = client.chat.completions.create(
    model=os.environ["OPENAI_MODEL"],
    messages=[{"role": "user", "content": "..."}],
    stream=True,
)
```

The LLM is used for three things: (1) rewriting dependent questions as standalone during ingestion, (2) extracting entities and relations for the graph, and (3) answering in chat. Each can use a different OpenAI model, for example a cheaper one for bulk extraction.

Embeddings are **not** made with OpenAI; they come from the local BGE model.

## Suggested Project Layout

```
hanuman_rag/
├── data/
│   ├── raw/              # the source book
│   ├── processed/        # ordered Q&A pairs (JSONL)
│   ├── graph/            # hanuman_kg.graphml
│   └── vectors/          # index.faiss + ids.json
├── src/
│   ├── ingest.py         # parse the book into ordered Q&A pairs
│   ├── context.py        # detect dependent questions, rewrite as standalone
│   ├── extract.py        # keyword / entity / relation extraction
│   ├── graph.py          # build, save and query the knowledge graph
│   ├── embed.py          # BGE embeddings + FAISS index
│   ├── retrieve.py       # hybrid graph + vector retrieval
│   ├── chat.py           # chat loop: history, query rewriting, answering
│   ├── llm.py            # OpenAI client (reads .env)
│   └── app.py            # Streamlit chat UI
├── research/
│   └── graph_schema.md   # notes and experiments on node/edge design
├── notebooks/
├── .env                  # OPENAI_API_KEY, OPENAI_MODEL (git-ignored)
├── .gitignore            # includes .env, data/vectors/, .claude/settings.local.json
├── requirements.txt
└── new.md                # this file
```

## Data Model (draft)

**Q&A record**
```json
{
  "id": "q042",
  "seq": 42,
  "prev_id": "q041",
  "page": 57,
  "question": "What did he do after that?",
  "answer": "...",
  "depends_on_previous": true,
  "standalone_question": "What did the devotee do after seeing Hanuman at the temple?",
  "keywords": [],
  "entities": []
}
```

## Graph Storage: GraphML

The graph is saved as **GraphML**, the most widely supported standard format for graphs. It is XML-based, built into NetworkX, and opens directly in Gephi, Cytoscape and yEd.

```python
import networkx as nx
nx.write_graphml(G, "data/graph/hanuman_kg.graphml")
G = nx.read_graphml("data/graph/hanuman_kg.graphml")
```

GraphML limitation: node and edge attributes must be **simple values** (str, int, float, bool). Lists and dicts (for example `keywords` or `source_ids`) must be saved as JSON strings and decoded after loading. Embeddings are **not** stored in the graph; they live in the vector store and are linked by node id.

## Research Topic: Graph Schema

The **node types and relationship types are open research questions**. Nothing below is final; they are hypotheses to test.

**Candidate node types**
- Q&A pair (passage node)
- Entity: person, place, event, scripture, practice
- Concept / keyword / theme
- Chapter or section (if the book has them)

**Candidate relationship types**
- Structural: `NEXT`, `FOLLOWS_UP` (question dependency), `IN_CHAPTER`
- Content: `MENTIONS`, `ABOUT`
- Semantic: `RELATED_TO`, `EXPERIENCED_BY`, `OCCURS_AT`, `CO_OCCURS_WITH`

**Approaches to compare**
1. **Keyword co-occurrence graph:** keywords become nodes, and an edge connects keywords that appear in the same Q&A. Simple, needs no schema, works as a baseline.
2. **Predefined schema:** extract entities and relations into a fixed set of types.
3. **Schema-free LLM extraction:** let the LLM propose (subject, relation, object) triples, then group similar relation types together.
4. **Hybrid:** fixed structural edges plus whatever content edges are discovered.

**How to evaluate**
- Build a small test set of questions with known answers, including follow-up questions.
- Compare: vector-only retrieval vs. graph-only vs. hybrid.
- Metrics: retrieval recall@k, answer faithfulness and correctness, and how the graph performs on multi-hop and follow-up questions.

## Open Questions

- Which OpenAI model(s) for chat answers, and which for bulk extraction?
- What file type is the book (`.txt`, digital PDF, scanned PDF)? This decides whether we need PDF extraction or OCR before the `Q`/`A` parsing.
- Does the book have chapters or sections worth keeping as structure?
