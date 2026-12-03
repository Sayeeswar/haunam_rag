"""Run end-to-end, reference-free RAGAS evaluations for four questions.

Run from the project root:
    .venv/Scripts/python.exe scripts/evaluate_ragas.py

Evaluation and answer generation use OpenAI; set OPENAI_API_KEY in .env.
Pass --question more than once to evaluate different questions.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import llm  # noqa: E402
import pipeline  # noqa: E402
import prompting  # noqa: E402
from retrieve import Retriever  # noqa: E402

DEFAULT_QUESTIONS = [
    "What is surrender?",
    "I find it difficult to follow Dharma because of my vices. "
    "Do my vices prevent me from following Dharma, and how should I handle "
    "trouble caused by others?",
    "How do I control the mind?",
    "How do mind, buddhi, chitta and ahamkar work together when a thought arises?",
]
OPENAI_MODEL = "gpt-4o-mini"
RAGAS_MODEL = "gpt-6.2-sol"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", action="append",
                        help="question to evaluate; repeat to evaluate multiple questions")
    parser.add_argument("-k", type=int, default=8, help="passages retrieved per question")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "ragas_scores.txt",
                        help="text file for the score table (default: data/ragas_scores.txt)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    llm.load_env()
    providers = llm.available_providers()
    if not any(provider.name == "openai" for provider in providers):
        raise SystemExit("OPENAI_API_KEY is required for answer generation and RAGAS evaluation.")
    candidates = [("openai", OPENAI_MODEL)]
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required in .env for RAGAS evaluation.")

    from datasets import Dataset
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, faithfulness

    judge_llm = LangchainLLMWrapper(ChatOpenAI(model=RAGAS_MODEL))
    judge_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=os.environ.get("RAGAS_EMBEDDING_MODEL",
                                              "text-embedding-3-small"))
    )

    questions = args.question or DEFAULT_QUESTIONS
    print("Loading the book index and preparing retrieval...", flush=True)
    retriever = Retriever()
    print(f"Starting evaluation for {len(questions)} question(s).", flush=True)
    samples = []
    for i, question in enumerate(questions, start=1):
        print(f"\n[{i}/{len(questions)}] {question}", flush=True)
        print("  Splitting the question...", flush=True)
        split = pipeline.split_question(question, [], candidates, fallback_query=question)
        print(f"  Retrieving context for {len(split.parts)} part(s)...", flush=True)
        parts = pipeline.retrieve_parts(
            lambda query, k: retriever.retrieve(query, k=k),
            split.parts,
            args.k,
        )
        print("  Drafting the answer...", flush=True)
        pipeline.draft_parts(parts, candidates)
        drafts = pipeline.drafted(parts)
        print("  Polishing the answer...", flush=True)
        answer = llm.complete_chat(
            prompting.build_polish_messages(split.corrected, drafts), candidates
        )
        if not answer:
            answer = prompting.join_drafts(drafts)

        sources = pipeline.merge_sources(parts)
        contexts = [prompting.format_passage(source) for source in sources]
        if not contexts:
            raise SystemExit(f"Retrieval returned no contexts for question: {question}")
        samples.append({"question": question, "answer": answer, "contexts": contexts,
                        "sources": sources})

    print(f"\nRunning RAGAS faithfulness and answer-relevancy checks "
          f"with {RAGAS_MODEL} on {len(samples)} sample(s)...", flush=True)
    dataset = Dataset.from_dict({
        "question": [sample["question"] for sample in samples],
        "answer": [sample["answer"] for sample in samples],
        "contexts": [sample["contexts"] for sample in samples],
    })
    metric_columns = ["faithfulness", "answer_relevancy"]
    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=True,
    )
    score_frame = scores.to_pandas()
    missing_columns = [column for column in metric_columns
                       if column not in score_frame.columns]
    if missing_columns:
        raise RuntimeError(
            f"RAGAS result is missing score columns {missing_columns}; "
            f"available columns: {list(score_frame.columns)}"
        )
    nan_columns = [column for column in metric_columns
                   if score_frame[column].isna().any()]
    if nan_columns:
        raise RuntimeError(
            f"RAGAS returned NaN for {nan_columns} using judge model {RAGAS_MODEL}; "
            "check the evaluator model ID, API access, and preceding error output."
        )
    score_table = score_frame[metric_columns].to_string(index=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(score_table + "\n", encoding="utf-8")
    print("\nRAGAS scores:")
    print(score_table)
    print(f"\nScore table saved to {args.output}")


if __name__ == "__main__":
    main()
