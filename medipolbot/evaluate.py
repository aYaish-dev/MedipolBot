from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from medipolbot.config import get_config
from medipolbot.rag import MedipolBot, focused_excerpt


def serialize_sources(sources: list[dict]) -> str:
    return " | ".join(f"S{item['label']}: {item['title']} ({item['url']})" for item in sources)


def serialize_contexts(question: str, documents: list) -> str:
    contexts = [
        {
            "label": f"S{index}",
            "title": document.metadata.get("title", ""),
            "url": document.metadata.get("url", ""),
            "context": focused_excerpt(question, document.page_content),
        }
        for index, document in enumerate(documents, start=1)
    ]
    return json.dumps(contexts, ensure_ascii=False)


def needs_manual_review(answer: str) -> str:
    lowered = answer.lower()
    if "could not find this information" in lowered or "not found" in lowered:
        return "not_found_response"
    if "[s" not in lowered:
        return "missing_citation_review"
    return "manual_review_required"


def evaluate_questions(questions_path: Path, index_dir: Path, out_path: Path, limit: int | None, top_k: int) -> pd.DataFrame:
    cfg = get_config()
    questions = pd.read_csv(questions_path)
    if limit:
        questions = questions.head(limit)

    bot = MedipolBot.load(index_dir=index_dir, embedding_model=cfg.embedding_model, llm_model=cfg.ollama_model)
    rows: list[dict] = []

    for number, row in questions.iterrows():
        question = str(row["question"]).strip()
        print(f"[{len(rows) + 1}/{len(questions)}] {question}")
        rag_result = bot.ask(question, top_k=top_k)
        baseline_answer = bot.answer_without_retrieval(question)

        rows.append(
            {
                "id": row.get("id", number + 1),
                "category": row.get("category", ""),
                "question": question,
                "expected_source_hint": row.get("expected_source_hint", ""),
                "rag_answer": rag_result.answer,
                "rag_sources": serialize_sources(rag_result.sources),
                "rag_contexts": serialize_contexts(question, rag_result.documents),
                "baseline_answer": baseline_answer,
                "manual_correctness_notes": "",
                "hallucination_flag": needs_manual_review(rag_result.answer),
            }
        )

    results = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path, index=False, encoding="utf-8")
    return results


def try_ragas(results: pd.DataFrame, out_path: Path) -> None:
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        try:
            from ragas.metrics import answer_relevancy, context_precision, faithfulness

            metrics = [faithfulness, answer_relevancy, context_precision]
        except ImportError:
            from ragas.metrics import ContextPrecision, Faithfulness, ResponseRelevancy

            metrics = [Faithfulness(), ResponseRelevancy(), ContextPrecision()]

        dataset = Dataset.from_dict(
            {
                "question": results["question"].tolist(),
                "answer": results["rag_answer"].tolist(),
                "contexts": [
                    [item["context"] for item in json.loads(value)] if value else []
                    for value in results["rag_contexts"].tolist()
                ],
            }
        )
        ragas_result = ragas_evaluate(dataset, metrics=metrics)
        ragas_frame = ragas_result.to_pandas()
        ragas_out = out_path.with_name(out_path.stem + "_ragas.csv")
        ragas_frame.to_csv(ragas_out, index=False, encoding="utf-8")
        print(f"saved RAGAS scores: {ragas_out}")
    except Exception as exc:
        error_out = out_path.with_name(out_path.stem + "_ragas_error.txt")
        error_out.write_text(str(exc), encoding="utf-8")
        print(f"RAGAS skipped: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MedipolBot against a vanilla Ollama baseline.")
    parser.add_argument("--questions", default="evaluation/questions.csv", type=Path)
    parser.add_argument("--out", default="evaluation/results/results.csv", type=Path)
    parser.add_argument("--index-dir", default="data/index", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ragas", action="store_true", help="Attempt RAGAS metrics and save a separate score file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_questions(
        questions_path=args.questions,
        index_dir=args.index_dir,
        out_path=args.out,
        limit=args.limit,
        top_k=args.top_k,
    )
    print(f"saved evaluation results: {args.out}")
    if args.ragas:
        try_ragas(results, args.out)


if __name__ == "__main__":
    main()
