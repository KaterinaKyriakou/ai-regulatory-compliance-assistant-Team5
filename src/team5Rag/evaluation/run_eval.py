"""
run_eval.py  —  RAG EVALUATION PIPELINE  (offline)
==================================================

Combines the course evaluation building blocks against THIS system's RAG:

    dataset (golden Q&A)  ->  our RAG (rag.answer = system under test)
        ->  heuristic metrics (metrics.py)  +  LLM-as-judge (llm_judge.py)
            ->  per-case scores + an aggregate summary  ->  CSV + JSON artifacts

Mirrors ``examples/evaluation/llm_as_judge.py`` + ``final.py``, but the "system
under test" is our retrieval-augmented answer (``rag.answer``), and the judge's
"context" is the chunks the RAG actually retrieved — so faithfulness is scored
against what the system really grounded its answer on.

Run from the repo root::

    uv run python -m src.team5Rag.evaluation.run_eval
    uv run python -m src.team5Rag.evaluation.run_eval --dataset data/eval/eval_dataset.jsonl --k 5
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time

from src.team5Rag.evaluation.dataset import load_jsonl
from src.team5Rag.evaluation.llm_judge import judge_answer
from src.team5Rag.evaluation.metrics import evaluate_faithfulness, evaluate_relevance

logger = logging.getLogger(__name__)

_DEFAULT_DATASET = "data/eval/eval_dataset.jsonl"
_OUTPUT_DIR = "data/eval_outputs"


def _context_from_chunks(chunks_used: list[dict]) -> str:
    """Build the judge's 'context' from the chunks the RAG retrieved.

    ``rag.answer`` returns each retrieved chunk's snippet under ``chunks_used``;
    join them into one block so faithfulness is judged against the same evidence
    the system used to answer.
    """
    return "\n\n---\n\n".join((c.get("snippet") or "") for c in chunks_used if c.get("snippet"))


def run_pipeline(dataset_path: str, k: int = 5) -> tuple[list[dict], dict]:
    """Run every eval case through our RAG, score it, and aggregate a summary."""
    # Imported here (not at module load) so importing this module is cheap and
    # the heavy Azure/Search clients are only built when an eval actually runs.
    from src.team5Rag.aisearch.rag import answer as rag_answer

    cases = load_jsonl(dataset_path)
    rows: list[dict] = []
    t0 = time.time()

    for case in cases:
        result = rag_answer(case.question, k=k)
        model_answer = result["answer"]
        context = _context_from_chunks(result.get("chunks_used", []))

        # Heuristic metrics (cheap, deterministic) — faithfulness only if we have
        # a reference answer to compare against.
        heuristic_faithfulness = evaluate_faithfulness(model_answer, case.expected) if case.expected else None
        heuristic_relevance = evaluate_relevance(model_answer, case.question)

        # LLM-as-judge (0..5 + pass/fail); faithfulness judged vs retrieved context.
        verdict = judge_answer(case.question, context, model_answer)

        rows.append(
            {
                "id": case.id,
                "question": case.question,
                "expected": case.expected,
                "model_answer": model_answer,
                "context_present": bool(context.strip()),
                "heuristic_faithfulness": heuristic_faithfulness,
                "heuristic_relevance": heuristic_relevance,
                "relevance_score": verdict.relevance_score,
                "relevance_reason": verdict.relevance_reason,
                "faithfulness_score": verdict.faithfulness_score,
                "faithfulness_reason": verdict.faithfulness_reason,
                "overall_pass": verdict.overall_pass,
            }
        )
        logger.info(
            "Evaluated %s: pass=%s relevance=%s faithfulness=%s",
            case.id, verdict.overall_pass, verdict.relevance_score, verdict.faithfulness_score,
        )

    summary = _summarize(rows, dataset_path, round(time.time() - t0, 3))
    return rows, summary


def _summarize(rows: list[dict], dataset_path: str, duration_sec: float) -> dict:
    """Aggregate per-case rows into headline metrics (same logic as the example)."""
    n = len(rows)
    faith_scores = [
        r["faithfulness_score"] for r in rows
        if r["context_present"] and r["faithfulness_score"] is not None
    ]
    return {
        "dataset": dataset_path,
        "num_cases": n,
        "pass_rate": (sum(1 for r in rows if r["overall_pass"]) / n) if n else 0.0,
        "avg_relevance": (sum(r["relevance_score"] for r in rows) / n) if n else 0.0,
        "avg_faithfulness_over_context": (sum(faith_scores) / len(faith_scores)) if faith_scores else None,
        "avg_heuristic_relevance": (sum(r["heuristic_relevance"] for r in rows) / n) if n else 0.0,
        "duration_sec": duration_sec,
        # ~ is NOT: collect the ids of the cases that did not pass.
        "failed_cases": [r["id"] for r in rows if not r["overall_pass"]],
    }


def _save_artifacts(rows: list[dict], summary: dict) -> None:
    """Persist per-case results (JSON + CSV) and the summary (JSON)."""
    os.makedirs(_OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(_OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(_OUTPUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if rows:
        # CSV via the stdlib (no pandas dependency); index=False equivalent.
        with open(os.path.join(_OUTPUT_DIR, "results.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description="Offline RAG evaluation (heuristic + LLM-as-judge)")
    parser.add_argument("--dataset", default=_DEFAULT_DATASET, help="Path to a JSONL eval dataset.")
    parser.add_argument("--k", type=int, default=5, help="Top-k chunks to retrieve per question.")
    args = parser.parse_args(argv)

    rows, summary = run_pipeline(args.dataset, k=args.k)
    _save_artifacts(rows, summary)

    print("\n=== EVALUATION SUMMARY ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nTop failures:")
    fails = [r for r in rows if not r["overall_pass"]]
    if fails:
        for r in fails:
            print(f"  - {r['id']}: relevance={r['relevance_score']} faithfulness={r['faithfulness_score']}")
    else:
        print("  (none)")


if __name__ == "__main__":
    main()
