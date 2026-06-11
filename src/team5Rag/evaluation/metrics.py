"""
metrics.py — heuristic evaluation metrics (cheap, deterministic proxies).

evaluate_faithfulness: string similarity (difflib.SequenceMatcher) of the answer
to a reference. evaluate_relevance: fraction of query terms present in the answer.
The grounded version of faithfulness is the LLM-as-judge in llm_judge.py.
"""

from __future__ import annotations

from difflib import SequenceMatcher


def evaluate_faithfulness(output: str, reference: str) -> float:
    """Faithfulness proxy: string similarity of the answer to a reference (0..1)."""
    return SequenceMatcher(None, output, reference).ratio()


def evaluate_relevance(output: str, query: str) -> float:
    """Relevance proxy: fraction of query terms present in the answer (0..1)."""
    query_terms = set(query.split())
    if not query_terms:
        return 0.0
    output_terms = set(output.split())
    return len(query_terms.intersection(output_terms)) / len(query_terms)
