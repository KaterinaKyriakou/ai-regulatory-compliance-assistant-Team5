"""
metrics.py  —  HEURISTIC EVALUATION METRICS  (faithfulness + relevance)
=======================================================================

Lightweight, dependency-free scoring lifted verbatim (in logic) from the course
example ``examples/evaluation/basic_faithfulness_relevance_test.py``. These are
*proxies*, not ground truth — an easy, deterministic first pass:

  * **faithfulness** — string similarity (``difflib.SequenceMatcher``) of the
    answer vs a known-good reference answer. A BLEU-ish overlap: "did the answer
    stay close to the reference text?" Real faithfulness ≠ string similarity, but
    similarity is a useful beginner proxy (the LLM-as-judge in ``llm_judge.py``
    does the grounded version).
  * **relevance** — fraction of the query's words that appear in the answer:
    "did the answer address the question that was asked?"
"""

from __future__ import annotations

from difflib import SequenceMatcher


def evaluate_faithfulness(output: str, reference: str) -> float:
    """Faithfulness proxy: string similarity of the answer to a reference (0..1).

    > 0.90–0.95 is the rough "good" bar — at 0.80, ~1 in 5 facts has drifted.
    """
    return SequenceMatcher(None, output, reference).ratio()


def evaluate_relevance(output: str, query: str) -> float:
    """Relevance proxy: fraction of query terms present in the answer (0..1).

    > 0.70–0.80 is the rough "good" bar. Weakness: synonyms/wording changes are
    invisible to a pure word-overlap measure.
    """
    query_terms = set(query.split())
    if not query_terms:
        return 0.0
    output_terms = set(output.split())
    return len(query_terms.intersection(output_terms)) / len(query_terms)
