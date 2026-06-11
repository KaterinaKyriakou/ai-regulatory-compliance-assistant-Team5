"""
team5Rag.evaluation  —  OFFLINE RAG EVALUATION
==============================================

Measures how good the system's answers are, using the same logic as the course
evaluation examples (``examples/evaluation``), pointed at *this* project's RAG:

  * :mod:`metrics`   — cheap heuristic scores (faithfulness via string similarity,
    relevance via query-term overlap).
  * :mod:`llm_judge` — an LLM-as-judge that scores relevance + faithfulness 0..5
    and returns a strict, schema-validated verdict.
  * :mod:`dataset`   — loads a golden (question, expected) JSONL dataset.
  * :mod:`run_eval`  — runs the whole pipeline: dataset -> our ``rag.answer`` (the
    system under test) -> heuristic + judge scores -> aggregate summary + artifacts.

Run from the repo root::

    uv run python -m src.team5Rag.evaluation.run_eval
"""
