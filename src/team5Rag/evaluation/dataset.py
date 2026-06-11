"""
dataset.py  —  EVALUATION DATASET LOADING  (golden / ground-truth cases)
=======================================================================

An :class:`EvalCase` is one ``(question, optional context, expected answer)``
row — the "golden dataset" the metrics score against. :func:`load_jsonl` reads
JSONL (one JSON object per line), mirroring the loader in
``examples/evaluation/llm_as_judge.py``.

For this RAG, ``context`` is usually left empty in the dataset — the system
retrieves it at eval time — and ``expected`` holds a short reference answer the
heuristic faithfulness metric compares against.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvalCase:
    id: str
    question: str
    context: str = ""
    expected: str = ""


def load_jsonl(path: str | Path) -> list[EvalCase]:
    """Load a JSONL eval dataset into a list of :class:`EvalCase` (blank lines skipped)."""
    cases: list[EvalCase] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cases.append(
                EvalCase(
                    id=str(obj.get("id")),
                    question=str(obj.get("question", "")),
                    context=str(obj.get("context", "")),
                    expected=str(obj.get("expected", "")),
                )
            )
    return cases
