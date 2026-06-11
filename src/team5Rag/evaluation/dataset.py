"""
dataset.py — evaluation dataset loading.

An EvalCase is one (question, optional context, expected answer) golden row.
load_jsonl reads JSONL (one JSON object per line).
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
    """Load a JSONL eval dataset into EvalCase objects (blank lines skipped)."""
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
