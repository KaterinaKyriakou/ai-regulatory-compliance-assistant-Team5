"""
llm_judge.py  —  LLM-AS-JUDGE EVALUATION  (relevance + faithfulness, 0..5)
=========================================================================

Mirrors the logic of ``examples/evaluation/llm_as_judge.py``: a *judge* LLM
scores a model answer for relevance and (when context is provided) faithfulness,
returning strict JSON validated by the :class:`JudgeResult` schema. Conservative
by design — when context is present, an unsupported claim should cost points.

The only adaptation to this project: the judge is our own Azure OpenAI chat model
(reused via ``AzureOpenAIChatLLM.client``) instead of the course ``LlmFactory``.
"""

from __future__ import annotations

import json
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

# Keep the judge system prompt stable for repeatability.
JUDGE_SYSTEM = """You are a strict automated evaluator for LLM outputs.

You will receive:
- question
- context (may be empty)
- model_answer

Your job:
1) Relevance: does the answer address the question?
2) Faithfulness: if context is provided, does the answer ONLY contain claims supported by the context?
   - If context is empty, mark faithfulness as "N/A" and score as null.
3) Provide clear reasons. Be conservative.

Return a JSON object that matches the given schema exactly.
Do not add extra keys.
"""

# Pass/fail thresholds (same defaults as the course example).
RELEVANCE_MIN = 4
FAITHFULNESS_MIN = 4


class JudgeResult(BaseModel):
    """Strict schema for a single judged answer (validated from the LLM's JSON)."""

    relevance_score: int = Field(..., ge=0, le=5, description="0-5 relevance score")
    relevance_reason: str
    faithfulness_score: Optional[int] = Field(
        None, ge=0, le=5, description="0-5 faithfulness score; null if no context"
    )
    faithfulness_reason: str
    overall_pass: bool = Field(..., description="True if meets threshold criteria")


_judge = None  # cached judge model (built on first use)


def _get_judge():
    """Return the project's Azure OpenAI chat model to act as the judge (cached)."""
    global _judge
    if _judge is None:
        from src.team5Rag.llm.llm import AzureOpenAIChatLLM

        # Reuse the configured chat model (the underlying LangChain client exposes
        # .invoke([...messages]).content — exactly what the judge needs).
        _judge = AzureOpenAIChatLLM().client
    return _judge


def judge_answer(question: str, context: str, model_answer: str) -> JudgeResult:
    """Ask the judge LLM to score one answer; parse its JSON into a JudgeResult.

    ``context`` is the material faithfulness is judged against (here, the chunks
    the RAG retrieved). When it is empty, faithfulness is reported as ``None`` and
    ignored for pass/fail — relevance alone decides.
    """
    judge_user = f"""Evaluate this model output.

question:
{question}

context:
{context if context else "(none)"}

model_answer:
{model_answer}

Evaluation rules:
- relevance_score: 0..5
- relevance_reason: Short justification for the given relevance score
- faithfulness_score: 0..5 if context is non-empty, else null
- faithfulness_reason: Short justification for the given faithfulness score
- overall_pass: has the following criteria:
  - relevance_score >= {RELEVANCE_MIN}
  - if context non-empty: faithfulness_score >= {FAITHFULNESS_MIN}
  - if context empty: ignore faithfulness for pass/fail

Return ONLY valid JSON matching schema.
do not add extra commentary or keys.
do not use fencepost formatting. Return raw JSON.
"""
    messages = [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=judge_user)]
    raw = _get_judge().invoke(messages).content.strip()

    # Defensive JSON parse: some models wrap output in ```json ... ``` fences.
    raw_clean = raw
    if raw_clean.startswith("```"):
        raw_clean = raw_clean.strip("`")
        raw_clean = raw_clean.replace("json", "", 1).strip()

    faithfulness_required = bool(context.strip())
    try:
        parsed = json.loads(raw_clean)
    except Exception as e:  # noqa: BLE001 - a bad judge response must not crash the run
        return JudgeResult(
            relevance_score=0,
            relevance_reason=f"Judge output was not valid JSON. Error: {e}. Raw: {raw[:500]}",
            faithfulness_score=None if not faithfulness_required else 0,
            faithfulness_reason="Invalid judge JSON output.",
            overall_pass=False,
        )

    # Normalise faithfulness for the empty-context case (the prompt does not ask
    # the judge to do this, so we enforce it here).
    if not faithfulness_required:
        parsed["faithfulness_score"] = None
        if not parsed.get("faithfulness_reason"):
            parsed["faithfulness_reason"] = "N/A (no context provided)."

    # Validate strictly against the schema.
    try:
        return JudgeResult(**parsed)
    except Exception as e:  # noqa: BLE001 - schema drift must degrade, not crash
        return JudgeResult(
            relevance_score=0,
            relevance_reason=f"Judge JSON failed schema validation: {e}. Parsed: {parsed}",
            faithfulness_score=None if not faithfulness_required else 0,
            faithfulness_reason="Schema validation failed.",
            overall_pass=False,
        )
