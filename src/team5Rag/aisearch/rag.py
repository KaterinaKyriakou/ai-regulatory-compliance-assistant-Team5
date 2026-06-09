"""
rag.py  —  RAG CHAIN  (retrieve -> ground -> answer)
====================================================

The Retrieval-Augmented Generation chain that powers ``POST /query``:

    1. RETRIEVE  the top-k chunks for the question via hybrid_search().
    2. GROUND    build a numbered context block from those chunks + citations.
    3. ANSWER    call the project's already-configured LLM (AzureOpenAIChatLLM),
       whose system prompt forbids using anything outside the context.
    4. RETURN    {question, answer, citations, chunks_used}.

Grounding guarantees:
    * If retrieval returns nothing, we short-circuit with an explicit
      "insufficient information" answer and never call the LLM.
    * The LLM prompt itself (llm.py) is instructed to answer ONLY from the
      provided context and to say so when the answer is not present — so the
      model cannot silently hallucinate beyond the retrieved regulation text.
"""

from __future__ import annotations

import logging

from src.team5Rag.aisearch.search import hybrid_search

logger = logging.getLogger(__name__)

# Mirrors the fallback string in llm.py so an empty-retrieval answer reads the
# same as a model "not in context" answer.
INSUFFICIENT_CONTEXT = (
    "The provided documents do not contain sufficient information to answer this question."
)

_DEFAULT_K = 5
_llm = None  # cached AzureOpenAIChatLLM (built on first use)


def _get_llm():
    """Return the project's configured Azure OpenAI chat LLM (cached singleton)."""
    global _llm
    if _llm is None:
        # The already-configured project LLM (Azure OpenAI gpt-4.1 via LangChain).
        from src.team5Rag.llm.llm import AzureOpenAIChatLLM

        _llm = AzureOpenAIChatLLM()
    return _llm


def _build_context(hits: list[dict]) -> str:
    """Render retrieved chunks into a numbered, citeable context block."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        citation = hit["citation"]
        header = (
            f"[{i}] {citation.get('regulation_title') or 'Unknown regulation'}"
            f" — {citation.get('article') or 'General provisions'}"
            f" (Authority: {citation.get('issuing_authority') or 'n/a'},"
            f" Published: {citation.get('publication_date') or 'n/a'})"
        )
        blocks.append(f"{header}\n{hit.get('chunk_text') or ''}")
    return "\n\n---\n\n".join(blocks)


def _dedup_citations(hits: list[dict]) -> list[dict]:
    """Collapse duplicate citations (same regulation + article + source)."""
    seen: set[tuple] = set()
    citations: list[dict] = []
    for hit in hits:
        citation = hit["citation"]
        key = (citation.get("regulation_title"), citation.get("article"), citation.get("source_url"))
        if key in seen:
            continue
        seen.add(key)
        citations.append(citation)
    return citations


def answer(question: str, k: int = _DEFAULT_K) -> dict:
    """Answer a natural-language regulatory question, grounded in retrieved chunks.

    Returns ``{question, answer, citations, chunks_used}``:
      * ``answer``      - the grounded LLM response (or the insufficient-context
        message when nothing relevant was retrieved).
      * ``citations``   - deduplicated [{regulation_title, article, source_url,
        issuing_authority, publication_date}].
      * ``chunks_used`` - the retrieved chunks (id, score, metadata, snippet).
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")

    hits = hybrid_search(question, k=k)

    # Grounding guard: no retrieval -> no LLM call, explicit honest answer.
    if not hits:
        logger.info("No chunks retrieved for question %r; returning insufficient-context answer", question)
        return {"question": question, "answer": INSUFFICIENT_CONTEXT, "citations": [], "chunks_used": []}

    context = _build_context(hits)
    response = _get_llm().generate(question=question, context=context)

    return {
        "question": question,
        "answer": response,
        "citations": _dedup_citations(hits),
        "chunks_used": [
            {
                "chunk_id": hit.get("chunk_id"),
                "score": hit.get("score"),
                "regulation_title": hit.get("regulation_title"),
                "section_reference": hit.get("section_reference"),
                "source": hit.get("source"),
                "snippet": (hit.get("chunk_text") or "")[:240],
            }
            for hit in hits
        ],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "When must a personal data breach be notified under GDPR?"
    result = answer(q)
    print("\nQ:", result["question"])
    print("\nA:", result["answer"])
    print("\nCitations:")
    for c in result["citations"]:
        print(f"  - {c['regulation_title']} / {c.get('article')} -> {c.get('source_url')}")
