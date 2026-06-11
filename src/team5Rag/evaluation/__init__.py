"""
team5Rag.evaluation — offline RAG evaluation.

metrics.py: heuristic faithfulness/relevance. llm_judge.py: LLM-as-judge (0..5).
dataset.py: golden JSONL loader. run_eval.py: the pipeline (rag.answer = system
under test) writing scores to data/eval_outputs/.

Run: uv run python -m src.team5Rag.evaluation.run_eval
"""
