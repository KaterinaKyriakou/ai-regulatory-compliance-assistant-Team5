"""
api.py  —  API & APPLICATION LAYER  (FastAPI)
=============================================
A small REST API around the RAG pipeline, built with FastAPI.
It exposes a few endpoints and also serves the simple web page in web/index.html.

The two functions it is built on live in their own modules:
    answer_question  ->  rag/rag_pipeline.py
    search           ->  storage/store.py

Run it from the repository root with:

   uv run uvicorn src.team5Rag.api.api:app --reload

Then open http://localhost:8000  (web UI)
or     http://localhost:8000/docs (auto-generated Swagger documentation).

Note: the components read Azure settings at import time, so a .env with your
Azure OpenAI credentials must exist before the server can start.
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src.team5Rag.rag.rag_pipeline import answer_question, BACKEND
from src.team5Rag.storage.store import search

# The web UI lives at src/team5Rag/web/index.html.
# This file is src/team5Rag/api/api.py, so its parent's parent is src/team5Rag.
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(
    title="EU Regulatory Compliance Assistant",
    description="Ask natural-language questions about EU financial regulations.",
    version="0.1.0",
)

# Allow the browser page to call the API from anywhere.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """Quick check that the API is up (used by the web UI)."""
    return {"status": "ok", "backend": BACKEND}


@app.get("/ask")
def ask(question: str, top_k: int | None = None):
    """Main endpoint: ask a question, get a grounded answer + citations."""
    try:
        return answer_question(question, top_k=top_k)
    except Exception as exc:  # surface pipeline/Azure errors as 500s
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/search")
def search_endpoint(query: str, top_k: int = 4):
    """Retrieval only: return the raw chunks that match a query (no answer)."""
    try:
        results = search(query, top_k=top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "query": query,
        "results": [
            {
                "title": r["metadata"].get("regulation_title")
                or r["metadata"].get("source_file"),
                "chunk_id": r["chunk_id"],
                "text": r["content"],
            }
            for r in results
        ],
    }


@app.get("/")
def home():
    """Serve the simple web UI at the root URL."""
    return FileResponse(WEB_DIR / "index.html")
