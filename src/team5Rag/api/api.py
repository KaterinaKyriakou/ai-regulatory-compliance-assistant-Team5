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

import logging
import threading
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.team5Rag.rag.rag_pipeline import answer_question
from src.team5Rag.storage.store import search

# Azure AI Search serving layer (the production retrieval/RAG path). Imported via
# the same `src.team5Rag.*` root the rest of the app uses so the whole serving
# tree is a single module identity. (The team5Rag.databricks.* package keeps its
# own root because it also runs standalone as a wheel / job.)
from src.team5Rag.aisearch.rag import answer as rag_answer
from team5Rag.databricks import config as dbx_config

logger = logging.getLogger(__name__)
# Azure SDK logs every HTTP request at INFO; quiet it so app logs stay readable.
logging.getLogger("azure").setLevel(logging.WARNING)

# The web UI lives at src/team5Rag/web/index.html.
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(
    title="EU Regulatory Compliance Assistant",
    description="Ask natural-language questions about EU financial regulations.",
    version="0.1.0",
)

# Allow the browser page to call the API from anywhere.
# CORS: allow the browser UI (index.html) to call the API from any origin so it
# works whether opened from the server, a file://, or a different host/port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request models ----------------------------------------------------------
class QueryRequest(BaseModel):
    """Body for POST /query.

    Bounds are enforced here so bad input returns a clean 422 instead of being
    forwarded to Azure (an unbounded/negative ``k`` is a cost / error vector).
    """

    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=20)


class IngestRequest(BaseModel):
    """Body for POST /ingest.

    ``source_dir`` is a local directory of already-downloaded documents (the
    brief's "download locally, then send to Databricks" path). When omitted, the
    configured default sources are used.
    """

    source_dir: str | None = None
    push_to_index: bool = True


# --- Background ingestion state ----------------------------------------------
# /ingest runs the heavy medallion pipeline off the request thread; this tracks
# its progress so /health and the /ingest response can report status.
_ingest_state: dict = {"running": False, "last_summary": None, "last_error": None}
# Guards the check-then-set on `running` so two near-simultaneous /ingest calls
# can't both pass the guard and launch duplicate pipelines.
_ingest_lock = threading.Lock()


def _run_ingest(source_dir: str | None, push_to_index: bool) -> None:
    """Background worker: run Bronze->Silver->Gold (+ optional index push).

    ``running`` is set True synchronously by the request handler (under the lock)
    before this is scheduled; here we only clear it in ``finally``.
    """
    _ingest_state["last_error"] = None
    try:
        from team5Rag.databricks import run_pipeline
        from team5Rag.databricks.sources import sources_from_directory

        sources = sources_from_directory(source_dir) if source_dir else None
        summary = run_pipeline.run(distributed=False, sources=sources, push_to_index=push_to_index)
        _ingest_state["last_summary"] = summary
        logger.info("Ingest complete: %s", summary)
    except Exception as exc:  # noqa: BLE001 - surface the failure via state
        _ingest_state["last_error"] = str(exc)
        logger.exception("Ingest failed")
    finally:
        _ingest_state["running"] = False


# --- Health checks -----------------------------------------------------------
def _check_azure_ai_search() -> dict:
    """Live check: can we reach the team5 index and how many docs does it hold?"""
    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient

        if not dbx_config.AI_SEARCH_API_KEY:
            return {"status": "unconfigured", "detail": "AI_SEARCH_API_KEY not set"}
        client = SearchClient(
            endpoint=dbx_config.AI_SEARCH_ENDPOINT,
            index_name=dbx_config.AI_SEARCH_INDEX,
            credential=AzureKeyCredential(dbx_config.AI_SEARCH_API_KEY),
        )
        return {"status": "ok", "index": dbx_config.AI_SEARCH_INDEX, "document_count": client.get_document_count()}
    except Exception:  # noqa: BLE001 - log server-side, don't leak backend errors
        logger.exception("Azure AI Search health check failed")
        return {"status": "error", "detail": "unreachable"}


def _check_llm() -> dict:
    """Config check: are the Azure OpenAI credentials present? (no paid call)."""
    if dbx_config.AZURE_OPENAI_API_KEY and dbx_config.AZURE_OPENAI_ENDPOINT:
        return {"status": "ok", "endpoint": dbx_config.AZURE_OPENAI_ENDPOINT, "deployment": "gpt-4.1"}
    return {"status": "unconfigured", "detail": "AZURE_OPENAI_API_KEY/ENDPOINT not set"}


def _check_databricks() -> dict:
    """Config check: is a databricks-connect profile configured? (no live connect)."""
    profile = dbx_config.DATABRICKS_PROFILE
    cfg = Path.home() / ".databrickscfg"
    if cfg.exists():
        return {"status": "ok", "profile": profile, "catalog": dbx_config.CATALOG, "schema": dbx_config.SCHEMA}
    return {"status": "unconfigured", "detail": "~/.databrickscfg not found"}


@app.get("/health")
def health():
    """System status: Databricks, Azure AI Search, and LLM connectivity.

    Azure AI Search is a *live* check (document count); LLM and Databricks are
    config-presence checks (kept fast and free — no model calls / cluster spin-up).
    """
    components = {
        "azure_ai_search": _check_azure_ai_search(),
        "llm": _check_llm(),
        "databricks": _check_databricks(),
    }
    # Serving /query needs only AI Search + the LLM; Databricks is required just
    # for /ingest, so a merely-unconfigured Databricks must not show "degraded".
    serving_ok = (
        components["azure_ai_search"].get("status") == "ok"
        and components["llm"].get("status") == "ok"
    )
    overall = "ok" if serving_ok else "degraded"
    return {
        "status": overall,
        "backend": "azure-ai-search",
        "components": components,
        "ingest": _ingest_state,
    }


@app.post("/query")
def query(request: QueryRequest):
    """Main RAG endpoint: hybrid-retrieve + grounded answer + citations.

    Returns {answer, citations, chunks_used} (plus the echoed question).
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="`question` must not be blank.")
    try:
        return rag_answer(request.question, k=request.k)
    except Exception:  # log full detail server-side, return a generic client message
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Internal error while answering the query.")


@app.post("/ingest")
def ingest(request: IngestRequest, background_tasks: BackgroundTasks):
    """Trigger the full pipeline: ingest -> Bronze -> Silver -> Gold -> index.

    Runs in the background (the pipeline is heavy: Spark + embeddings + upload),
    returning immediately. Poll GET /health -> ingest for progress/result.
    """
    from team5Rag.databricks.sources import sources_from_directory

    # Default to the local drop-folder (data/ingest) when no path is given.
    source_dir = request.source_dir or dbx_config.INGEST_DIR

    # Validate up-front so the caller gets immediate feedback instead of a
    # silent background run that ingests nothing.
    try:
        found = sources_from_directory(source_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Ingestion folder not found: {source_dir}")
    if not found:
        raise HTTPException(
            status_code=400,
            detail=f"No supported documents (pdf/docx/html/json/xml) found in {source_dir}.",
        )

    # Claim the slot synchronously under the lock (the background task only runs
    # after this returns, so setting `running` inside it would race).
    with _ingest_lock:
        if _ingest_state["running"]:
            raise HTTPException(status_code=409, detail="An ingestion is already running.")
        _ingest_state["running"] = True
    background_tasks.add_task(_run_ingest, source_dir, request.push_to_index)
    return {
        "status": "started",
        "message": "Medallion pipeline started in the background. Poll /health for progress.",
        "source_dir": source_dir,
        "documents_found": len(found),
        "push_to_index": request.push_to_index,
    }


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
