# AI Regulatory Compliance Assistant — Team 5

> Get Trained Get Hired · Accenture Code.Hub

A Retrieval-Augmented Generation (RAG) assistant that answers natural-language
questions about **EU financial regulations** (GDPR, DORA, MiFID II, PSD2, AML…)
and backs every answer with **citations** to the source regulation. If the answer
isn't in the documents, it says so instead of inventing one.

## What we use

- **Databricks + Delta Lake (PySpark)** — the medallion ingestion pipeline
  (Bronze → Silver → Gold) under Unity Catalog (`accenture2026dbcks.team5`).
- **Azure OpenAI** — `text-embedding-3-small` (1536-dim vectors) + `gpt-4.1` (answers).
- **Azure AI Search** — the `team5` index; hybrid (vector + keyword) retrieval.
- **FastAPI** — the `/query` + `/health` API behind the single-file web UI.
- **uv** — Python dependency / environment manager.
- **Docker** — containerized API (`docker/`).

**How it works (one line):** download regulations → the Databricks pipeline parses,
chunks, and embeds them → pushes to Azure AI Search → the API retrieves the top
chunks and an LLM writes a grounded, cited answer.

## Prerequisites

- Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/) — run `uv sync` to install deps.
- A `.env` in the repo root — copy the template and fill in your secrets:
  `cp .env.example .env`. Keep values **unquoted**.
- For ingestion: the Databricks CLI logged in — `databricks auth login -p train16`.
- Docker Desktop — only if you run the container.

## Run it

**1. Ingest documents** *(host — builds the Azure AI Search index; skip if it's already populated)*
```bash
# put PDFs in data/ingest first (download them in a browser — EUR-Lex blocks bots)
uv run python -m team5Rag.databricks.run_pipeline --download --driver --index
```

**2. Serve the app** *(pick one)*
```bash
# A) directly on the host
uv run uvicorn src.team5Rag.api.api:app --reload          # → http://localhost:8000

# B) in Docker
docker compose -f docker/docker-compose.yml up -d --build  # → http://localhost:4000
```
Open the URL and ask a question. (Stop Docker with `docker compose -f docker/docker-compose.yml down`.)

**3. (Optional) Evaluate answer quality** *(offline)*
```bash
uv run python -m src.team5Rag.evaluation.run_eval          # → data/eval_outputs/
```

## Good to know

- **Chunking strategy is a toggle:** `TEAM5_SEMANTIC_CHUNKING=true` (semantic) or
  `false` (recursive, the default) in `.env`.
- **`/ingest` runs on the host, not in the container** — it needs an interactive
  Databricks login. `/query` and `/health` work everywhere.
