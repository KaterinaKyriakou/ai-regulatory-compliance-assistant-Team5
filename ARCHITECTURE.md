# Architecture — AI-Powered Regulatory Compliance Assistant (Team 5)

> A guide for someone who has never seen this codebase. It explains what the
> system does, how the pieces fit together, and exactly how to run it.

---

## Section 1 — Project Overview

### What this system does (plain English)

This system answers natural-language questions about **EU financial
regulations** (GDPR, DORA, MiFID II, PSD2, AML, …) and backs every answer with
**citations to the source regulation**. It ingests official regulatory PDFs,
breaks them into searchable chunks, turns those chunks into vector embeddings,
and serves grounded answers through a web UI — if the answer isn't in the
source documents, it says so rather than inventing one.

### Who uses it and why

- **Compliance officers, legal teams, and analysts** at EU financial
  institutions who need fast, traceable answers ("When must a data breach be
  notified?") without manually searching hundreds of pages of legislation.
- The answers are **grounded and cited**, so they're suitable as a starting
  point for compliance decisions (with a human in the loop).

### Key technologies (and why each is here)

| Technology | Why it's here |
|---|---|
| **Databricks + Delta Lake (PySpark)** | Runs the data-processing pipeline in the cloud and stores each stage as a versioned Delta table (the medallion architecture). |
| **Unity Catalog** | Governs the catalog/schema/table/volume namespace (`accenture2026dbcks.team5.*`). |
| **Azure OpenAI** | `text-embedding-3-small` turns text into 1536-dim vectors; `gpt-4.1` generates the grounded answers. |
| **Azure AI Search** | Stores the embedded chunks and serves **vector + hybrid retrieval** (the `team5` index). |
| **FastAPI** | The HTTP API layer (`/query`, `/health`, `/ingest`) the UI calls. |
| **PyMuPDF (`fitz`) + LangChain text splitters** | Parse PDF/DOCX/HTML bytes and chunk regulatory text (section-aware + recursive). |
| **databricks-connect / databricks-sdk** | Lets the pipeline run against the live Databricks workspace from a laptop or a server. |
| **Vanilla HTML/CSS/JS (`index.html`)** | A single-file front end — no build step — that calls the API. |
| **uv** | Python dependency & virtual-environment manager. |

---

## Section 2 — High-Level Architecture

```mermaid
flowchart TD
    subgraph LOCAL["Local machine (download only)"]
        PDF["EU regulatory PDFs<br/>(downloaded manually / by browser)"]
    end

    subgraph DBX["Databricks + Delta Lake (accenture2026dbcks.team5)"]
        VOL["UC Volume<br/>/Volumes/accenture2026dbcks/team5/volume"]
        BRONZE["BRONZE<br/>bronze_regulatory_documents<br/>(raw bytes + provenance)"]
        SILVER["SILVER<br/>silver_document_chunks<br/>(clean, chunked, enriched)"]
        GOLD["GOLD<br/>gold_embedded_chunks<br/>(chunks + 1536-dim vectors)"]
    end

    subgraph AZURE["Azure"]
        AOAI["Azure OpenAI<br/>text-embedding-3-small / gpt-4.1"]
        SEARCH["Azure AI Search<br/>index: team5 (HNSW vector + BM25)"]
    end

    subgraph SERVE["Serving layer (FastAPI process)"]
        API["FastAPI app<br/>/query /health /ingest"]
        RAG["RAG chain (rag.py)"]
        SRCH["Search service (search.py)"]
    end

    UI["index.html (browser)"]

    PDF -- "raw bytes (upload)" --> VOL
    PDF -- "bytes + metadata (MERGE)" --> BRONZE
    BRONZE -- "parse + chunk + enrich" --> SILVER
    SILVER -- "embed each chunk" --> GOLD
    GOLD <-- "embeddings" --> AOAI
    GOLD -- "push docs (batches)" --> SEARCH

    UI -- "POST /query {question,k}" --> API
    API --> RAG
    RAG -- "hybrid_search(query,k)" --> SRCH
    SRCH -- "embed query" --> AOAI
    SRCH -- "vector + keyword query" --> SEARCH
    SEARCH -- "top-k chunks + metadata" --> SRCH
    RAG -- "context + question" --> AOAI
    AOAI -- "grounded answer" --> RAG
    RAG -- "{answer, citations, chunks_used}" --> API
    API -- "JSON" --> UI
```

### What each arrow carries

- **PDF → Volume:** raw document **bytes** uploaded via `WorkspaceClient.files.upload`.
- **PDF → Bronze:** a Delta `MERGE` row containing the **raw bytes (`BINARY`)** plus provenance (source URL, authority, file type, timestamps).
- **Bronze → Silver:** Bronze rows are read as a Spark DataFrame; bytes are parsed to text, chunked, and enriched → **chunk rows** (one row per chunk, with metadata + `article_references` array).
- **Silver → Gold:** each chunk's `content` string is embedded → the same row **plus an `embedding` `ARRAY<FLOAT>` (1536 floats)**.
- **Gold ↔ Azure OpenAI:** text strings out, **1536-dim float vectors** back.
- **Gold → Azure AI Search:** each Gold row mapped to a **search document** (`chunk_text`, `embedding`, metadata) and uploaded in batches.
- **UI → API:** JSON `{"question": "...", "k": 5}`.
- **Search → Azure AI Search:** a **query vector** + the **query text** (hybrid); back come the **top-k chunks** with metadata + a relevance score.
- **RAG ↔ Azure OpenAI:** a prompt (question + numbered context) out, a **grounded answer string** back.
- **API → UI:** JSON `{question, answer, citations, chunks_used}`.

---

## Section 3 — Component Breakdown

### 3.1 Document ingestion pipeline (orchestrator)

- **What it does:** runs the whole medallion pipeline end to end (Bronze → Silver → Gold → optional index push).
- **File(s):** [`src/team5Rag/databricks/run_pipeline.py`](src/team5Rag/databricks/run_pipeline.py)
- **Input:** an optional list of `RegulatorySource` (or a local directory); flags `distributed` and `push_to_index`.
- **Output:** a summary dict `{bronze_documents, silver_chunks, gold_embedded_chunks, indexed_documents}`.
- **Connects to:** calls `bronze.ingest_bronze` → `silver.transform_silver` → `gold.build_gold` → (optional) `azure_search.push_gold_to_index`. Exposed as the `medallion` console-script and runnable via `python -m team5Rag.databricks.run_pipeline`.

The **configured sources** live in [`sources.py`](src/team5Rag/databricks/sources.py):
`RegulatorySource` (one document, with `celex_id` / `url` / `local_path` + provenance metadata), a `DEFAULT_SOURCES` catalog (GDPR, DORA, MiFID II, PSD2, AMLD5), and `sources_from_directory()` to build sources from a folder of already-downloaded files.

### 3.2 Bronze layer — raw ingestion

- **What it does:** downloads each source locally, uploads the raw bytes to the UC Volume, and registers one immutable row per document in Delta.
- **File(s):** [`src/team5Rag/databricks/bronze.py`](src/team5Rag/databricks/bronze.py)
- **Input:** `RegulatorySource` objects (or the defaults).
- **Output:** rows in `accenture2026dbcks.team5.bronze_regulatory_documents`.
- **Schema:**

  | column | type | meaning |
  |---|---|---|
  | `document_id` | STRING | stable business key (e.g. `GDPR`) — the MERGE key |
  | `source_url` | STRING | where it was fetched from |
  | `source_authority` | STRING | EUR-Lex / EBA / ECB / ESMA … |
  | `celex_id` | STRING | EUR-Lex CELEX id (nullable) |
  | `file_name` | STRING | landing-zone filename in the Volume |
  | `file_type` | STRING | pdf / docx / html / json / xml |
  | `language` | STRING | ISO language code |
  | `regulation_title` | STRING | human-readable title |
  | `regulation_category` | STRING | Regulation / Directive / Guideline … |
  | `compliance_domain` | STRING | e.g. "Data Protection" |
  | `document_version` | STRING | version label |
  | `volume_path` | STRING | absolute Volume path of the raw file |
  | `raw_content` | **BINARY** | raw, unprocessed document bytes |
  | `content_size_bytes` | BIGINT | size of `raw_content` |
  | `ingestion_timestamp` | TIMESTAMP | UTC ingest time |

- **Connects to:** Silver reads this table. Writes use a Delta `MERGE` on `document_id` (idempotent). Bronze **validates payloads** and rejects empty / WAF-challenge / non-PDF downloads so junk never reaches Silver.

### 3.3 Silver layer — cleaned & parsed

- **What it does:** parses Bronze bytes into clean text, applies **section-aware (Article N) + recursive** chunking, enriches each chunk with metadata, and deduplicates.
- **File(s):** [`src/team5Rag/databricks/silver.py`](src/team5Rag/databricks/silver.py)
- **Input:** the Bronze table.
- **Output:** rows in `accenture2026dbcks.team5.silver_document_chunks`.
- **Transformation:** runs distributed via Spark `mapInPandas` (parse/chunk per partition). PDFs parsed with PyMuPDF, DOCX with python-docx, HTML/JSON/XML with stdlib parsers. Text is split on `Article N` headers first, then `RecursiveCharacterTextSplitter` (1000 chars, 200 overlap). Deduped on a content hash.
- **Schema (20 columns):**

  | column | type | meaning |
  |---|---|---|
  | `chunk_id` | STRING | deterministic sha256 (MERGE key) |
  | `document_id` | STRING | FK to Bronze |
  | `content` | STRING | the clean chunk text |
  | `content_hash` | STRING | sha256 of normalized text (dedup key) |
  | `chunk_index` | INT | order within the document |
  | `page_number` | INT | source page |
  | `section_reference` | STRING | e.g. "Article 33" (nullable) |
  | `article_references` | ARRAY\<STRING\> | all articles mentioned in the chunk |
  | `char_count` | INT | length of `content` |
  | `regulation_title` | STRING | enrichment (from Bronze) |
  | `issuing_authority` | STRING | enrichment |
  | `publication_date` | STRING | derived (e.g. year from CELEX) |
  | `regulation_category` | STRING | enrichment |
  | `compliance_domain` | STRING | enrichment |
  | `document_version` | STRING | enrichment |
  | `source_url` | STRING | provenance |
  | `source_file` | STRING | original filename |
  | `file_type` | STRING | pdf / docx / … |
  | `celex_id` | STRING | EUR-Lex id |
  | `language` | STRING | ISO code |

- **Connects to:** Gold reads this table.

### 3.4 Gold layer — AI-ready with embeddings

- **What it does:** embeds each Silver chunk and writes the final AI-ready table.
- **File(s):** [`src/team5Rag/databricks/gold.py`](src/team5Rag/databricks/gold.py)
- **Input:** the Silver table.
- **Output:** rows in `accenture2026dbcks.team5.gold_embedded_chunks`.
- **Transformation:** calls Azure OpenAI `text-embedding-3-small` with `dimensions=1536` (pinned so the vector length always matches the index). Distributed via `mapInPandas`, or driver-side for local runs.
- **Schema:** all 20 Silver columns **plus**:

  | column | type | meaning |
  |---|---|---|
  | `embedding` | ARRAY\<FLOAT\> | the 1536-dim vector |
  | `embedding_model` | STRING | `text-embedding-3-small` |
  | `embedding_dimensions` | INT | 1536 |
  | `embedded_timestamp` | TIMESTAMP | when embedded |

- **Connects to:** the Azure AI Search push reads this table.

### 3.5 Azure AI Search index

- **What it does:** stores embedded chunks for vector/hybrid retrieval; the index is **created** and **fed from Gold**.
- **File(s):** [`src/team5Rag/databricks/azure_search.py`](src/team5Rag/databricks/azure_search.py)
- **Index name:** `team5` on `https://accenture2026search.search.windows.net`.
- **Fields:**

  | field | type | flags |
  |---|---|---|
  | `chunk_id` | String | **key** |
  | `chunk_text` | String | searchable (BM25) |
  | `embedding` | Collection(Single) | vector, **1536 dims**, HNSW profile `vector-profile` |
  | `source` | String | filterable (citation URL) |
  | `regulation_title` | String | searchable + filterable |
  | `issuing_authority` | String | filterable, facetable |
  | `publication_date` | String | filterable, sortable |
  | `compliance_domain` | String | filterable, facetable |
  | `section_reference` | String | filterable (the article) |

- **Vector config:** `HnswAlgorithmConfiguration("hnsw-config")` + `VectorSearchProfile("vector-profile")`.
- **Connects to:** the search service queries it. `_gold_row_to_document()` maps Gold → index docs (`content`→`chunk_text`, `source_url`→`source`).

### 3.6 Search service — vector vs hybrid

- **What it does:** embeds the query and retrieves the most relevant chunks.
- **File(s):** [`src/team5Rag/aisearch/search.py`](src/team5Rag/aisearch/search.py)
- **Functions:**
  - `createEmbedding(text)` → 1536-dim query vector (same deployment/dims as documents).
  - `vector_search(query, k)` → **pure semantic** search (`search_text=None`, vector only).
  - `hybrid_search(query, k)` → **keyword (BM25) + vector**, fused by Azure's **Reciprocal Rank Fusion** (RRF). This is what the RAG chain uses.
- **Input:** a query string + `k`.
- **Output:** a list of hit dicts: `{chunk_id, chunk_text, score, regulation_title, issuing_authority, publication_date, compliance_domain, section_reference, source, citation:{regulation_title, article, source_url, issuing_authority, publication_date}}`.
- **Connects to:** consumed by the RAG chain.

### 3.7 RAG chain

- **What it does:** turns a question into a grounded, cited answer.
- **File(s):** [`src/team5Rag/aisearch/rag.py`](src/team5Rag/aisearch/rag.py)
- **Function:** `answer(question, k=5)`.
- **How context is built:** `hybrid_search` returns top-k hits; `_build_context` renders them as a **numbered block** — each entry headed `[i] {regulation_title} — {article} (Authority…, Published…)` followed by the chunk text.
- **How the LLM is called:** reuses the project's configured `AzureOpenAIChatLLM` ([`llm/llm.py`](src/team5Rag/llm/llm.py)) whose system prompt forbids using anything outside the context and instructs it to say *"The provided documents do not contain sufficient information…"* when the answer isn't present.
- **Grounding guard:** if retrieval returns **zero** hits, it short-circuits to the insufficient-context answer and never calls the LLM.
- **Output:** `{question, answer, citations, chunks_used}` (citations deduplicated by regulation + article + source).
- **Connects to:** called by `POST /query`.

### 3.8 FastAPI application

- **What it does:** the HTTP layer; serves the UI and the query/health/ingest endpoints.
- **File(s):** [`src/team5Rag/api/api.py`](src/team5Rag/api/api.py)
- **Endpoints:** `GET /` (UI), `GET /health`, `POST /query`, `POST /ingest`, plus legacy `GET /ask` and `GET /search` (the older local-ChromaDB path). CORS is open (`*`) so the browser can call it.
- **Input/Output:** see [Section 7](#section-7--api-reference).
- **Connects to:** `POST /query` → `rag.answer`; `POST /ingest` → `run_pipeline.run` (background); `/health` → live Azure AI Search + config checks.

### 3.9 `index.html` — the front end

- **What it does:** a single-file UI. The user types a question, sees a grounded answer, citation cards (regulation title · article · authority · year, with a "View source" link), and a live **health indicator** in the nav.
- **File(s):** [`src/team5Rag/web/index.html`](src/team5Rag/web/index.html)
- **API calls it makes:**
  - `POST /query` `{question, k:5}` when the user submits → renders `answer` + `citations`.
  - `GET /health` on load and every 30s → sets the nav health dot ("Online · N chunks indexed" / "Degraded" / "API offline").
- **Safety:** citation text is HTML-escaped; citation links pass through `safeHttpUrl()` (http/https only) so a malicious `source_url` can't inject script.
- **Connects to:** the FastAPI app (same origin when served at `/`).

---

## Section 4 — Data Flow (one document, end to end)

**Document:** GDPR (CELEX `32016R0679`), a ~1 MB PDF.

1. **PDF available locally.** A `RegulatorySource` points at the file (`local_path`) — optionally with `celex_id` so the citation URL is the EUR-Lex link.
   *Code:* `sources.py` `RegulatorySource`. *Input:* file path. *Output:* a source object.

2. **Bronze write.** `bronze.ingest_bronze` reads the bytes, uploads them to `/Volumes/accenture2026dbcks/team5/volume/32016R0679_EN.pdf`, and `MERGE`s a Bronze row.
   *Code:* `bronze.py` (`download_source` → `upload_to_volume` → `write_bronze`). *Input:* bytes. *Output:* 1 Bronze row (`raw_content` = 982,296 bytes, `document_id`=`GDPR`).

3. **Silver transformation.** `silver.transform_silver` parses the PDF (PyMuPDF), splits on `Article N`, recursively chunks, extracts `article_references`, dedups.
   *Code:* `silver.py` (`build_chunks_for_document`). *Input:* Bronze rows. *Output:* **512 Silver chunk rows** (e.g. one with `section_reference="Article 33"`, `article_references=["Article 33","Article 34"]`).

4. **Gold embedding.** `gold.build_gold` embeds each chunk's `content` with `text-embedding-3-small`.
   *Code:* `gold.py` (`embed_texts`). *Input:* Silver rows. *Output:* **512 Gold rows**, each with a 1536-float `embedding`.

5. **Push to Azure AI Search.** `azure_search.push_gold_to_index` maps each Gold row to a search document and uploads in batches.
   *Code:* `azure_search.py` (`_gold_row_to_document` → `SearchClient.upload_documents`). *Input:* Gold rows. *Output:* **512 documents** in the `team5` index.

6. **User asks a question.** The user types *"When must a personal data breach be notified?"* in `index.html` and clicks **Analyse**.
   *Code:* `index.html` `ask()`. *Output:* `POST /query {"question":"…","k":5}`.

7. **FastAPI receives it.** `POST /query` validates the body (Pydantic bounds) and calls `rag_answer`.
   *Code:* `api.py` `query()`. *Input:* JSON body. *Output:* delegates to `rag.answer`.

8. **Hybrid search.** `hybrid_search` embeds the question and runs keyword+vector retrieval against `team5`.
   *Code:* `search.py`. *Input:* query string. *Output:* top-5 hits (Article 33 ranks first).

9. **RAG builds context + calls the LLM.** `rag.answer` formats the hits into a numbered context block and calls `AzureOpenAIChatLLM.generate`.
   *Code:* `rag.py` + `llm/llm.py`. *Input:* question + context. *Output:* a grounded answer quoting Article 33(1) (the 72-hour rule).

10. **Answer + citations returned.** `POST /query` returns `{question, answer, citations, chunks_used}`; `index.html` renders the answer text and citation cards linking to EUR-Lex.
    *Code:* `api.py` → `index.html` `showAnswer()`. *Output:* the rendered UI.

---

## Section 5 — Databricks & Delta Lake

- **Catalog / schema:** `accenture2026dbcks.team5` — the team owns this **schema** (it does *not* own a separate `team5` catalog), so the medallion layer is encoded as a **table-name prefix**.
- **Tables:**
  | table | purpose |
  |---|---|
  | `accenture2026dbcks.team5.bronze_regulatory_documents` | raw bytes + provenance (immutable source of truth) |
  | `accenture2026dbcks.team5.silver_document_chunks` | clean, chunked, enriched, deduped chunks |
  | `accenture2026dbcks.team5.gold_embedded_chunks` | chunks + 1536-dim embeddings (feeds Azure AI Search) |
- **Medallion pattern:** **Bronze** = raw/as-ingested (reprocessable without re-downloading); **Silver** = cleaned & structured; **Gold** = business/AI-ready. Each layer reads the one before it, so the whole pipeline is reproducible from Bronze.
- **How the connection is established:** `config.get_spark()` returns the global `spark` on a Databricks cluster, or builds a `DatabricksSession.builder.profile("train16").serverless(True).getOrCreate()` locally via **databricks-connect** (auth from `~/.databrickscfg`). Volume file I/O uses `databricks.sdk.WorkspaceClient`.
- **Volume:** `/Volumes/accenture2026dbcks/team5/volume` — the existing UC Volume is literally named **`volume`** (not `data`). Raw documents are uploaded here before Bronze registration.

---

## Section 6 — Azure AI Search

- **Endpoint:** `https://accenture2026search.search.windows.net`
- **Index name:** `team5`
- **Index schema:** `chunk_id` (key), `chunk_text` (searchable), `embedding` (Collection(Single), 1536 dims, HNSW), `source`, `regulation_title`, `issuing_authority`, `publication_date`, `compliance_domain`, `section_reference`. (Full flags in [Section 3.5](#35-azure-ai-search-index).)
- **How vectors are pushed from Gold:** `azure_search.create_index()` builds the index (idempotent `create_or_update_index`), then `push_gold_to_index()` reads the Gold table, maps each row with `_gold_row_to_document()` (`content`→`chunk_text`, `embedding`→`embedding`, `source_url`→`source`), and uploads in batches of 500.
- **How hybrid search works here:** `hybrid_search()` passes **both** `search_text=query` (BM25 keyword leg) **and** a `VectorizedQuery` over the `embedding` field (semantic leg). Azure runs both and fuses results with **Reciprocal Rank Fusion** — a chunk ranking well on *both* keywords and meaning rises to the top. (`vector_search()` uses only the vector leg.)

---

## Section 7 — API Reference

Base URL (local): `http://localhost:8000`. **No authentication** on any endpoint (it's an internal training prototype with open CORS — see [Section 10](#section-10--known-limitations--gotchas)).

### `POST /query` — ask a question
- **What it does:** hybrid-retrieves top-k chunks and returns a grounded, cited answer.
- **Auth:** No.
- **Request body:**
  ```json
  { "question": "When must a personal data breach be notified under GDPR?", "k": 5 }
  ```
  `question`: 1–2000 chars (required). `k`: 1–20 (default 5). Out-of-range → `422`.
- **Response body:**
  ```json
  {
    "question": "When must a personal data breach be notified under GDPR?",
    "answer": "According to Article 33(1) of the GDPR, the controller shall, without undue delay and, where feasible, not later than 72 hours after becoming aware of it, notify the personal data breach to the supervisory authority…",
    "citations": [
      {
        "regulation_title": "General Data Protection Regulation (EU) 2016/679",
        "article": "Article 33",
        "source_url": "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32016R0679",
        "issuing_authority": "EUR-Lex",
        "publication_date": "2016"
      }
    ],
    "chunks_used": [
      { "chunk_id": "6c142886…", "score": 0.0327, "regulation_title": "General Data Protection Regulation (EU) 2016/679",
        "section_reference": "Article 33", "source": "https://eur-lex.europa.eu/…", "snippet": "Article 33 Notification of a personal data breach…" }
    ]
  }
  ```

### `GET /health` — system status
- **What it does:** live Azure AI Search check (document count) + config-presence checks for LLM and Databricks.
- **Auth:** No.
- **Request:** none.
- **Response body:**
  ```json
  {
    "status": "ok",
    "backend": "azure-ai-search",
    "components": {
      "azure_ai_search": { "status": "ok", "index": "team5", "document_count": 512 },
      "llm": { "status": "ok", "endpoint": "https://accenture2026ab.openai.azure.com/", "deployment": "gpt-4.1" },
      "databricks": { "status": "ok", "profile": "train16", "catalog": "accenture2026dbcks", "schema": "team5" }
    },
    "ingest": { "running": false, "last_summary": null, "last_error": null }
  }
  ```
  `status` is `"ok"` when AI Search + LLM are healthy (Databricks is optional, needed only for `/ingest`).

### `POST /ingest` — trigger the pipeline
- **What it does:** runs Bronze → Silver → Gold (+ optional index push) **in the background**.
- **Auth:** No.
- **Request body:**
  ```json
  { "source_dir": "C:\\Users\\me\\eu_docs", "push_to_index": true }
  ```
  `source_dir`: optional folder of already-downloaded files (omit to use the default configured sources). Returns `409` if an ingest is already running.
- **Response body:**
  ```json
  { "status": "started", "message": "Medallion pipeline started in the background. Poll /health for progress.",
    "source_dir": "C:\\Users\\me\\eu_docs", "push_to_index": true }
  ```
  Poll `GET /health` → `ingest` for `{running, last_summary, last_error}`.

### `GET /` — the web UI
- **What it does:** serves `web/index.html`. **Auth:** No.

### `GET /ask` and `GET /search` — legacy (local ChromaDB)
- **What they do:** the *original* local RAG path (ChromaDB + `rag_pipeline.py`). Retained for backward compatibility; the production UI uses `POST /query`, not these. **Auth:** No.

---

## Section 8 — How to Run the Application

### 8.1 Prerequisites
- **Python 3.10–3.12** (the project pins 3.11).
- **[uv](https://docs.astral.sh/uv/)** (dependency/venv manager) and the **Databricks CLI** (`databricks`).
- **Accounts / access:**
  - An **Azure OpenAI** resource with a `text-embedding-3-small` deployment and a `gpt-4.1` chat deployment.
  - An **Azure AI Search** service (admin key).
  - A **Databricks** workspace where you can read/write the `accenture2026dbcks.team5` schema (only needed to (re)run ingestion; not for serving queries).

### 8.2 Clone & install
```bash
git clone <repo-url>
cd ai-regulatory-compliance-assistant-Team5
uv sync            # creates .venv and installs all dependencies
```

### 8.3 Environment setup (`.env` in the repo root)
Create a `.env` (it is git-ignored). Every variable:

| variable | what it is / where to get it |
|---|---|
| `AZURE_OPENAI_API_KEY` | Azure OpenAI resource key (Azure Portal → your OpenAI resource → Keys). |
| `AZURE_OPENAI_ENDPOINT` | e.g. `https://accenture2026ab.openai.azure.com/`. |
| `AZURE_OPENAI_API_VERSION` | e.g. `2024-12-01-preview`. |
| `AZURE_OPENAI_DEPLOYMENT_NAME` | the **chat** deployment name (`gpt-4.1`). |
| `AI_SEARCH_ENDPOINT` | e.g. `https://accenture2026search.search.windows.net`. |
| `AI_SEARCH_API_KEY` | Azure AI Search **admin** key (Portal → Search service → Keys). |

> ⚠️ Do **not** put the Search key in `AI_API_KEY` — in this project that variable is a Groq/LLM-proxy key and the code deliberately does **not** read the Search key from it.

Optional overrides (sensible defaults exist): `TEAM5_CATALOG`, `TEAM5_SCHEMA`, `TEAM5_VOLUME`, `TEAM5_EMBEDDING_DEPLOYMENT`, `TEAM5_EMBEDDING_DIMENSIONS`, `TEAM5_SEARCH_INDEX`, `DATABRICKS_CONFIG_PROFILE`.

### 8.4 Databricks setup
- **Already exists:** the catalog `accenture2026dbcks`, the schema `team5`, and the Volume `volume`. The medallion tables are created automatically (idempotent `CREATE TABLE IF NOT EXISTS` / empty-DataFrame save).
- **Verify:** `databricks auth profiles` shows a profile whose host matches the workspace (default profile name `train16`). Confirm you can reach the schema:
  ```bash
  uv run python -c "from team5Rag.databricks import config; s=config.get_spark(); s.sql(f'SHOW TABLES IN {config.CATALOG}.{config.SCHEMA}').show()"
  ```

### 8.5 Run the ingestion pipeline (PDFs → Gold)
Put your already-downloaded regulatory PDFs in a folder, then:
```bash
uv run python -c "from team5Rag.databricks import config, bronze, silver, gold; from team5Rag.databricks.sources import sources_from_directory; sp=config.get_spark(); src=sources_from_directory(r'C:\path\to\eu_docs'); bronze.ingest_bronze(sp, sources=src); silver.transform_silver(sp, distributed=False); gold.build_gold(sp, distributed=False)"
```
Or run the whole pipeline (driver-side) including the index push:
```bash
uv run python -m team5Rag.databricks.run_pipeline --driver --index
```

### 8.6 Push to Azure AI Search
Creates the `team5` index (if needed) and uploads all Gold rows:
```bash
uv run python -m team5Rag.databricks.azure_search
```

### 8.7 Start the FastAPI server
```bash
uv run uvicorn src.team5Rag.api.api:app --reload
```
Runs on **port 8000** (`http://localhost:8000`). Run from the **repo root**.

### 8.8 Open the UI
Open **http://localhost:8000** in a browser (the server serves `index.html` at `/`). API docs: **http://localhost:8000/docs**.

### 8.9 Test it works
Ask one of the built-in suggested questions, e.g. *"When must a personal data breach be notified under GDPR?"*. A good response:
- The nav health dot is **green**: "Online · N chunks indexed".
- The answer cites **Article 33** and the **72-hour** rule.
- One or more **citation cards** appear with a "View source ↗" link to EUR-Lex.
- An out-of-scope question (e.g. about US tariffs) returns *"The provided documents do not contain sufficient information…"* — proving it's grounded.

---

## Section 9 — Project Structure

```
ai-regulatory-compliance-assistant-Team5/
├── ARCHITECTURE.md                  # this document
├── README.md                        # one-line project description
├── pyproject.toml                   # deps + console scripts (main, medallion)
├── databricks.yml                   # Databricks Asset Bundle (catalog/schema/targets)
├── .env                             # secrets (git-ignored) — Azure OpenAI + AI Search creds
│
├── .claude/
│   └── launch.json                  # dev-server config for the preview tooling (team5-api)
│
├── resources/
│   ├── team5_medallion.job.yml      # Databricks job that runs the medallion pipeline
│   ├── sample_job.job.yml           # stock template job (unused by this app)
│   └── team5Rag_etl.pipeline.yml    # stock DLT pipeline (taxi sample, unused)
│
├── scratch/
│   └── dry_run.py                   # git-ignored local dry-run helper (connect/ddl/bronze/…)
│
└── src/
    ├── sample_notebook.ipynb        # stock template notebook (unused)
    ├── team5Rag_etl/                # stock DLT sample transformations (taxi, unused)
    │
    └── team5Rag/
        ├── __init__.py
        ├── main.py                  # wheel entry point (sample taxi job)
        ├── taxis.py                 # stock sample (unused by this app)
        │
        ├── core/
        │   ├── config.py            # Azure OpenAI settings (Pydantic) for the legacy/LLM path
        │   └── domain.py            # parse_pdf_date() helper
        │
        ├── databricks/              # ←★ the medallion pipeline (cloud data processing)
        │   ├── config.py            # SINGLE SOURCE OF TRUTH: catalogs, tables, volume, Azure coords
        │   ├── sources.py           # RegulatorySource + default catalog + sources_from_directory
        │   ├── bronze.py            # download → upload to Volume → MERGE raw bytes (Bronze)
        │   ├── silver.py            # parse + chunk + enrich + dedup (Silver)
        │   ├── gold.py              # embed chunks (Gold)
        │   ├── azure_search.py      # create `team5` index + push Gold → index
        │   └── run_pipeline.py      # orchestrator (Bronze→Silver→Gold→index)
        │
        ├── aisearch/                # ←★ the serving layer (read-side over Azure AI Search)
        │   ├── search.py            # createEmbedding, vector_search, hybrid_search
        │   └── rag.py               # answer(): retrieve → ground → LLM → citations
        │
        ├── llm/
        │   └── llm.py               # AzureOpenAIChatLLM (the grounded chat model)
        │
        ├── api/
        │   └── api.py               # ←★ FastAPI app: /query /health /ingest (+ legacy /ask /search)
        │
        ├── web/
        │   └── index.html           # ←★ single-file UI (calls /query and /health)
        │
        ├── embeddings/embeddings.py # AzureEmbeddingModel (legacy local RAG path)
        ├── processing/chunking.py   # SemanticChunker (legacy local RAG path)
        ├── ingestion/readers.py     # local file readers (legacy local RAG path)
        ├── storage/store.py         # ChromaDB vector store (legacy local RAG path)
        └── rag/rag_pipeline.py      # local ChromaDB RAG (powers the legacy /ask, /search)
```

> ★ = the components that make up the production Azure path described in this
> document. The "legacy local RAG path" modules predate the Databricks/Azure
> migration and still back the `/ask` and `/search` endpoints.

---

## Section 10 — Known Limitations & Gotchas

These are **real issues encountered while building the system** — read before you run it.

1. **EUR-Lex auto-download is blocked by an AWS WAF JavaScript challenge.** The
   `examples/ex1.py` "download by CELEX" approach now returns HTTP 202 + a JS
   challenge page, not a PDF — a headless `requests` client cannot pass it.
   **Workaround:** download PDFs in a real browser and ingest them with
   `local_path` / `sources_from_directory()` (Bronze validates payloads and
   rejects empty/WAF/non-PDF responses). This is *why* the architecture keeps
   downloading local.

2. **The UC Volume is named `volume`, not `data`.** An early example assumed
   `data`. The default is now `volume`. The workspace user also lacks
   `CREATE CATALOG` / `CREATE VOLUME` privileges, so `ensure_schema()` is
   **best-effort/non-fatal** — it assumes the catalog/schema/volume already
   exist (they do) rather than failing.

3. **`.env`'s `AI_API_KEY` is a Groq key, not the Search key.** `AI_ENDPOINT`
   points at a local LLM proxy (`localhost:4000`). The Azure AI Search
   credentials must be set in the dedicated `AI_SEARCH_ENDPOINT` /
   `AI_SEARCH_API_KEY` variables — the code does **not** fall back to
   `AI_API_KEY`.

4. **Embedding dimensions are pinned.** The index vector field and the Gold
   `embedding` column are both 1536. `gold.embed_texts` passes
   `dimensions=config.EMBEDDING_DIMENSIONS` and asserts the result, so changing
   the model/dimensions without updating the index would fail fast rather than
   silently desync.

5. **Two import roots coexist.** The serving path (`api.py`, `aisearch/`) uses
   `src.team5Rag.*` (matching the launch command); the `team5Rag.databricks.*`
   package uses the bare `team5Rag.*` root because it also runs standalone as a
   wheel/job. **Always launch from the repo root** so both resolve.

6. **`/ingest` is heavy and synchronous-ish.** It builds a databricks-connect
   Spark session inside the API process and runs the full pipeline. It executes
   as a FastAPI background task (one at a time, guarded by a lock), but it is
   not a job queue — for large corpora, run the pipeline from the CLI / a
   Databricks job instead.

7. **No authentication and open CORS (`*`).** This is an internal training
   prototype ("for internal use only"). Before any external exposure, add auth
   (at minimum on `/ingest`) and restrict CORS origins.

8. **Hybrid scores are small by design.** RRF scores (~0.03) are *not* worse
   than vector cosine scores (~0.8) — they're a different scale (sums of
   `1/(60+rank)`). Don't compare them directly.

9. **The corpus may be small.** Out of the box the index holds the documents
   you've ingested (initially just GDPR, 512 chunks). Questions about
   regulations you haven't ingested will correctly return
   "insufficient information". Ingest more PDFs to broaden coverage.

10. **Legacy endpoints use a different backend.** `/ask` and `/search` run the
    older local-ChromaDB RAG, not Azure AI Search. The UI uses `/query`; treat
    `/ask` and `/search` as deprecated.
```
