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
| **Class-based parsers (`parsers.py`)** | `DocumentParser` dispatches raw bytes to a `Parser` subclass — `PdfParser` (PyMuPDF/`fitz`), `DocxParser` (python-docx), `HtmlParser` (stdlib `HTMLParser`), `TextParser` (json/xml/txt + fallback) — returning page-tagged text. |
| **Class-based chunkers (`chunkers.py`)** | `SectionAwareChunker` splits on `Article N`, then a `Chunker` strategy chunks within each section — `RecursiveChunker` (default) or `SemanticChunker`, toggled by the boolean `config.SEMANTIC_CHUNKING`; `get_chunker()` is the single seam. |
| **Downloaders (`downloaders.py`)** | `EurLexDownloader` / `DownloadManager` fetch EU regulations from EUR-Lex by CELEX (PDF→HTML→XML) into the local `data/ingest` folder (best-effort — see WAF note). |
| **Evaluation package (`evaluation/`)** | Offline RAG quality scoring: heuristic metrics (`metrics.py`), an LLM-as-judge (`llm_judge.py`), a golden dataset loader (`dataset.py`), and the `run_eval.py` runner. |
| **databricks-connect / databricks-sdk** | Lets the pipeline run against the live Databricks workspace from a laptop or a server. |
| **Vanilla HTML/CSS/JS (`index.html`)** | A single-file front end — no build step — that calls the API. |
| **uv** | Python dependency & virtual-environment manager. |

---

## Section 2 — High-Level Architecture

```mermaid
flowchart TD
    subgraph LOCAL["Local machine (download + ingest trigger)"]
        DL["downloaders.py<br/>EurLexDownloader / DownloadManager<br/>(CELEX -> PDF/HTML/XML)"]
        INGEST["data/ingest/<br/>(local drop-folder)"]
        PDF["EU regulatory PDFs<br/>(downloaded manually / by browser<br/>when EUR-Lex WAF blocks the client)"]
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

    DL -- "fetch by CELEX (best-effort)" --> INGEST
    PDF -- "manual drop" --> INGEST
    INGEST -- "sources_from_directory()" --> BRONZE
    INGEST -- "raw bytes (upload)" --> VOL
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

### Offline evaluation path (separate from serving)

The evaluation harness runs **offline** against the same RAG chain — it never
touches the API or the ingestion pipeline.

```mermaid
flowchart LR
    DS["data/eval/eval_dataset.jsonl<br/>(6 golden cases)"]
    RUN["run_eval.run_pipeline(dataset, k)"]
    RAGA["rag.answer(question, k)<br/>(System Under Test)"]
    HEUR["metrics.py<br/>heuristic faithfulness + relevance"]
    JUDGE["llm_judge.judge_answer()<br/>(LLM-as-judge, 0..5)"]
    OUT["data/eval_outputs/<br/>results.csv / results.json / summary.json"]

    DS --> RUN
    RUN -- "each case: question, k" --> RAGA
    RAGA -- "answer + chunks_used" --> RUN
    RUN -- "answer vs expected" --> HEUR
    RUN -- "question + retrieved context + answer" --> JUDGE
    HEUR --> OUT
    JUDGE --> OUT
```

### What each arrow carries

- **downloaders.py → data/ingest:** EU regulations fetched by CELEX (PDF→HTML→XML priority) and written to the local **`data/ingest`** drop-folder (best-effort — EUR-Lex's AWS WAF usually blocks the headless client, so the PDFs are dropped in manually instead).
- **data/ingest → Bronze:** `sources_from_directory()` turns each parseable file in the folder into a `RegulatorySource`; Bronze reads the bytes.
- **data/ingest → Volume:** raw document **bytes** uploaded via `WorkspaceClient.files.upload`.
- **Bronze write:** a Delta `MERGE` row containing the **raw bytes (`BINARY`)** plus provenance (source URL, authority, file type, timestamps).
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

- **What it does:** runs the whole medallion pipeline end to end (optional local download → Bronze → Silver → Gold → optional index push).
- **File(s):** [`src/team5Rag/databricks/run_pipeline.py`](src/team5Rag/databricks/run_pipeline.py)
- **Input:** an optional list of `RegulatorySource` (or a local directory); CLI flags `--driver` (driver-side parse/embed vs distributed), `--index` / `--no-index` (push to Azure AI Search), `--source-dir` (local folder of documents, default `data/ingest`), and `--download` (first populate `data/ingest` via the downloader, then ingest it).
- **Output:** a summary dict `{bronze_documents, silver_chunks, gold_embedded_chunks, indexed_documents}`.
- **Transformation / flow:** `main()` → if `--download`, run `DownloadManager(output_dir=config.INGEST_DIR).load()` to populate `data/ingest` (best-effort; warns and continues when EUR-Lex's WAF yields 0 files) → `_resolve_sources(args.source_dir)` calls `sources_from_directory(target)` to build sources from the folder (falling back to the default CELEX catalog if the folder is missing/empty) → `run(...)`.
- **Connects to:** `run()` calls `bronze.ingest_bronze` → `silver.transform_silver` → `gold.build_gold` → (optional) `azure_search.push_gold_to_index`. Exposed as the `medallion` console-script and runnable via `python -m team5Rag.databricks.run_pipeline`.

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
- **Transformation:** runs distributed via Spark `mapInPandas` (`_chunk_partition` parse/chunk per partition; `transform_silver(distributed=...)` toggles distributed vs driver-side). **Parsing and chunking are now delegated to the reusable class-based modules — the algorithm no longer lives inline in `silver.py`:**
  - `_get_parser()` returns a lazily-built singleton [`DocumentParser`](src/team5Rag/databricks/parsers.py) (one per process / per executor); `build_chunks_for_document` calls `parser.parse(file_type, raw_content)` → `[{page_number, text}]`. (PDF via PyMuPDF, DOCX via python-docx, HTML/JSON/XML via stdlib — see [§3.10](#310-parsers--documentparser--parser-subclasses).)
  - `_get_chunker()` returns a lazily-built singleton [`SectionAwareChunker`](src/team5Rag/databricks/chunkers.py); for each page, `chunker.chunk(page["text"])` → `[{section_reference, content}]`. The chunker splits on `Article N` headers first, then runs the configured inner strategy within each section — `RecursiveChunker` (LangChain `RecursiveCharacterTextSplitter`, `config.CHUNK_SIZE`=1000 / `CHUNK_OVERLAP`=200) by default, or `SemanticChunker` (embedding-driven) when `TEAM5_SEMANTIC_CHUNKING=true`. (See [§3.11](#311-chunkers--sectionawarechunker--chunker-strategies).) **Chunking is always section-aware; the recursive↔semantic choice is a single boolean toggle (`config.SEMANTIC_CHUNKING`).**
  - `silver.py` then attaches enrichment/provenance (`extract_article_references`, `celex_year`, the Bronze metadata) and dedups on `_content_hash(content)`.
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
- **Layout / chrome:** a sticky nav with the title **"Get Trained Get Hired · Accenture Code.Hub"** and a `.nav-subtitle` **"AI Regulatory Compliance Assistant · Team 5"**, plus the health dot. The old per-regulation **reg-pill** boxes (GDPR / DORA / NIS2 …) have been **removed** from the nav. The **"Suggested queries"** grid (6 cards) now sits **below** the answer area (it was previously above it); clicking a card calls `fillAndAsk(q)`.
- **API calls it makes:**
  - `POST /query` `{question, k:5}` when the user submits (`ask()`) → renders `answer` + `citations`. **No `backend` field is sent.** The answer's "backend" tag is hard-coded client-side to `"Azure AI Search"`.
  - `GET /health` on load and every 30s (`checkHealth()`) → sets the nav health dot ("Online · N chunks indexed" / "Degraded: …" / "API offline").
- **Safety:** citation text is HTML-escaped (`escapeHtml`); citation links pass through `safeHttpUrl()` (http/https only) so a malicious `source_url` can't inject script.
- **Connects to:** the FastAPI app (same origin when served at `/`; `API_BASE = window.location.origin`).

### 3.10 Parsers — `DocumentParser` + `Parser` subclasses

- **What it does:** turns raw document **bytes** into clean, page-tagged text, dispatching by file type. Replaces the old inline parsing functions that used to live in `silver.py`.
- **File(s):** [`src/team5Rag/databricks/parsers.py`](src/team5Rag/databricks/parsers.py)
- **Input:** a `file_type` token (e.g. `"pdf"`) + `raw_content: bytes`.
- **Output:** `list[dict]` of `{page_number, text}` (one entry per logical page).
- **Transformation / classes:**
  - `Parser` (ABC) — shared contract: `file_types: frozenset[str]`, `can_parse(file_type) -> bool`, `parse(raw_content) -> [{page_number, text}]`.
  - `PdfParser` (`file_types={"pdf"}`) — PyMuPDF (`fitz`), opens the bytes as an in-memory stream and emits **one entry per page**.
  - `DocxParser` (`{"docx"}`) — python-docx; joins non-blank paragraphs into a single page.
  - `HtmlParser` (`{"html","htm"}`) — stdlib `html.parser.HTMLParser`, skipping `<script>`/`<style>`, decoded `utf-8-sig`.
  - `TextParser` (`{"json","xml","txt"}`) — `utf-8-sig` decode kept whole; **also the graceful fallback** for unknown types.
  - `clean_text()` — whitespace normaliser (collapses intra-line whitespace, trims lines, drops blank lines).
  - `DocumentParser` — the **dispatcher**: `parse(file_type, raw_content)` selects the first parser whose `can_parse` matches, else falls back to `TextParser` (logs a warning).
- **Connects to:** instantiated once per process by `silver._get_parser()`; runs both driver-side and on Spark executors under `mapInPandas`. Depends only on `pymupdf` / `python-docx` + the standard library (so it is importable on executors).

### 3.11 Chunkers — `SectionAwareChunker` + `Chunker` strategies

- **What it does:** splits a block of text into retrieval-sized chunks. The splitting **strategy** is a swappable class, so the Silver layer asks for *a* chunker without knowing which one it gets. Replaces the old inline chunking logic in `silver.py`.
- **File(s):** [`src/team5Rag/databricks/chunkers.py`](src/team5Rag/databricks/chunkers.py)
- **Input:** a text string.
- **Output:** for the inner strategy, `list[str]`; for `SectionAwareChunker.chunk(text)`, `list[dict]` of `{section_reference, content}`.
- **Transformation / classes:**
  - `Chunker` (ABC) — `split(text) -> list[str]`.
  - `RecursiveChunker` — LangChain `RecursiveCharacterTextSplitter`; size/overlap default to `config.CHUNK_SIZE` / `config.CHUNK_OVERLAP` but use `config.X if arg is None else arg` so an explicit `0` (e.g. no overlap) is honoured.
  - `SemanticChunker` — embedding-driven splitting (langchain_experimental `SemanticChunker` + Azure OpenAI embeddings) that cuts at semantic breakpoints (`config.SEMANTIC_BREAKPOINT_PERCENTILE`); **fails fast** if `AZURE_OPENAI_API_KEY` is missing, and **size-caps** oversized chunks (`config.SEMANTIC_MAX_CHARS`) by re-splitting them recursively so they can't exceed the embedding token limit at Gold. Used only when `config.SEMANTIC_CHUNKING` is true.
  - `get_chunker()` — factory returning the configured inner strategy: `RecursiveChunker` (default) or `SemanticChunker`, chosen by the boolean `config.SEMANTIC_CHUNKING` (env `TEAM5_SEMANTIC_CHUNKING`). The **single seam** where the recursive/semantic choice is made — `SectionAwareChunker` and `silver.py` are unchanged regardless.
  - `SectionAwareChunker` — wraps an inner `Chunker`. `split_into_sections(text)` splits on the `_ARTICLE_HEADER` regex (matches `Article N` / `Article 17a` at line start). Text before the first article (preamble/recitals) becomes a section with `section_reference=None`; documents with no article headers are chunked as one section. `chunk(text)` runs the inner chunker **per section** and returns `[{section_reference, content}, ...]`.
- **Connects to:** instantiated once per process by `silver._get_chunker()`. Knobs: `config.CHUNK_SIZE=1000`, `config.CHUNK_OVERLAP=200`; for the semantic path, `config.SEMANTIC_CHUNKING` (the toggle), `SEMANTIC_BREAKPOINT_PERCENTILE=95`, `SEMANTIC_MAX_CHARS=6000`.

### 3.12 Downloaders — `EurLexDownloader` / `DownloadManager`

- **What it does:** fetches EU regulations from EUR-Lex by CELEX id into the local **`data/ingest`** drop-folder, so `--download` can populate it before ingestion. Copied **verbatim** from `examples/evaluation/downloaders.py`, the only change being the default output path → `data/ingest`.
- **File(s):** [`src/team5Rag/databricks/downloaders.py`](src/team5Rag/databricks/downloaders.py)
- **Input:** an optional list of `EurLexDocument` (defaults to a built-in catalog: gdpr, dora, psd2, mifid_ii, amld5, crr, crd_iv, ai_act).
- **Output:** files written to `output_dir` + a `list[dict]` of per-document metadata; failures recorded on `self.failures`.
- **Transformation / classes:**
  - `EurLexDocument` (dataclass) — `name`, `celex_id`.
  - `Downloader` (ABC) — `__init__(output_dir="data/ingest")` creates the folder; abstract `download_all()`; tracks `failures`.
  - `EurLexDownloader` — `download_all(documents=None)` / `download_one(document)`. Tries formats in **`FORMAT_PRIORITY = [".pdf", ".html", ".xml"]`** by CELEX, sends a simple `User-Agent: "AI-Regulatory-Assistant/1.0"`, writes the first OK response and returns its metadata; non-OK responses and `RequestException`s are appended to `failures`. `_hash_file()` computes a SHA-256.
  - `DownloadManager` — `load()` runs every configured downloader and concatenates results.
- **Connects to:** invoked by `run_pipeline.main()` when `--download` is passed (`DownloadManager(output_dir=config.INGEST_DIR).load()`), then `_resolve_sources` reads the folder via `sources_from_directory`.
- **WAF reality:** EUR-Lex sits behind an **AWS WAF JavaScript challenge**, so the headless client usually fetches **0 files**. The pipeline logs a warning and continues; in practice you download the PDFs manually into `data/ingest`.

### 3.13 Evaluation package — offline RAG scoring

- **What it does:** measures answer quality **offline** by running a golden dataset through *this* project's RAG and scoring each answer with cheap heuristics **and** an LLM-as-judge. Applies the same metric logic as `examples/evaluation`, pointed at `rag.answer`.
- **File(s):**
  [`src/team5Rag/evaluation/metrics.py`](src/team5Rag/evaluation/metrics.py),
  [`src/team5Rag/evaluation/llm_judge.py`](src/team5Rag/evaluation/llm_judge.py),
  [`src/team5Rag/evaluation/dataset.py`](src/team5Rag/evaluation/dataset.py),
  [`src/team5Rag/evaluation/run_eval.py`](src/team5Rag/evaluation/run_eval.py),
  [`src/team5Rag/evaluation/__init__.py`](src/team5Rag/evaluation/__init__.py).
- **Input:** a JSONL golden dataset (default `data/eval/eval_dataset.jsonl`) + `--k`.
- **Output:** `data/eval_outputs/{results.csv, results.json, summary.json}` and a printed summary.
- **Transformation / modules:**
  - `metrics.py` — `evaluate_faithfulness(output, reference)` = `difflib.SequenceMatcher(None, output, reference).ratio()` (string-similarity proxy, 0..1); `evaluate_relevance(output, query)` = `|query_terms ∩ output_terms| / |query_terms|` (term overlap; guards empty query → 0.0).
  - `llm_judge.py` — `JudgeResult` (pydantic: `relevance_score` 0–5, `relevance_reason`, `faithfulness_score` 0–5 or `None`, `faithfulness_reason`, `overall_pass`); `JUDGE_SYSTEM` prompt; thresholds `RELEVANCE_MIN = FAITHFULNESS_MIN = 4`; `judge_answer(question, context, model_answer)` invokes the judge, defensively parses JSON (strips ```` ``` ```` markdown fences), sets `faithfulness_score=None` when context is empty, and validates via pydantic (degrading to a failing `JudgeResult` rather than crashing on bad/invalid output). **The judge is the project's own model** — `AzureOpenAIChatLLM().client` (the underlying LangChain `AzureChatOpenAI`).
  - `dataset.py` — `EvalCase` dataclass (`id`, `question`, `context=""`, `expected=""`); `load_jsonl(path)` (skips blank lines).
  - `run_eval.py` — `run_pipeline(dataset_path, k)`: the **System Under Test is `rag.answer(question, k)`**; the judge's "context" is `_context_from_chunks(result["chunks_used"])` — the joined snippets the RAG actually retrieved — so faithfulness is judged against the real evidence. Per case it computes `heuristic_faithfulness` (vs `expected`, only when present), `heuristic_relevance`, and the LLM-judge verdict. `_summarize` → `{dataset, num_cases, pass_rate, avg_relevance, avg_faithfulness_over_context, avg_heuristic_relevance, duration_sec, failed_cases}`; `_save_artifacts` writes the CSV/JSON. `main()` takes `--dataset` / `--k`.
- **How to run:** from the repo root, `uv run python -m src.team5Rag.evaluation.run_eval`. It imports via the `src.team5Rag.*` root, so it is **not** a console-script. There is **no `/evaluate` API endpoint** — evaluation is a separate offline command. (Full detail in [Section 11](#section-11--evaluation).)

---

## Section 4 — Data Flow (one document, end to end)

**Document:** GDPR (CELEX `32016R0679`), a ~1 MB PDF.

1. **PDF available locally.** A `RegulatorySource` points at the file (`local_path`) — optionally with `celex_id` so the citation URL is the EUR-Lex link.
   *Code:* `sources.py` `RegulatorySource`. *Input:* file path. *Output:* a source object.

2. **Bronze write.** `bronze.ingest_bronze` reads the bytes, uploads them to `/Volumes/accenture2026dbcks/team5/volume/32016R0679_EN.pdf`, and `MERGE`s a Bronze row.
   *Code:* `bronze.py` (`download_source` → `upload_to_volume` → `write_bronze`). *Input:* bytes. *Output:* 1 Bronze row (`raw_content` = the raw PDF bytes — ~1 MB in this example, `document_id`=`GDPR`).

3. **Silver transformation.** `silver.transform_silver` delegates parsing to `DocumentParser` (`PdfParser`/PyMuPDF here) and chunking to `SectionAwareChunker` (split on `Article N`, then `RecursiveChunker`), then `silver.py` extracts `article_references` and dedups on a content hash.
   *Code:* `silver.py` (`build_chunks_for_document` → `parsers.DocumentParser.parse` + `chunkers.SectionAwareChunker.chunk`). *Input:* Bronze rows. *Output:* the document's Silver chunk rows (e.g. one with `section_reference="Article 33"`, `article_references=["Article 33","Article 34"]`).

4. **Gold embedding.** `gold.build_gold` embeds each chunk's `content` with `text-embedding-3-small`.
   *Code:* `gold.py` (`embed_texts`). *Input:* Silver rows. *Output:* **one Gold row per chunk** (≈512 for the GDPR PDF — an illustrative figure; the exact count depends on the document and `CHUNK_SIZE`/`CHUNK_OVERLAP`), each with a 1536-float `embedding`.

5. **Push to Azure AI Search.** `azure_search.push_gold_to_index` maps each Gold row to a search document and uploads in batches.
   *Code:* `azure_search.py` (`_gold_row_to_document` → `SearchClient.upload_documents`). *Input:* Gold rows. *Output:* **one indexed document per Gold row** (≈512 in this example) in the `team5` index.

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
      "azure_ai_search": { "status": "ok", "index": "team5", "document_count": 942 },
      "llm": { "status": "ok", "endpoint": "https://accenture2026ab.openai.azure.com/", "deployment": "gpt-4.1" },
      "databricks": { "status": "ok", "profile": "train16", "catalog": "accenture2026dbcks", "schema": "team5" }
    },
    "ingest": { "running": false, "last_summary": null, "last_error": null }
  }
  ```
  `status` is `"ok"` when AI Search + LLM are healthy (Databricks is optional, needed only for `/ingest`); otherwise `"degraded"`. The `azure_ai_search` check is **live** (it calls `get_document_count()`); `llm` and `databricks` are config-presence checks (no paid model call, no cluster spin-up). `document_count` reflects the current index — the `team5` index currently holds **~942 chunks** from a prior run, so `/query` answers without re-ingesting.

### `POST /ingest` — trigger the pipeline
- **What it does:** runs Bronze → Silver → Gold (+ optional index push) **in the background** over a local folder of documents.
- **Auth:** No.
- **Request body:**
  ```json
  { "source_dir": "C:\\Users\\me\\eu_docs", "push_to_index": true }
  ```
  `source_dir`: optional folder of already-downloaded files; **when omitted it defaults to the local drop-folder `data/ingest`** (`config.INGEST_DIR`). `push_to_index` defaults to `true`. The handler validates the folder up-front via `sources_from_directory` and returns `400` if it is missing or contains no supported (pdf/docx/html/json/xml) documents, and `409` if an ingest is already running. (This is the API equivalent of the CLI's `--source-dir`; the CLI additionally offers `--download` to first fetch the documents into `data/ingest` — the API does not download, it ingests an existing folder.)
- **Response body:**
  ```json
  { "status": "started", "message": "Medallion pipeline started in the background. Poll /health for progress.",
    "source_dir": "C:\\Users\\me\\eu_docs", "documents_found": 5, "push_to_index": true }
  ```
  The response's `source_dir` is the **resolved** directory the run used (the request value, or `data/ingest` / `config.INGEST_DIR` when omitted), and `documents_found` is how many parseable files were detected. Poll `GET /health` → `ingest` for `{running, last_summary, last_error}`.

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

Optional overrides (sensible defaults exist): `TEAM5_CATALOG`, `TEAM5_SCHEMA`, `TEAM5_VOLUME`, `TEAM5_INGEST_DIR`, `TEAM5_EMBEDDING_DEPLOYMENT`, `TEAM5_EMBEDDING_DIMENSIONS`, `TEAM5_SEARCH_INDEX`, `TEAM5_CHUNK_SIZE`, `TEAM5_CHUNK_OVERLAP`.

Databricks auth (used only by ingestion): the `.env` sets `DATABRICKS_HOST=https://adb-7405617412243394.14.azuredatabricks.net` and `DATABRICKS_CONFIG_PROFILE=train16`, and keeps `DATABRICKS_TOKEN` **commented** (PATs are disabled for this user). If both `DATABRICKS_HOST` and `DATABRICKS_TOKEN` are set, the SDK uses them directly (headless); otherwise it falls back to the `train16` OAuth profile (`databricks auth login -p train16`).

### 8.4 Databricks auth (local)

Databricks is only needed to **(re)run ingestion** — not to serve queries. This
workspace has **Personal Access Tokens disabled** for the team user, so locally
you authenticate with the cached OAuth profile (`DATABRICKS_TOKEN` in `.env` is
left commented). Log in once:

```bash
databricks auth login -p train16
```

`get_spark()` / `get_workspace_client()` then prefer an explicit
`DATABRICKS_HOST` + `DATABRICKS_TOKEN` from the environment (headless — a
server/CI/Databricks-job with no browser) and otherwise fall back to this
`~/.databrickscfg` `train16` OAuth profile. Because the token is commented,
locally it uses the profile (hence the `databricks auth login` step above).

- **Already exists:** the catalog `accenture2026dbcks`, the schema `team5`, and the Volume `volume`. The medallion tables are created automatically (idempotent `CREATE TABLE IF NOT EXISTS` / empty-DataFrame save).

### 8.5 Run the ingestion pipeline (download → Gold → index)

The orchestrator downloads into `data/ingest`, then runs Bronze → Silver →
Gold and pushes to the `team5` index:

```bash
uv run python -m team5Rag.databricks.run_pipeline --download --driver --index
```

- `--download` first populates `data/ingest` via `downloaders.py`. EUR-Lex's AWS WAF usually blocks the headless client (0 files fetched, a warning is logged) — when that happens, **download the regulation PDFs manually into `data/ingest`** and re-run **without** `--download`.
- `--driver` runs parse/embed driver-side (local dry-run); omit it to run distributed on the cluster.
- `--index` pushes the Gold table into Azure AI Search (the push reads the Gold table and uploads in batches; the index is created if missing). Use `--source-dir <folder>` to ingest a different folder than `data/ingest`.

> The `team5` index already holds **~942 chunks** from a prior run, so the API
> answers today **without** re-ingesting — you can skip straight to §8.6.

### 8.6 Start the FastAPI server
```bash
uv run uvicorn src.team5Rag.api.api:app --reload
```
Runs on **port 8000** (`http://localhost:8000`). Run from the **repo root**.

### 8.7 Open the UI
Open **http://localhost:8000** in a browser (the server serves `index.html` at `/`). API docs: **http://localhost:8000/docs**.

### 8.8 Run the offline evaluation (optional)

Score the RAG against the golden dataset (heuristics + LLM-as-judge). Run from
the **repo root** (it imports via the `src.team5Rag.*` root, so it is **not** a
console-script):

```bash
uv run python -m src.team5Rag.evaluation.run_eval
```

Writes `data/eval_outputs/{results.csv, results.json, summary.json}` and prints a
summary. Override the dataset/`k` with `--dataset` / `--k`. (See [Section 11](#section-11--evaluation).)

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
├── data/
│   ├── ingest/                      # local drop-folder ingested by the pipeline (--download / --source-dir / POST /ingest)
│   ├── eval/
│   │   └── eval_dataset.jsonl       # 6 golden eval cases (GDPR/DORA/PSD2 Q&A)
│   └── eval_outputs/                # run_eval artifacts: results.csv / results.json / summary.json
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
        │   ├── downloaders.py       # EurLexDownloader / DownloadManager → data/ingest (--download)
        │   ├── bronze.py            # download → upload to Volume → MERGE raw bytes (Bronze)
        │   ├── parsers.py           # DocumentParser + Parser subclasses (bytes → page text)
        │   ├── chunkers.py          # SectionAwareChunker + Chunker strategies (text → chunks)
        │   ├── silver.py            # parse + chunk (delegated) + enrich + dedup (Silver)
        │   ├── gold.py              # embed chunks (Gold)
        │   ├── azure_search.py      # create `team5` index + push Gold → index
        │   └── run_pipeline.py      # orchestrator (--download→Bronze→Silver→Gold→--index)
        │
        ├── aisearch/                # ←★ the serving layer (read-side over Azure AI Search)
        │   ├── search.py            # createEmbedding, vector_search, hybrid_search
        │   └── rag.py               # answer(): retrieve → ground → LLM → citations
        │
        ├── evaluation/              # ←★ offline RAG quality scoring (heuristics + LLM-judge)
        │   ├── __init__.py          # package overview
        │   ├── metrics.py           # heuristic faithfulness (SequenceMatcher) + relevance (overlap)
        │   ├── llm_judge.py         # JudgeResult + judge_answer() (LLM-as-judge, 0..5)
        │   ├── dataset.py           # EvalCase + load_jsonl()
        │   └── run_eval.py          # runner: dataset → rag.answer → scores → data/eval_outputs/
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

1. **EUR-Lex auto-download is blocked by an AWS WAF JavaScript challenge.** Both
   the `bronze.py` CELEX path and the new `downloaders.py` (`EurLexDownloader`,
   driven by `run_pipeline --download`) hit an AWS WAF JS challenge — a headless
   `requests` client gets HTTP 202 + a challenge page, not a PDF, so the
   downloader typically fetches **0 files** (it logs a warning and continues).
   **Workaround:** download the PDFs in a real browser into `data/ingest` and
   ingest them via `sources_from_directory()` (Bronze validates payloads and
   rejects empty/WAF/non-PDF responses). This is *why* downloading stays local.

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

5. **Two import roots coexist — always run from the repo root.** The serving and
   evaluation paths (`api.py`, `aisearch/`, `evaluation/`) import via
   `src.team5Rag.*` (matching the launch commands, e.g.
   `uv run uvicorn src.team5Rag.api.api:app` and
   `uv run python -m src.team5Rag.evaluation.run_eval`); the
   `team5Rag.databricks.*` package imports via the **bare** `team5Rag.*` root
   because it also runs standalone as a wheel / Databricks job (e.g.
   `uv run python -m team5Rag.databricks.run_pipeline`). **Launch everything from
   the repo root** so both roots resolve. This is also why `run_eval` is *not* a
   console-script.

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

9. **The corpus is whatever you've ingested.** The `team5` index currently holds
   **~942 chunks** from a prior run, so the API answers today without
   re-ingesting. Questions about regulations not in the index will correctly
   return "insufficient information"; ingest more PDFs to broaden coverage.

10. **Legacy endpoints use a different backend.** `/ask` and `/search` run the
    older local-ChromaDB RAG, not Azure AI Search. The UI uses `/query`; treat
    `/ask` and `/search` as deprecated.

11. **No container this round — by design (a read/write split).** There is no
    `Dockerfile`, `docker-compose.yml`, `CONTAINER.md`, or `host.docker.internal`
    anywhere, and there is **no local/cloud LLM "backend" toggle** (`/query` has
    no `backend` field; the LLM is cloud Azure OpenAI only). The deployment is
    deliberately split into two halves that don't share a process:
    - **Write path (ingestion):** download → Bronze/Volume → Silver → Gold →
      push to the `team5` Azure AI Search index. This runs **locally** via
      `run_pipeline --driver` or as a **Databricks job** — it needs Databricks
      auth (OAuth profile) which a container can't do (no browser for OAuth, and
      PATs are disabled for this user).
    - **Read path (serving):** the FastAPI process only **serves queries** against
      Azure AI Search + Azure OpenAI. It **never needs Databricks at query
      time**. Containerising the API would buy little here and the write path
      can't be containerised cleanly, so this round ships without one.

12. **The evaluation metrics are PROXIES, run OFFLINE.** The heuristic
    faithfulness (`SequenceMatcher` string similarity) and relevance (query-term
    overlap) are cheap approximations, not ground truth; even the LLM-as-judge is
    an automated estimate. `run_eval` is a **separate offline command** (no
    `/evaluate` endpoint) that re-runs `rag.answer` over a tiny 6-case golden
    dataset — treat its numbers as a sanity signal, not a guarantee. (See
    [Section 11](#section-11--evaluation).)

---

## Section 11 — Evaluation

The evaluation harness ([`src/team5Rag/evaluation/`](src/team5Rag/evaluation/))
measures answer quality **offline**, against the *same* RAG chain the API uses.
It is completely separate from serving: it never touches the FastAPI process or
the ingestion pipeline, and there is **no `/evaluate` endpoint**.

### 11.1 What is being measured

For each case in the golden dataset, the harness runs the question through the
**System Under Test = `rag.answer(question, k)`** ([`aisearch/rag.py`](src/team5Rag/aisearch/rag.py))
and scores the resulting answer two ways:

**(a) Heuristic metrics** ([`metrics.py`](src/team5Rag/evaluation/metrics.py)) — cheap, deterministic, dependency-free:

| metric | function | formula | range | meaning |
|---|---|---|---|---|
| heuristic **faithfulness** | `evaluate_faithfulness(output, reference)` | `difflib.SequenceMatcher(None, output, reference).ratio()` | 0..1 | string similarity of the answer to the **`expected`** reference answer (a BLEU-ish overlap). Only computed when the case has an `expected` value. |
| heuristic **relevance** | `evaluate_relevance(output, query)` | `|query_terms ∩ output_terms| / |query_terms|` | 0..1 | fraction of the question's words that appear in the answer (guards an empty query → 0.0). |

These are **proxies**: string similarity ≠ true faithfulness, and word overlap
misses synonyms. They are a fast first pass, not ground truth.

**(b) LLM-as-judge** ([`llm_judge.py`](src/team5Rag/evaluation/llm_judge.py)) — the grounded scorer:

- `judge_answer(question, context, model_answer)` asks a **judge LLM** to score the answer and return strict JSON, validated into a `JudgeResult` (pydantic):
  - `relevance_score` (int 0–5) + `relevance_reason`
  - `faithfulness_score` (int 0–5, **or `None` when `context` is empty**) + `faithfulness_reason`
  - `overall_pass` (bool)
- **Thresholds:** `RELEVANCE_MIN = FAITHFULNESS_MIN = 4`. A case passes when `relevance_score >= 4` and (if context is non-empty) `faithfulness_score >= 4`; with empty context, faithfulness is ignored and relevance alone decides.
- **The judge is the project's own model** — `AzureOpenAIChatLLM().client` (the underlying LangChain `AzureChatOpenAI`), invoked with the stable `JUDGE_SYSTEM` prompt. The response is parsed defensively (markdown ```` ``` ```` fences stripped); a non-JSON or schema-invalid judge reply degrades to a failing `JudgeResult` instead of crashing the run.

### 11.2 The judge's "context" = the retrieved chunks

Crucially, the judge does **not** see the dataset's `context` field (which is
blank for this RAG). Instead, `run_eval._context_from_chunks(result["chunks_used"])`
joins the snippets of the chunks the RAG **actually retrieved** for that question
into one block, and that becomes the judge's `context`. So **faithfulness is
judged against the very evidence the system grounded its answer on** — not an
idealised reference. (When retrieval returns nothing, the context is empty and
faithfulness is reported as `None`.)

### 11.3 The golden dataset

[`data/eval/eval_dataset.jsonl`](data/eval/eval_dataset.jsonl) holds **6 golden
cases**, one JSON object per line — each `{id, question, context, expected}` with
`context` left empty (the system retrieves it at eval time) and `expected` a
short reference answer for the heuristic faithfulness metric:

| id | regulation |
|---|---|
| `gdpr-breach-72h` | GDPR Art. 33 — 72-hour breach notification |
| `gdpr-dpo-mandatory` | GDPR Art. 37 — when a DPO is mandatory |
| `gdpr-max-fines` | GDPR Art. 83 — maximum administrative fines |
| `dora-ict-risk-framework` | DORA — ICT risk-management framework |
| `dora-major-incident-report` | DORA — major ICT-incident reporting |
| `psd2-sca` | PSD2 — Strong Customer Authentication |

`dataset.load_jsonl(path)` loads these into `EvalCase` objects (blank lines
skipped).

### 11.4 The run, the summary, and the artifacts

`run_eval.run_pipeline(dataset_path, k)` iterates the cases, and for each records
`heuristic_faithfulness`, `heuristic_relevance`, the judge's
`relevance_score` / `faithfulness_score` / reasons, and `overall_pass`.
`_summarize` then aggregates:

```json
{
  "dataset": "data/eval/eval_dataset.jsonl",
  "num_cases": 6,
  "pass_rate": 1.0,
  "avg_relevance": 4.83,
  "avg_faithfulness_over_context": 4.67,
  "avg_heuristic_relevance": 0.71,
  "duration_sec": 18.42,
  "failed_cases": []
}
```

(`avg_faithfulness_over_context` averages only the cases that had retrieved
context and a non-null faithfulness score; `failed_cases` lists the ids that did
not pass.)

`_save_artifacts` writes three files to **`data/eval_outputs/`**:
- `results.json` — every per-case row (answer, scores, judge reasons).
- `results.csv` — the same rows as CSV (stdlib `csv`, no pandas).
- `summary.json` — the aggregate above.

### 11.5 How to run

From the **repo root** (it imports via `src.team5Rag.*`, so it is **not** a
console-script):

```bash
uv run python -m src.team5Rag.evaluation.run_eval
# or with overrides:
uv run python -m src.team5Rag.evaluation.run_eval --dataset data/eval/eval_dataset.jsonl --k 5
```

It prints the summary and the top failures, and leaves the artifacts in
`data/eval_outputs/`. Because it calls the real `rag.answer`, it needs the
serving credentials (Azure AI Search + Azure OpenAI) and a populated `team5`
index — but **not** Databricks.
