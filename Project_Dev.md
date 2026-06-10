# Project Development Rationale — The *Why* Behind the Build

> This document explains the **engineering thinking** behind the AI Regulatory
> Compliance Assistant: why each technology, pattern, and ordering was chosen,
> what problem it solves, and what alternatives were rejected and why. It assumes
> a smart reader who has never used these specific tools.
>
> Where the current prototype differs from a production ideal, this document says
> so plainly — honesty about the gaps is part of the engineering record.

---

## Section 1 — What Problem This System Solves

**The pain.** A compliance officer at an EU financial institution has to answer
questions like *"How long do we have to report a personal data breach?"* or
*"What ICT-resilience testing does DORA require?"* — correctly, quickly, and with
a **citation they can defend to a regulator**. The source material is tens of
thousands of pages of dense, cross-referencing EU legislation (GDPR, DORA, MiFID
II, PSD2, AML directives…), written in formal legal language that rarely matches
how a human phrases a question.

**What was broken before.** The status quo is a person with a PDF and `Ctrl-F`,
or an expensive legal database, manually reading and synthesizing. It's slow,
inconsistent between people, and error-prone — and the cost of being wrong is
regulatory, financial, and reputational.

**Why keyword search isn't enough.** Keyword search matches *strings*, not
*meaning*. If you search "breach reporting deadline", the regulation actually
says *"notify the supervisory authority… without undue delay and, where feasible,
not later than 72 hours."* The words "deadline" and "reporting" may not appear at
all. Legal text is full of paraphrase, synonyms, defined terms, and structure
that keyword search is blind to. It finds *documents*, not *answers*.

**Why RAG specifically.** Retrieval-Augmented Generation combines two things that
are individually insufficient:

- **Semantic retrieval** understands that "when must we report a breach" and
  "notify within 72 hours" mean the same thing — it retrieves by *meaning*.
- **A language model** then reads only those retrieved passages and writes a
  clear, synthesized answer **grounded in them**, with citations.

Compare the alternatives:

| Approach | Why it loses for compliance |
|---|---|
| **Ask an LLM directly** (no retrieval) | Hallucinates, knowledge is frozen at training time, gives no sources — unacceptable when an answer must be defensible. |
| **Fine-tune an LLM on the regulations** | Expensive, static (re-train when a regulation changes), *still* hallucinates, and can't reliably cite which article an answer came from. |
| **Keyword search alone** | Returns documents, not answers; misses semantic matches; no synthesis. |
| **RAG (this system)** | Retrieves by meaning, answers in natural language, **cites the exact source**, and updates by simply re-indexing new documents. |

RAG wins because compliance needs **both** semantic recall *and* traceability —
and RAG is the only approach that delivers both without retraining.

---

## Section 2 — Why This Architecture

### Why a pipeline instead of processing on the fly
Parsing a PDF, splitting it into chunks, and embedding each chunk is **expensive
and slow** (seconds to minutes per document, plus API cost). If we did this when
a *query* arrived, every question would re-process the entire corpus — absurd. A
**pipeline precomputes** all of that once, at write time, so a query only has to
do the cheap part: embed one short question and look it up. This is the classic
"pay once at write time so reads are fast" trade that every search system makes.

### Why separate ingestion, processing, and retrieval
These three stages have **completely different engineering profiles**:

- **Ingestion** is occasional, I/O-bound, and should be *lossless and dumb*
  (just capture the raw bytes).
- **Processing** is heavy, batch, CPU/GPU/API-bound, and *changes over time* (you
  will tune chunking and swap embedding models).
- **Retrieval** is online, latency-sensitive, and must be *fast and cheap*.

Coupling them would mean a change to chunking forces a re-download, or a slow
processing job blocks live queries. Separation lets each evolve, scale, and fail
independently.

### Why the data goes through multiple transformation stages
A raw PDF is **bytes**. A search index needs **vectors with metadata**. You can't
jump from one to the other in a single step — there's a necessary chain: *bytes →
clean text → chunks → chunks + metadata → chunks + embeddings*. Making each step
an explicit, stored stage means every intermediate result is **reusable** (rebuild
Gold without re-downloading) and **debuggable** (inspect exactly where a bad chunk
came from).

### Why a vector database is needed at all
If you "just searched the raw PDFs," you'd be back to keyword matching, and you'd
re-parse every file on every query. A **vector** is a list of numbers that encodes
*meaning*; storing vectors lets you find passages by *semantic similarity* — the
whole point. Without it, "when to report a breach" can't find "notify within 72
hours," and nothing is fast.

### Why the LLM is at the *end*, not the beginning
The LLM is the **synthesizer**, not the **searcher**. It's also the slowest and
most expensive component, and the one most prone to making things up. Put it
first (ask it directly) and you get confident, unsourced, possibly-wrong answers.
Put it last and you've already **narrowed thousands of chunks down to the handful
that actually matter** — the LLM's only job is to phrase an answer *from facts
you handed it*, never from its own memory. Retrieval is the guardrail; the LLM is
the writer.

```mermaid
flowchart LR
    PDF["Regulatory PDFs"] -->|"keep an immutable raw copy so processing is reproducible"| BRONZE["Bronze (raw)"]
    BRONZE -->|"bytes aren't searchable — turn them into clean, citable chunks"| SILVER["Silver (chunks + metadata)"]
    SILVER -->|"search needs vectors — embed each chunk once, at write time"| GOLD["Gold (chunks + vectors)"]
    GOLD -->|"a Delta table can't do fast similarity search — load vectors into a purpose-built index"| SEARCH["Azure AI Search"]
    Q["User question"] -->|"validate + route the request"| API["FastAPI"]
    API -->|"narrow the whole corpus to the few relevant chunks first"| SEARCH
    SEARCH -->|"return the top-k passages so the LLM has facts, not memory"| RAG["RAG chain"]
    RAG -->|"the LLM only phrases an answer from retrieved context"| LLM["Azure OpenAI (gpt-4.1)"]
    LLM -->|"every answer must be traceable to a source"| ANS["Answer + citations"]
    ANS --> API --> Q
```

---

## Section 3 — Why Databricks and Why From VSCode

### Why Databricks over plain local Python
Local Python is fine for one developer and a handful of files. It falls apart when
you need: to process more data than one machine's RAM holds; **governance** (who
can read which regulatory dataset); a **shared** place where the whole team and
scheduled jobs see the same tables; and lineage/auditability that a regulated
institution requires. Databricks provides managed Spark + Delta Lake + Unity
Catalog as one governed platform — and the organization already standardized on
it, so building here means the data lives where the rest of the business can use
it, not on someone's laptop.

### Why PySpark over pandas
Pandas runs on **one machine** and loads everything into memory — a few hundred
large PDFs of chunks would risk an out-of-memory crash. PySpark is a **distributed
DataFrame engine**: it spreads parsing, chunking, and embedding across a cluster
(here via `mapInPandas`, which processes partitions in parallel), and handles
datasets larger than any single node. The project brief also explicitly required
"PySpark, not local pandas pipelines" — because the design intent is to scale to a
real regulatory corpus, not a demo.

### Why Delta Lake over plain Parquet or a regular database
Plain Parquet files give you columnar storage but **no transactions, no updates,
no schema enforcement**. A regular database (Postgres) gives you transactions but
**doesn't scale to big analytical batch jobs** and doesn't integrate natively with
Spark. Delta Lake is the best of both for this workload:

- **ACID transactions** — a half-finished write never corrupts a table.
- **`MERGE`** — idempotent upserts keyed on `document_id` / `chunk_id`, so
  re-ingesting a document *updates in place* instead of creating duplicates. This
  is essential: you *will* re-run the pipeline.
- **Time travel & schema evolution** — audit history and safe column changes.
- **Native Spark + Unity Catalog integration.**

### Why the Bronze/Silver/Gold medallion architecture, not one table
One giant table would mix raw bytes, clean chunks, and vectors, and you'd lose the
ability to reprocess. The medallion pattern makes each stage a **contract**:

- **Bronze** = raw, immutable, reproducible source of truth.
- **Silver** = cleaned, chunked, enriched — the "structured" layer.
- **Gold** = AI-ready, embedded — the "consumable" layer.

Each layer reads only the one before it, so a change to chunking rebuilds Silver
and Gold **from Bronze, without re-downloading**, and a bug is isolated to one
clearly-named place.

### Why run the pipeline from VSCode (Databricks extension) instead of notebooks in the platform
This is a real software-engineering choice. Notebooks in the Databricks UI are
great for exploration but poor for building a *system*:

| Concern | Notebook in the platform | Code in VSCode (this project) |
|---|---|---|
| **Version control** | Hard to diff/review; state hides in cell outputs | Plain `.py` files in git, reviewable PRs |
| **Code reuse** | Copy-paste between cells/notebooks | Real modules/functions imported across files |
| **Local development** | Must run in the cloud UI | Edit + run locally via **databricks-connect** against a remote cluster |
| **Testing & linting** | Awkward | `pytest`, `ruff`, type checks in the IDE |
| **CI/CD** | Not pipeline-friendly | Standard Python packaging (a wheel + a Databricks Asset Bundle job) |
| **Refactoring** | Manual and risky | IDE-assisted, safe |

The result is that the pipeline is **real, testable, version-controlled software**
that *happens* to execute on Databricks — not a pile of cells. databricks-connect
is the bridge: it lets `DatabricksSession.builder…getOrCreate()` run your local
code on the remote serverless cluster, so you get IDE ergonomics *and* cluster
compute.

### Why Unity Catalog over the legacy Hive metastore
The Hive metastore is workspace-local and has only coarse, table-level permissions.
Unity Catalog gives a modern **three-level namespace** (`catalog.schema.table`),
**fine-grained governance** (row/column-level, per-principal), **lineage**, and
cross-workspace sharing — exactly the controls a financial institution needs over
regulatory data. We live under `accenture2026dbcks.team5` because that's the
governed schema the team owns.

### What the Databricks Volume is for
A **Unity Catalog Volume** is a governed filesystem for *unstructured* files
(PDFs, DOCX) inside the lake. Files go there (rather than being passed around as
loose bytes) so the raw documents are **governed, durable, and reachable by any
cluster/job** — the same access and audit story as the tables. Bronze records the
Volume path alongside the raw bytes, so the lineage from "file in the lake" to
"row in Bronze" is explicit.

---

## Section 4 — Why Each Layer Exists

### Bronze — why store raw data at all?
**The value:** Bronze is your *insurance policy and time machine*. It keeps every
document exactly as ingested — raw bytes plus provenance (source URL, authority,
timestamp).

**What goes wrong if you skip it** and parse straight to chunks: the moment you
improve your chunking or change embedding models — which you *will* do — you have
no way to reprocess without re-fetching every source. For EU regulations behind an
anti-bot wall (see Section 10), re-fetching is painful or impossible. Bronze means
you reprocess from a local lake copy, instantly.

**Why immutability matters here:** Bronze is the audit anchor. If a downstream
answer is ever questioned, you can prove exactly what source text the system had.
Mutating raw data would destroy that chain of evidence.

**What Bronze protects against:** parser bugs (reparse later), strategy changes
(rechunk later), source link-rot (the original may vanish), and the need to prove
provenance.

### Silver — why this specific set of transformations?
**Why chunking happens here** (not at ingestion, not at query time): ingestion
should be dumb, fast, and lossless — chunking is a *processing decision* that will
be tuned, so it belongs in the processing layer. And chunking at query time would
re-split the same document on every question — wasteful and slow. Chunk once,
store the result.

**Why section-aware + `RecursiveCharacterTextSplitter`** (and not the
alternatives): regulatory documents have a **strong hierarchical structure** —
Articles, paragraphs, points. The pipeline first splits on `Article N` boundaries,
then applies a recursive splitter within each section.

- vs **fixed-size splitting**: would slice mid-sentence and merge two unrelated
  Articles into one chunk, destroying legal coherence. An answer almost always
  lives *within* one Article, so Article boundaries are natural cut points.
- vs **a semantic chunker** (which embeds sentences to find topic shifts): more
  topically coherent, but **slower, non-deterministic, and it spends embedding
  calls just to chunk**. For text that is *already* explicitly structured by law,
  the structure gives you most of that coherence for free — so section-aware
  recursive is the better cost/quality trade. (A `SemanticChunker` does exist in
  the project's legacy local path; the production medallion pipeline deliberately
  uses the recursive approach. It's a config swap if priorities change.)

The recursive splitter also **bounds chunk size** (≈1000 chars, 200 overlap) so
each chunk fits the embedding model and leaves room in the LLM's context window,
while the overlap keeps a definition that straddles a boundary intact.

**Why metadata enrichment here changes what the system can do:** a bare chunk is
just text. Attaching `regulation_title`, `issuing_authority`, `section_reference`,
`source_url`, `compliance_domain` turns it into a **citable, filterable unit**.
This is what later enables "filter to EUR-Lex, Data-Protection domain" and, above
all, **citations** — without provenance, an answer is unusable in compliance.

**Why deduplication matters *specifically* for regulations:** legal corpora are
unusually repetitive — boilerplate recitals, repeated headers/footers per page,
and **regulations that quote each other**. Without dedup you (a) pay to embed the
same text many times, (b) bloat the index, and (c) **skew retrieval** — the same
passage returned in three of your top-5 slots crowds out genuinely different,
relevant context. A content-hash dedup keeps retrieval diverse.

### Gold — why generate embeddings at storage time?
**Why not embed on the fly at query time:** you'd have to embed *the whole corpus*
for every question to compare it against the query — thousands of API calls per
question. Embeddings are a property of the *documents*, so compute them **once** at
write time. At query time you only embed the *one* short question.

**Why `text-embedding-3-small` fits the domain:** it's a strong, modern general
embedding model with good multilingual behavior (useful for EU material), a solid
quality/cost ratio, and — importantly — it supports an explicit `dimensions`
parameter. Regulatory text is semantically dense but still natural language; a
high-quality general model captures it well without a specialized legal model.

**Why dimensions are explicitly fixed (1536), and what breaks if they drift:** a
vector index is built for a *fixed* vector length, and similarity is only
meaningful between vectors of the **same** dimension in the **same** space. If a
config change silently produced 1024- or 3072-dim vectors, the index would reject
the upload (best case) or similarity math would be meaningless (worse). So Gold
**pins** `dimensions=EMBEDDING_DIMENSIONS` on the embedding call and asserts the
result — the failure is caught at write time, not as garbage answers later.

**Why Gold, not Silver, feeds Azure AI Search:** search needs **vectors**, and
Silver has none. Gold is exactly *Silver + the embedding columns* — the complete,
AI-ready record. Feeding Silver would mean the search service has nothing to do
vector search with.

---

## Section 5 — Why Azure AI Search

### Why a dedicated search service over `SELECT … FROM gold` with SQL
A Delta table queried with SQL has no vector index and no relevance ranking. A
similarity query would **scan every row**, compute distance to each, and sort —
O(n) per query, with no BM25 keyword ranking and no fusion. Azure AI Search is
**purpose-built**: an inverted index for keyword (BM25), an **HNSW** graph for
vectors, result fusion, filtering, and faceting — answering in tens of
milliseconds whether the corpus is 500 chunks or 50 million. Delta is the system
of record; the search service is the read-optimized serving copy.

### Why hybrid search (keyword + vector), not one or the other
Each leg covers the other's blind spot:

- **Vector** captures *meaning* — "breach reporting deadline" finds "notify within
  72 hours." But embeddings **smooth over exact tokens**: a precise reference like
  *"Article 33"*, an acronym like *"DPO"*, or a defined legal term can get blurred
  into nearby concepts.
- **Keyword (BM25)** nails those exact, rare, highly-discriminative tokens — but
  is blind to paraphrase.

Regulatory queries routinely mix both ("what does **Article 33** require for
**breach notification**"), which is why the assignment mandates hybrid. Azure fuses
the two legs with **Reciprocal Rank Fusion (RRF)**: a chunk that ranks well on
*both* meaning and exact terms rises to the top.

### Why HNSW specifically
HNSW (Hierarchical Navigable Small World) is an **approximate nearest-neighbor**
index: a layered graph you can traverse to find near vectors in *sub-linear* time
with high recall. Exact nearest-neighbor is O(n) per query and doesn't scale.
HNSW is the production standard for vector search because it gives near-exact
recall at interactive latency.

### Why compliance queries especially benefit from hybrid
Legal language is full of **terms of art and precise references** where the exact
token carries the meaning — article numbers, defined terms, specific durations.
Pure semantic search can rank a paraphrase above the literal article you asked
for; pure keyword search misses the paraphrase entirely. **What BM25 adds** is
exact-term precision and rare-term weighting: a specific article number is rare in
the corpus and therefore highly informative — BM25 rewards it, embeddings
normalize it away. Hybrid keeps both signals.

---

## Section 6 — Why The RAG Approach

### Why RAG over fine-tuning the LLM
Regulations **change**, and a compliance tool must reflect the current text and
**prove** where an answer came from. Fine-tuning bakes knowledge into weights:
it's expensive, must be redone when the law changes, *still* hallucinates, and
can't reliably attribute an answer to a specific article. RAG updates by simply
**re-indexing** new documents, and because the answer is built from retrieved
passages, **citation is built in**. For a domain where "where does it say that?"
is the whole point, retrieval beats retraining.

### Why the context window is built the way it is
The RAG chain renders the retrieved chunks as a **numbered, labeled context
block** — each entry headed with its regulation, article, authority, and date,
followed by the chunk text. This structure does two jobs: it lets the model
**reference sources by number**, and it lets us **map the answer back to
citations**. Chunks are ordered by relevance so the most pertinent text is most
prominent.

### Why grounding is non-negotiable here
In most apps a hallucination is annoying. In compliance it's **dangerous**: a
confidently wrong breach-notification deadline could lead an institution to miss a
legal obligation, with regulatory and financial consequences. So grounding is
enforced in **two independent places**:

1. The LLM's system prompt forbids using any knowledge outside the provided
   context and instructs it to answer *"The provided documents do not contain
   sufficient information…"* when the answer isn't present.
2. The RAG chain **short-circuits**: if retrieval returns zero chunks, it returns
   that same message and **never calls the LLM at all**.

Defense in depth, because the one property this system cannot get wrong is making
up law.

### Why citations are returned alongside the answer
A compliance officer cannot act on an unsourced claim — they must **verify against
the source**. Returning `{regulation_title, article, source_url}` with every
answer turns the system from "a chatbot that sounds authoritative" into "a research
assistant that shows its work." The citation is what makes the answer *usable* for
a decision.

### Why the prompt is structured this way — and what happens if you remove the grounding instructions
The prompt sets a strict **system role** ("answer exclusively from the retrieved
context, never speculate") and supplies the question + numbered context. Remove the
grounding instructions and the model reverts to its **training knowledge**: it will
happily answer from a frozen, possibly-outdated memory of the law, stop saying "I
don't know," and produce fluent text with **no fidelity to the actual documents** —
the exact failure mode the whole system exists to prevent.

---

## Section 7 — Why FastAPI and The API Design

### Why FastAPI over Flask or Django
- **vs Flask:** Flask is minimal but you bolt on request validation, serialization,
  and API docs yourself. FastAPI has **Pydantic validation** and **automatic
  OpenAPI/Swagger docs** built in — bad input becomes a clean `422` for free, and
  `/docs` is a live, interactive API console.
- **vs Django:** Django is a batteries-included web *framework* (ORM, admin,
  templating) built for server-rendered apps. We need a thin JSON API in front of
  Azure services — Django's weight buys nothing here.

FastAPI is the right size: typed, self-documenting, fast.

### Why async matters here — and the honest current state
This workload is **I/O-bound**: a `/query` spends almost all its time *waiting* on
Azure AI Search and Azure OpenAI, not using CPU. An async server can hold many
such waits concurrently on one worker without a thread per request — ideal for
fan-out to slow external services.

**Honest caveat:** the endpoints in this project are written as **synchronous**
`def` handlers, which FastAPI runs in a threadpool. That's perfectly fine for a
prototype's concurrency, and it keeps the code simple (the Azure SDKs used are
synchronous). To truly exploit async at high concurrency you'd switch to
`async def` handlers with async SDK clients — a deliberate, easy upgrade left for
when load demands it. The point is that FastAPI *gives us that path* without a
rewrite.

### Why each endpoint exists (the business need)
- **`POST /query`** — the product itself: ask a question, get a grounded, cited
  answer. Everything else exists to serve this.
- **`GET /health`** — operability: is the system actually able to answer right now?
- **`POST /ingest`** — administration: add new regulations to the corpus without
  touching code.
- **`GET /`** — serves the UI so the whole thing is usable from a browser.
- **`GET /ask`, `GET /search`** — legacy endpoints from the earlier local-ChromaDB
  design, retained for backward compatibility; the product uses `/query`.

### Why `/health` is not optional for production
In any real deployment something **orchestrates** the service — a load balancer,
Kubernetes, a uptime monitor. They need a cheap endpoint to ask "is this instance
alive and are its dependencies reachable?" so they can route traffic, restart, or
alert. Ours goes further and reports the live Azure AI Search document count plus
LLM/Databricks reachability, and the UI surfaces it as a status dot. Without a
health check, you learn the system is down **from an angry user**, not from your
monitoring.

### Why authentication matters — and what's deliberately missing
**Current state, stated plainly: there is no authentication.** That is a conscious
*prototype* tradeoff ("internal training use only"), and it is the **first thing
to add before any real exposure.** Here's the reasoning the design anticipates:

- **What auth (e.g. JWT/OAuth/SSO) would protect:** `/ingest` is expensive and
  *mutates the shared index* — it must be restricted to authorized operators.
  `/query` consumes paid LLM/search calls and could be abused or used to probe
  sensitive material — it needs per-user identity for rate-limiting and audit. In
  a financial institution you'd also enforce **per-user access control** (who may
  query which regulatory dataset), tied back to Unity Catalog's governance.
- **Why JWT is the natural fit:** a JWT (a signed token carrying the caller's
  identity/claims) lets each request be authenticated *statelessly* — the API
  verifies the signature without a session store, which suits a horizontally-scaled
  service behind a load balancer, and integrates with the institution's existing
  identity provider (SSO).

The honest summary: the architecture is *ready* for auth (a single dependency on
each route), but the prototype ships without it on purpose — see Section 10.

### Why CORS is configured the way it is, and what breaks without it
Browsers enforce the **same-origin policy**: by default, JavaScript on a page may
not call an API on a different origin (scheme/host/port). The UI fetches `/query`
and `/health`, so the API sends CORS headers permitting it. **Without CORS**, the
browser blocks the `fetch` and the UI shows errors even though the API is healthy.
We currently allow **all origins (`*`)** so the page works whether served from the
API itself, a `file://`, or another host — convenient for a prototype, but **too
permissive for production**, where you'd restrict it to the specific UI origin(s)
to prevent any site from calling your API from a user's browser.

---

## Section 9 — Why These Dependencies

For each library: not *what* it does, but *why it was the right choice here*.

- **PySpark** — the distributed compute engine. Chosen because the pipeline must
  scale beyond one machine's memory and parallelize parsing/embedding; pandas
  can't. It's also the native language of Databricks.
- **Delta Lake (delta-spark)** — the table format under every medallion table.
  Chosen over plain Parquet for ACID + `MERGE` (idempotent re-ingestion) + time
  travel; over a classic RDBMS for Spark-native analytical scale.
- **databricks-connect** — runs local Spark code against the remote cluster. This
  single library *is* the "develop in VSCode, execute on Databricks" story; without
  it you'd be stuck in browser notebooks.
- **databricks-sdk** — the official, typed client for workspace operations,
  specifically uploading raw files to the **Volume**. Chosen over hand-rolled REST
  calls for typing, auth handling, and forward-compatibility.
- **openai (AzureOpenAI client)** — the official client for Azure OpenAI embeddings
  and chat. Chosen over raw HTTP because it handles auth, retries, batching, and
  request/response typing, and supports the `dimensions` parameter we rely on.
- **azure-search-documents** — the official Azure AI Search SDK. Chosen over the
  REST API because index schemas, vector fields, and vector queries are
  fiddly — typed models (`SearchField`, `VectorizedQuery`, HNSW config) make them
  correct and readable.
- **langchain-text-splitters** — provides `RecursiveCharacterTextSplitter`, a
  well-tuned, edge-case-hardened splitter. Chosen over writing our own because the
  separator-hierarchy logic is easy to get subtly wrong; we use just this thin
  slice rather than adopting the whole framework. (`langchain-openai` /
  `langchain-experimental` also back the legacy `AzureChatOpenAI` wrapper and the
  optional `SemanticChunker`.)
- **PyMuPDF (`fitz`)** — PDF text extraction. Chosen over `pypdf` for noticeably
  better extraction quality and speed on dense, multi-column legal PDFs, and
  because it reads cleanly from an in-memory byte stream (the cloud-friendly path).
- **python-docx** — DOCX parsing, for the non-PDF sources the corpus may include.
- **FastAPI** — the API framework (see Section 7): typed, self-documenting, async-
  capable, right-sized.
- **Pydantic / pydantic-settings** — declarative, typed validation. Powers the
  `/query` request bounds (clean `422` on bad input) and **fail-fast config
  loading** from the environment, so a misconfiguration is caught at startup, not
  mid-request.
- **python-dotenv** — loads `.env` for local secrets/config. Chosen to keep
  credentials **out of source code** (12-factor) while staying frictionless
  locally; on a cluster the same variables come from a secret scope instead.
- **requests** — the EUR-Lex/HTTP download. The ubiquitous, simple choice for a few
  straightforward GETs; no async needed for the local download step.
- **uv** — dependency and virtual-environment manager. Chosen over pip/Poetry for
  speed and a reproducible lockfile, so every developer and CI run gets identical
  dependencies — reproducibility matters in a regulated context.
- **uvicorn** — the ASGI server that actually runs FastAPI in production/dev.
- **chromadb** — a local vector store from the *earlier* design. Retained only to
  back the legacy `/ask` and `/search` endpoints; superseded by Azure AI Search for
  the production path. Kept to avoid breaking teammates' existing code.
- **ruff** (dev) — an extremely fast linter that keeps the shared codebase
  consistent without a slow pre-commit step.
- **pytest, ipykernel, databricks-dlt** (dev) — testing, notebook kernels for
  exploration, and the DLT bindings from the bundle template.

---

## Section 10 — The Engineering Tradeoffs

Honesty about what was prioritized, what was sacrificed, and what a large-scale
production system would do differently.

### What was prioritized vs. sacrificed
**Prioritized:** *correctness and traceability* (grounding + citations + the
empty-retrieval guard), *reproducibility* (the medallion pattern keeps raw bytes
so anything can be rebuilt), and *developer ergonomics* (real modules in VSCode,
testable, version-controlled).

**Sacrificed / deferred (deliberately, for a prototype):**
- **Authentication & authorization** — none yet (Section 7). The biggest gap.
- **True async + connection pooling** — handlers are sync-in-threadpool.
- **Distributed-by-default processing** — local runs use *driver mode* (the bytes
  are pulled to the local machine to parse/embed), which is simple but not how
  you'd run at scale.
- **Automated ingestion** — forced manual download (the EUR-Lex workaround, below).
- **Observability** — beyond `/health` there are no metrics/traces.
- **Answer-quality evaluation** — no automated regression/eval suite for
  retrieval or generation quality.
- **Secrets management** — `.env` locally rather than a managed vault.

### Where a production system at scale would differ
- Run Silver/Gold **distributed** on a dedicated job cluster (or as a scheduled
  Databricks job), not in driver mode inside the API process.
- **Incremental / streaming ingestion** instead of full reprocessing.
- **Auth + per-user ACLs** wired to SSO and Unity Catalog row/column security;
  **rate limiting** on `/query` and `/ingest`.
- **Lock CORS** down to known origins; put the API behind a gateway.
- **Async clients, caching** (query-embedding and answer caches), and index
  **replicas/sharding** for throughput and HA.
- A **CI/CD pipeline** that builds the wheel, runs tests, and deploys the bundle;
  an **eval harness** that fails the build if answer quality regresses.
- **Observability**: distributed tracing across API → Search → LLM, cost metrics,
  and alerting.

### What the EUR-Lex workaround costs the system
EU regulations on EUR-Lex now sit behind an **AWS WAF JavaScript challenge**, so a
headless client can't auto-download them. The system therefore **reads
already-downloaded local files** (a human fetches the PDF in a browser and drops it
in `data/ingest/`). The cost is **loss of end-to-end automation**: the corpus
can't auto-refresh when a regulation is amended, ingestion has a manual step, and
there's a **staleness risk** if no one re-downloads. The "downloading stays local"
property is *forced by the wall*, not freely chosen — though it does keep the
heavy cloud pipeline cleanly separated from the fragile fetch step.

### What it would take to be fully production-grade at a large financial institution
- **Security & identity:** SSO/JWT auth, per-dataset authorization, full audit
  logging of who asked what and what sources were returned.
- **Governance & compliance:** data-residency controls, PII handling, model
  governance (versioning the embedding model and LLM, with sign-off), and
  **human-in-the-loop review** for high-stakes answers.
- **Reliability:** HA/DR for the index and API, defined SLAs, automated failover.
- **Quality assurance:** a curated evaluation set with regulatory experts, ongoing
  grounding/hallucination testing, and guardrails — plus **legal sign-off** that
  the grounding guarantees are sufficient for the institution's risk appetite.
- **Operations:** cost controls on LLM/search spend, change management for the
  regulatory corpus, and monitoring/alerting across the whole chain.

The current system is a **correct, well-structured prototype that proves the
architecture end to end** — and is honest about the production hardening that
remains.
