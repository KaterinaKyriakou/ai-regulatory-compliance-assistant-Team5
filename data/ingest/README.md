# Ingestion drop-folder

**Put the regulatory documents you want the assistant to learn here**
(`.pdf`, `.docx`, `.html`, `.json`, `.xml`), then trigger ingestion.

EU PDFs: download them in a browser from EUR-Lex (the automated download is
blocked by an anti-bot wall) and drop the file here. The filename (without
extension) becomes the document id, e.g. `32016R0679_EN.pdf` → `32016R0679_EN`.

## Ingest them

**From the command line (no server needed):**
```bash
uv run python -m team5Rag.databricks.run_pipeline --driver --index
```

**Or via the running API:**
```bash
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d "{}"
```

Both default to this folder. Then ask a question in the UI
(http://localhost:8000) or check progress at http://localhost:8000/health.
