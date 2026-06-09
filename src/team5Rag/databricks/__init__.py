"""
team5Rag.databricks
===================

Databricks **medallion** (Bronze -> Silver -> Gold) implementation of the
EU Regulatory Compliance Assistant ingestion pipeline for **Team 5**.

This sub-package takes the *local* RAG pipeline that already lives in
``src/team5Rag`` (ChromaDB + local file readers) and moves the data processing
into Databricks + Azure, keeping only the *download* of source documents local
(per the project brief).

Layers
------
- :mod:`team5Rag.databricks.bronze` - raw ingestion into
  ``accenture2026dbcks.team5.bronze_regulatory_documents``
- :mod:`team5Rag.databricks.silver` - parsed + chunked + enriched into
  ``accenture2026dbcks.team5.silver_document_chunks``
- :mod:`team5Rag.databricks.gold`   - embedded + AI-ready into
  ``accenture2026dbcks.team5.gold_embedded_chunks``
- :mod:`team5Rag.databricks.azure_search` - pushes Gold into the Azure AI
  Search index ``team5-regulatory-index`` (vector / hybrid retrieval).

Every catalog / schema / table / index reference is **team5**-scoped; see
:mod:`team5Rag.databricks.config` for the single source of truth.
"""
