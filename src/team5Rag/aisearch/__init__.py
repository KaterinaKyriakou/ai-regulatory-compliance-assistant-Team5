"""
team5Rag.aisearch
=================

Serving-side layer over the Azure AI Search ``team5`` index:

- :mod:`team5Rag.aisearch.search` - query embedding + vector / hybrid retrieval.
- :mod:`team5Rag.aisearch.rag`    - the RAG chain (retrieve -> ground -> answer).

These modules are read-only against the index (no Spark, no Databricks). The
index is *populated* by the medallion pipeline
(:mod:`team5Rag.databricks.azure_search`). All credentials come from the
environment / .env via :mod:`team5Rag.databricks.config`.
"""
