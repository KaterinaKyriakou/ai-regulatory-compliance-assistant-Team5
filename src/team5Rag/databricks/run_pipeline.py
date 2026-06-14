"""
run_pipeline.py  —  MEDALLION ORCHESTRATOR
==========================================

Runs the full Team 5 medallion pipeline end to end:

    Bronze (download + Volume + raw Delta)
      -> Silver (parse + chunk + enrich + dedup)
        -> Gold (embed)
          -> [optional] push to Azure AI Search

Runs both **locally** (via databricks-connect, the dry-run path) and as a
**Databricks job/notebook** (where the global ``spark`` is reused).

Examples
--------
Local, full run::

    uv run python -m team5Rag.databricks.run_pipeline

Local dry-run, driver-side parse/embed, no AI Search push::

    uv run python -m team5Rag.databricks.run_pipeline --driver --no-index

As a Databricks job, point a ``spark_python_task`` at this module (the global
``spark`` is picked up automatically).
"""

from __future__ import annotations

import argparse
import logging

from team5Rag.databricks import bronze, config, gold, silver

logger = logging.getLogger(__name__)


def run(
    spark=None,
    *,
    sources=None,
    distributed: bool = True,
    push_to_index: bool = False,
) -> dict:
    """Execute Bronze -> Silver -> Gold (+ optional index push).

    Parameters
    ----------
    sources:
        Optional list of :class:`RegulatorySource` to ingest. ``None`` uses the
        default configured catalog. (The API's /ingest passes a list built from
        a local directory via ``sources_from_directory``.)
    distributed:
        ``True`` runs Silver/Gold parse+embed on Spark executors (production);
        ``False`` runs them driver-side (local dry-run / small data).
    push_to_index:
        When ``True``, also push the Gold table to the Azure AI Search index
        (requires azure-search-documents + AI_SEARCH_API_KEY).

    Returns a summary dict of row counts per layer.
    """
    spark = spark or config.get_spark()
    logger.info("Starting medallion pipeline -> %s.%s", config.CATALOG, config.SCHEMA)

    bronze_count = bronze.ingest_bronze(spark, sources=sources)
    silver_count = silver.transform_silver(spark, distributed=distributed)
    gold_count = gold.build_gold(spark, distributed=distributed)

    summary = {
        "bronze_documents": bronze_count,
        "silver_chunks": silver_count,
        "gold_embedded_chunks": gold_count,
        "indexed_documents": 0,
    }

    if push_to_index:
        from team5Rag.databricks import azure_search

        summary["indexed_documents"] = azure_search.push_gold_to_index(spark)

    logger.info("Medallion pipeline complete: %s", summary)
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Team5 medallion (Bronze/Silver/Gold) pipeline")
    parser.add_argument(
        "--driver",
        action="store_true",
        help="Run Silver/Gold parse+embed on the driver (local dry-run) instead of distributed.",
    )
    parser.add_argument(
        "--index",
        dest="push_to_index",
        action="store_true",
        help="Also push the Gold table into the Azure AI Search index.",
    )
    parser.add_argument(
        "--no-index",
        dest="push_to_index",
        action="store_false",
        help="Do not push to Azure AI Search (default).",
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Local folder of documents to ingest (default: data/ingest). Falls back to the "
        "configured CELEX sources if the folder is missing/empty.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="First download the default EU regulation catalog into the ingest folder "
        "(data/ingest) via downloaders.py, then ingest it. Best-effort — EUR-Lex may "
        "block the headless client (AWS WAF); if so, download the PDFs manually into the "
        "folder and re-run without --download.",
    )
    parser.set_defaults(push_to_index=False)
    return parser.parse_args(argv)


def _resolve_sources(source_dir: str | None):
    """Build sources from a local folder, falling back to the default catalog."""
    from team5Rag.databricks.sources import sources_from_directory

    target = source_dir or config.INGEST_DIR
    try:
        sources = sources_from_directory(target)
    except FileNotFoundError:
        sources = []
    if sources:
        logger.info("Ingesting %d document(s) from %s", len(sources), target)
        return sources
    logger.warning("No documents found in %s; using the default configured (CELEX) sources", target)
    return None


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args(argv)
    if args.download:
        # Step 0 (local): populate the ingest folder via the class-based downloader.
        from team5Rag.databricks.downloaders import DownloadManager

        target = args.source_dir or config.INGEST_DIR
        results = DownloadManager(output_dir=target).load()
        logger.info("Downloaded %d document(s) into %s", len(results), target)
        if not results:
            # --download is best-effort, NOT a WAF workaround: when EUR-Lex blocks
            # the headless client, 0 files land and ingestion then has nothing new.
            logger.warning(
                "--download fetched 0 files (EUR-Lex likely served an anti-bot challenge). "
                "Download the documents manually in a browser into %s, then re-run without --download.",
                target,
            )
    sources = _resolve_sources(args.source_dir)
    run(distributed=not args.driver, sources=sources, push_to_index=args.push_to_index)


if __name__ == "__main__":
    main()
