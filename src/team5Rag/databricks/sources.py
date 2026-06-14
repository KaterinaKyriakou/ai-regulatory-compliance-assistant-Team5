"""
sources.py  —  CONFIGURED EU REGULATORY SOURCES
===============================================

The Bronze layer ingests from a *configured* list of sources. Each entry
carries the provenance metadata (issuing authority, category, compliance
domain, version) that we cannot reliably parse out of the document body, so we
attach it at ingestion time and let it flow Bronze -> Silver -> Gold -> Azure
AI Search (where it becomes filterable/facetable).

Most EU legislation is fetched from **EUR-Lex** by its CELEX number (see
``examples/ex1.py``). Direct-URL sources (e.g. an EBA/ECB PDF) are also
supported via the ``url`` field for documents that are not on EUR-Lex.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# File extensions we know how to parse in the Silver layer.
_KNOWN_SUFFIXES = {"pdf", "docx", "html", "htm", "json", "xml"}


@dataclass(frozen=True)
class RegulatorySource:
    """One configured regulatory document to ingest.

    Exactly one acquisition method must be set:
      * ``local_path`` - an already-downloaded local file (the brief's primary
        path: "downloading happens locally, then we send to Databricks"). This
        is the robust choice because EUR-Lex now sits behind an AWS WAF
        JavaScript challenge that blocks headless HTTP downloads.
      * ``celex_id``   - EUR-Lex CELEX auto-download (best-effort; may be
        WAF-blocked, in which case Bronze raises a clear error and skips it).
      * ``url``        - a direct download URL (e.g. an EBA/ECB PDF).

    The remaining fields are provenance metadata captured into Bronze and
    enriched through to Gold.
    """

    document_id: str          # stable business key, e.g. "GDPR" or "DORA"
    title: str                # human-readable regulation title
    authority: str            # issuing authority: EUR-Lex / EBA / ECB / ESMA ...
    category: str             # e.g. "Regulation", "Directive", "Guideline"
    compliance_domain: str    # e.g. "Data Protection", "Operational Resilience"
    celex_id: str | None = None
    url: str | None = None
    local_path: str | None = None
    language: str = "EN"
    version: str | None = None  # document version label, when known

    def __post_init__(self) -> None:
        if not (self.celex_id or self.url or self.local_path):
            raise ValueError(
                f"Source {self.document_id!r} needs one of local_path, celex_id or url"
            )

    @property
    def file_type(self) -> str:
        """Best-effort file extension for the artefact (drives Silver parsing)."""
        if self.local_path:
            suffix = Path(self.local_path).suffix.lstrip(".").lower()
            return suffix if suffix in _KNOWN_SUFFIXES else "pdf"
        if self.celex_id:
            return "pdf"  # EUR-Lex CELEX endpoint returns a PDF
        suffix = (self.url or "").rsplit(".", 1)[-1].lower()
        return suffix if suffix in _KNOWN_SUFFIXES else "pdf"

    @property
    def file_name(self) -> str:
        """Deterministic landing-zone filename for this source in the Volume."""
        if self.local_path:
            return Path(self.local_path).name
        if self.celex_id:
            return f"{self.celex_id}_{self.language}.pdf"
        return f"{self.document_id}.{self.file_type}"


# --- Default configured catalog of EU financial-regulation sources -----------
# Curated set of the regulations the assistant is expected to answer about
# (see the system prompt in llm.py: GDPR, DORA, MiFID II, PSD2, AML, ...).
# CELEX numbers are EUR-Lex identifiers; extend or override as needed.
DEFAULT_SOURCES: list[RegulatorySource] = [
    RegulatorySource(
        document_id="GDPR",
        title="General Data Protection Regulation (EU) 2016/679",
        authority="EUR-Lex",
        category="Regulation",
        compliance_domain="Data Protection",
        celex_id="32016R0679",
        version="2016/679",
    ),
    RegulatorySource(
        document_id="DORA",
        title="Digital Operational Resilience Act (EU) 2022/2554",
        authority="EUR-Lex",
        category="Regulation",
        compliance_domain="Operational Resilience",
        celex_id="32022R2554",
        version="2022/2554",
    ),
    RegulatorySource(
        document_id="MiFID_II",
        title="Markets in Financial Instruments Directive 2014/65/EU",
        authority="EUR-Lex",
        category="Directive",
        compliance_domain="Markets & Investment Services",
        celex_id="32014L0065",
        version="2014/65",
    ),
    RegulatorySource(
        document_id="PSD2",
        title="Payment Services Directive (EU) 2015/2366",
        authority="EUR-Lex",
        category="Directive",
        compliance_domain="Payments",
        celex_id="32015L2366",
        version="2015/2366",
    ),
    RegulatorySource(
        document_id="AMLD5",
        title="5th Anti-Money-Laundering Directive (EU) 2018/843",
        authority="EUR-Lex",
        category="Directive",
        compliance_domain="Anti-Money Laundering",
        celex_id="32018L0843",
        version="2018/843",
    ),
]


def get_default_sources() -> list[RegulatorySource]:
    """Return a copy of the default configured (CELEX) source list.

    NB: EUR-Lex now enforces an AWS WAF JavaScript challenge, so these CELEX
    auto-downloads may be blocked from a headless client. For reliable
    ingestion, download the PDFs locally (browser) and use
    :func:`sources_from_directory` or per-source ``local_path``.
    """
    return list(DEFAULT_SOURCES)


def sources_from_directory(
    directory: str,
    *,
    authority: str = "EUR-Lex",
    category: str = "Regulation",
    compliance_domain: str = "General",
    language: str = "EN",
) -> list[RegulatorySource]:
    """Build sources from already-downloaded files in a local directory.

    This is the brief's primary ingestion path — obtain the documents locally
    (manually / via browser, bypassing the EUR-Lex WAF), drop them in a folder,
    and ship them to Databricks. Each parseable file becomes one source whose
    ``document_id`` is the filename stem. Provenance defaults can be overridden
    per call; refine per-file metadata afterwards if needed.
    """
    base = Path(directory)
    if not base.exists():
        raise FileNotFoundError(f"Source directory does not exist: {directory}")

    sources: list[RegulatorySource] = []
    for path in sorted(p for p in base.rglob("*") if p.is_file()):
        if path.suffix.lstrip(".").lower() not in _KNOWN_SUFFIXES:
            continue
        sources.append(
            RegulatorySource(
                document_id=path.stem,
                title=path.stem,
                authority=authority,
                category=category,
                compliance_domain=compliance_domain,
                local_path=str(path),
                language=language,
            )
        )
    return sources
