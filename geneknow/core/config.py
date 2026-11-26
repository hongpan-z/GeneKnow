"""Configuration constants for geneknow."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class GeneKnowConfig:
    """Configuration constants for geneknow CLI tool."""

    # API settings
    OPENAI_SEMAPHORE_LIMIT: int = int(
        os.getenv("OPENAI_SEMAPHORE_LIMIT", "100"))
    DEFAULT_MODEL: str = os.getenv("OPENAI_MODEL") or "gpt-5-mini"
    OPENAI_BASE_URL: str | None = os.getenv("OPENAI_BASE_URL") or None
    OPENAI_STORE: bool = False
    REQUEST_TIMEOUT: float = float(os.getenv("OPENAI_TIMEOUT", "120"))
    MAX_RETRIES: int = int(os.getenv("OPENAI_MAX_RETRIES", "3"))

    # Retrieval defaults
    DEFAULT_MAX_PAPERS: int = 3
    DEFAULT_MAX_PASSAGES: int = 3
    MAX_SEARCH_RESULTS: int = 25

    # Gene alias lookup
    DEFAULT_MAX_GENE_ALIASES: int = 2
    ALIAS_MIN_PURE_ALPHA_LEN: int = 3

    # Output markers
    NO_FUNCTION_MARKER: str = "no function revealed"

    # File paths and subdirectories
    REPORT_FILENAME: str = "GeneKnow_report.csv"
    REPORT_HTML_FILENAME: str = "GeneKnow_report.html"
    PRERUN_REPORT_FILENAME: str = "prerun_report.csv"
    LOG_FILENAME: str = "geneknow.log"
    USAGE_FILENAME: str = "token_usage.csv"
    SYNOPSES_SUBDIR: str = "synopses"
    ARTICLE_SUMMARIES_SUBDIR: str = "article_summaries"
    EVIDENCE_PASSAGES_SUBDIR: str = "evidence_passages"
    FULLTEXT_SUBDIR: str = "fulltext"
    INTERMEDIATE_SUBDIR: str = "intermediate"


# Global configuration instance
CONFIG = GeneKnowConfig()

# Standardized CSV headers (shared columns for both modes)
# Both discover and inspect modes use the same column structure
CSV_HEADERS = {
    "report": ["QueryID", "Gene", "Summary", "PMID", "References", "Note"],
    "usage": ["total_queries", "input_tokens", "output_tokens", "total_tokens", "gene"],
}
