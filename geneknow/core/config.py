"""Configuration constants for geneknow."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GeneKnowConfig:
    """Configuration constants for geneknow CLI tool."""

    # API settings
    OPENAI_SEMAPHORE_LIMIT: int = 100
    DEFAULT_MODEL: str = "gpt-5-mini"

    # Retrieval defaults
    DEFAULT_MAX_PAPERS: int = 3
    DEFAULT_MAX_PASSAGES: int = 3
    MAX_SEARCH_RESULTS: int = 25

    # Output markers
    NO_FUNCTION_MARKER: str = "no function revealed"

    # File paths and subdirectories
    REPORT_FILENAME: str = "GeneKnow_report.csv"
    REPORT_HTML_FILENAME: str = "GeneKnow_report.html"
    USAGE_FILENAME: str = "token_usage.csv"
    SYNOPSES_SUBDIR: str = "synopses"
    ARTICLE_SUMMARIES_SUBDIR: str = "article_summaries"
    EVIDENCE_PASSAGES_SUBDIR: str = "evidence_passages"
    INTERMEDIATE_SUBDIR: str = "intermediate"


# Global configuration instance
CONFIG = GeneKnowConfig()

# Standardized CSV headers (shared columns for both modes)
# Both discover and inspect modes use the same column structure
CSV_HEADERS = {
    "report": ["Gene", "Summary", "PMID", "References", "Note"],
    "usage": ["total_queries", "input_tokens", "output_tokens", "total_tokens", "gene"],
}
