"""Pytest configuration for test_scripts.

The ignored modules are manual/integration scripts that call external services
at import time or are only meant to be run directly (``python file.py``).
"""

collect_ignore = [
    "test_europepmc.py",
    "test_extract_claims.py",
    "test_format_synopsis.py",
    "test_generate_brief_from_summary.py",
    "test_paragraph_extraction.py",
    "test_pmc_xml.py",
    "test_pubmed.py",
    "test_scopus.py",
    "test_summarize_passage.py",
    "test_verify_article_summary.py",
]
