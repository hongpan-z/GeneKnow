"""Tests for query-id logging and stable gene ordering."""

import asyncio
import io
from contextlib import redirect_stdout

import pandas as pd

from geneknow.core.config import CONFIG
from geneknow.core.logging import (
    bind_query, configure_logging, get_logger, register_query,
)
from geneknow.processing.text import read_in_gene_list
from geneknow.utils.helpers import initialize_output_files, write_report_entry


def test_read_in_gene_list_preserves_first_seen_order(tmp_path):
    gene_file = tmp_path / "genes.txt"
    gene_file.write_text("BRCA1\nTP53\nBRCA1\nEGFR\n", encoding="utf-8")

    assert read_in_gene_list(gene_file) == ["BRCA1", "TP53", "EGFR"]


def test_console_and_file_logs_carry_query_id(tmp_path):
    log_file = tmp_path / "geneknow.log"
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        configure_logging(log_file)
        register_query(2, "SOX2", "SOX2 AND glioblastoma")
        logger = get_logger("geneknow.test")
        with bind_query(2):
            logger.warning("search: no results")
            try:
                raise ValueError("boom")
            except ValueError:
                logger.exception("verify: failed")

    console = buffer.getvalue()
    file_log = log_file.read_text(encoding="utf-8")

    assert "[q2]" in console
    assert "SOX2" not in console
    assert "Traceback" not in console
    assert "[q2] gene=SOX2" in file_log
    assert "Traceback" in file_log

    configure_logging()


def test_report_csv_includes_query_id(tmp_path):
    project_dir = tmp_path / "project"
    asyncio.run(initialize_output_files(project_dir, "discover"))

    report = {
        "QueryID": 3,
        "Gene": "SOX2",
        "Summary": "summary",
        "PMID": "123",
        "References": "ref",
        "Note": "",
    }
    asyncio.run(write_report_entry(
        project_dir, report, asyncio.Lock(), "discover"))

    table = pd.read_csv(project_dir / CONFIG.REPORT_FILENAME)
    assert list(table.columns)[0] == "QueryID"
    assert table.loc[0, "QueryID"] == 3
