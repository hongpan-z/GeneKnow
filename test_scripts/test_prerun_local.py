"""Tests for prerun reporting, local full text, and text extraction."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from geneknow.cli import build_parser
from geneknow.utils import helpers
from geneknow.core.logging import configure_logging
from geneknow.utils.helpers import resolve_fulltext_save_dir
from geneknow.pipeline import prerun
from geneknow.processing import retrieval
from geneknow.processing.retrieval import (
    build_local_fulltext_index, download_paper_xml,
    get_evidence_passages_from_text,
)
from geneknow.processing.text import extract_paragraphs_from_text
from geneknow.utils.helpers import TargetPaperError


@pytest.fixture(autouse=True)
def reset_logging():
    yield
    configure_logging()


def make_args(tmp_path, **overrides):
    values = dict(
        command="discover",
        name="project",
        outdir=tmp_path,
        genes=["GENEA", "GENEB"],
        genes_file=None,
        context=["glioblastoma", "GBM"],
        species="human",
        auto_alias=False,
        max_aliases=2,
        search_limit=10,
        sort_cited=False,
        search_engine="pubmed",
        max_papers=2,
        max_passages=2,
        suffix_allowed=True,
        local_fulltext_dir=None,
        save_xml=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_cli_parses_prerun_and_local_fulltext(tmp_path):
    parser = build_parser()
    args = parser.parse_args([
        "discover", "-g", "GENEA", "-c", "GBM", "-n", "p",
        "--prerun", "--local-fulltext-dir", str(tmp_path),
    ])
    assert args.prerun is True
    assert args.local_fulltext_dir == tmp_path

    args = parser.parse_args([
        "inspect", "-g", "GENEA", "-c", "GBM", "-n", "p",
        "--pmid", "1", "--prerun",
    ])
    assert args.prerun is True


def test_cli_parses_save_xml(tmp_path):
    parser = build_parser()
    for command, extra in [
        ("discover", []),
        ("inspect", ["--pmid", "1"]),
    ]:
        args = parser.parse_args([
            command, "-g", "GENEA", "-c", "GBM", "-n", "p",
            "--save-xml", *extra,
        ])
        assert args.save_xml is True

    args = parser.parse_args(["discover", "-g", "GENEA", "-c", "GBM", "-n", "p"])
    assert args.save_xml is False


def test_resolve_fulltext_save_dir(tmp_path):
    project_dir = tmp_path / "project"
    args = SimpleNamespace(
        save_xml=False, local_fulltext_dir=tmp_path / "local")

    assert resolve_fulltext_save_dir(args, project_dir) is None
    assert not (project_dir / "fulltext").exists()

    args.save_xml = True
    save_dir = resolve_fulltext_save_dir(args, project_dir)
    assert save_dir == project_dir / "fulltext"
    assert save_dir.is_dir()


def test_extract_paragraphs_from_text_keeps_captions():
    text = (
        "# Results\n\nSOX2 marks glioblastoma stem cells and drives self-renewal.\n\n"
        "Figure 1. SOX2 protein is enriched in glioblastoma stem-like cells."
    )
    paragraphs = extract_paragraphs_from_text(text)
    assert any(part.startswith("SOX2 marks") for part in paragraphs)
    assert any(part.startswith("Figure 1.") for part in paragraphs)


def test_metadata_only_blocks_are_skipped():
    text = (
        "## Optional metadata\n\n"
        "PMCID: PMC1\nPMID: 1\nTitle: SOX2 in glioblastoma\n\n"
        "## Abstract\n\n"
        "SOX2 marks glioblastoma stem cells and drives self-renewal."
    )
    paragraphs = extract_paragraphs_from_text(text)
    assert paragraphs == [
        "SOX2 marks glioblastoma stem cells and drives self-renewal."
    ]


def test_single_local_paragraph_is_accepted():
    text = "SOX2 is expressed in glioblastoma stem cells and drives self-renewal."
    passage_df = get_evidence_passages_from_text(
        text, ["SOX2"], ["glioblastoma"], top_n_keep=3)
    assert passage_df is not None
    assert len(passage_df) == 1


def test_local_index_prefers_xml_and_version(tmp_path):
    (tmp_path / "PMC1.txt").write_text("txt", encoding="utf-8")
    (tmp_path / "PMC1.md").write_text("md", encoding="utf-8")
    (tmp_path / "PMC1.xml").write_text("<xml/>", encoding="utf-8")
    (tmp_path / "PMC1.2.xml").write_text("<xml/>", encoding="utf-8")
    (tmp_path / "PMC2.1.md").write_text("md1", encoding="utf-8")
    (tmp_path / "PMC2.2.md").write_text("md2", encoding="utf-8")
    (tmp_path / "not-a-paper.xml").write_text("x", encoding="utf-8")

    index = build_local_fulltext_index(tmp_path)
    assert index["PMC1"].name == "PMC1.2.xml"
    assert index["PMC2"].name == "PMC2.2.md"
    assert set(index) == {"PMC1", "PMC2"}


def test_local_fulltext_is_used_before_api_sources(tmp_path, monkeypatch):
    calls = []

    async def epmc_fail(*args, **kwargs):
        calls.append("europepmc")
        return {"xml_text": "failed", "note": "epmc failed\n"}

    async def pmc_fail(*args, **kwargs):
        calls.append("pmc")
        return {"xml_text": "failed", "note": "pmc failed\n"}

    monkeypatch.setattr(retrieval, "download_europepmc_xml", epmc_fail)
    monkeypatch.setattr(retrieval, "download_pmc_xml", pmc_fail)
    (tmp_path / "PMC1.md").write_text(
        "# Figure 1\n\nSOX2 marks glioblastoma stem cells.",
        encoding="utf-8")
    index = build_local_fulltext_index(tmp_path)

    result = asyncio.run(download_paper_xml(
        "PMC1", object(), object(), local_index=index))

    assert result["note"] == ""
    assert result["source"] == "local"
    assert result["source_format"] == "md"
    assert "SOX2" in result["xml_text"]
    assert calls == []


def test_local_miss_falls_back_to_api(tmp_path, monkeypatch):
    async def epmc_ok(*args, **kwargs):
        return {"xml_text": "<article>SOX2</article>", "note": ""}

    monkeypatch.setattr(retrieval, "download_europepmc_xml", epmc_ok)
    index = build_local_fulltext_index(tmp_path)

    result = asyncio.run(download_paper_xml(
        "PMC1", object(), object(), local_index=index))

    assert result["source"] == "europepmc"
    assert result["attempts"][0]["source"] == "local"
    assert result["attempts"][0]["note"] == "not found in local folder"


def test_api_fulltext_is_saved_as_xml(tmp_path, monkeypatch):
    async def epmc_ok(*args, **kwargs):
        return {"xml_text": "<article>SOX2</article>", "note": ""}

    monkeypatch.setattr(retrieval, "download_europepmc_xml", epmc_ok)
    save_dir = tmp_path / "saved"

    result = asyncio.run(download_paper_xml(
        "PMC1", object(), object(), save_dir=save_dir))

    assert result["saved_path"] == str(save_dir / "PMC1.xml")
    assert (save_dir / "PMC1.xml").read_text(encoding="utf-8") == (
        "<article>SOX2</article>")


def test_existing_saved_xml_is_not_overwritten(tmp_path, monkeypatch):
    async def epmc_ok(*args, **kwargs):
        return {"xml_text": "<api/>", "note": ""}

    monkeypatch.setattr(retrieval, "download_europepmc_xml", epmc_ok)
    save_dir = tmp_path / "saved"
    save_dir.mkdir()
    (save_dir / "PMC1.xml").write_text("<manual/>", encoding="utf-8")

    result = asyncio.run(download_paper_xml(
        "PMC1", object(), object(), save_dir=save_dir))

    assert result["saved_path"] == str(save_dir / "PMC1.xml")
    assert (save_dir / "PMC1.xml").read_text(encoding="utf-8") == "<manual/>"


def test_local_fulltext_is_not_copied(tmp_path, monkeypatch):
    async def epmc_fail(*args, **kwargs):
        return {"xml_text": "failed", "note": "epmc failed\n"}

    async def pmc_fail(*args, **kwargs):
        return {"xml_text": "failed", "note": "pmc failed\n"}

    monkeypatch.setattr(retrieval, "download_europepmc_xml", epmc_fail)
    monkeypatch.setattr(retrieval, "download_pmc_xml", pmc_fail)
    (tmp_path / "PMC1.md").write_text(
        "SOX2 marks glioblastoma stem cells.", encoding="utf-8")
    index = build_local_fulltext_index(tmp_path)
    save_dir = tmp_path / "saved"

    result = asyncio.run(download_paper_xml(
        "PMC1", object(), object(), local_index=index, save_dir=save_dir))

    assert result["source"] == "local"
    assert result["saved_path"] == ""
    assert not (save_dir / "PMC1.xml").exists()


def test_prerun_discover_writes_status_rows(tmp_path, monkeypatch):
    async def fake_search(query, **kwargs):
        if "GENEA" in query:
            return [
                {"pmid": "1", "pmcid": "PMC1", "title": "Paper A"},
                {"pmid": "2", "pmcid": "", "title": "No PMC"},
            ]
        return []

    async def fake_retrieve(paper_list, *args, attempt_log=None, **kwargs):
        attempt_log.append({
            "pmid": paper_list[0]["pmid"],
            "pmcid": paper_list[0]["pmcid"],
            "status": "ok",
            "source": "local",
            "saved_path": str(tmp_path / "project" / "fulltext" / "PMC1.xml"),
            "note": "",
            "passages": 2,
        })
        return {"papers_to_review": paper_list, "passage_df_list": []}

    monkeypatch.setattr(prerun, "retrieve_passages_from_papers", fake_retrieve)
    args = make_args(tmp_path)
    locks = {
        "pubmed_lock": asyncio.Lock(),
        "europepmc_lock": asyncio.Lock(),
        "scopus_lock": asyncio.Lock(),
        "pmc_lock": asyncio.Lock(),
        "ncbi_lock": asyncio.Lock(),
    }

    code = asyncio.run(prerun.async_prerun_discover(
        args, locks, {"pubmed": fake_search}))

    assert code == 0
    report = pd.read_csv(
        tmp_path / "project" / "prerun_report.csv", keep_default_na=False)
    assert set(report["Gene"]) == {"GENEA", "GENEB"}
    assert set(report["RetrievalStatus"]) >= {
        "no_pmcid", "ok", ""
    }
    assert any(
        row["RetrievalStatus"] == "ok"
        and row["FullTextSource"] == "local"
        and row["Passages"] == 2
        and row["SavedXML"].endswith("PMC1.xml")
        for _, row in report.iterrows()
    )
    assert any(
        row["SearchStatus"] == "no_results" for _, row in report.iterrows()
    )


def test_prerun_discover_passes_save_dir_only_with_flag(tmp_path, monkeypatch):
    captured = []

    async def fake_search(query, **kwargs):
        return [{"pmid": "1", "pmcid": "PMC1", "title": "Paper A"}]

    async def fake_retrieve(paper_list, *args, attempt_log=None,
                            save_dir=None, **kwargs):
        captured.append(save_dir)
        attempt_log.append({
            "pmid": paper_list[0]["pmid"],
            "pmcid": paper_list[0]["pmcid"],
            "status": "ok",
            "source": "europepmc",
            "saved_path": "",
            "note": "",
            "passages": 1,
        })
        return {"papers_to_review": paper_list, "passage_df_list": []}

    monkeypatch.setattr(prerun, "retrieve_passages_from_papers", fake_retrieve)
    locks = {
        "pubmed_lock": asyncio.Lock(),
        "europepmc_lock": asyncio.Lock(),
        "scopus_lock": asyncio.Lock(),
        "pmc_lock": asyncio.Lock(),
        "ncbi_lock": asyncio.Lock(),
    }

    off_args = make_args(tmp_path / "off", genes=["GENEA"])
    asyncio.run(prerun.async_prerun_discover(
        off_args, locks, {"pubmed": fake_search}))

    on_args = make_args(tmp_path / "on", genes=["GENEA"], save_xml=True)
    asyncio.run(prerun.async_prerun_discover(
        on_args, locks, {"pubmed": fake_search}))

    assert captured == [
        None,
        tmp_path / "on" / "project" / "fulltext",
    ]


def test_prerun_inspect_passes_save_dir_only_with_flag(tmp_path, monkeypatch):
    captured = []

    async def fake_target(args, europepmc_lock):
        return [{"pmid": "1", "pmcid": "PMC1", "title": "Target"}]

    async def fake_download(pmcid, pmc_lock, europepmc_lock,
                            *, local_index=None, save_dir=None):
        captured.append(save_dir)
        return {
            "xml_text": "SOX2 marks glioblastoma stem cells.",
            "note": "",
            "source": "europepmc",
            "source_format": "xml",
            "saved_path": "",
            "attempts": [],
        }

    monkeypatch.setattr(prerun, "get_target_paper", fake_target)
    monkeypatch.setattr(prerun, "download_paper_xml", fake_download)
    locks = {
        "europepmc_lock": asyncio.Lock(),
        "pmc_lock": asyncio.Lock(),
        "ncbi_lock": asyncio.Lock(),
    }

    off_args = make_args(
        tmp_path / "off", command="inspect", genes=["SOX2"])
    asyncio.run(prerun.async_prerun_inspect(off_args, locks))

    on_args = make_args(
        tmp_path / "on", command="inspect", genes=["SOX2"], save_xml=True)
    asyncio.run(prerun.async_prerun_inspect(on_args, locks))

    assert captured == [
        None,
        tmp_path / "on" / "project" / "fulltext",
    ]


def test_target_network_error_becomes_target_paper_error(monkeypatch):
    async def fail(*args, **kwargs):
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(helpers, "get_metadata_from_europepmc", fail)
    args = SimpleNamespace(pmid="1", pmcid=None)

    with pytest.raises(helpers.TargetPaperError):
        asyncio.run(helpers.get_target_paper(args, asyncio.Lock()))


def test_prerun_inspect_records_target_failure(tmp_path, monkeypatch):
    async def fake_target(args, europepmc_lock):
        raise TargetPaperError("no PMC version")

    monkeypatch.setattr(prerun, "get_target_paper", fake_target)
    args = make_args(tmp_path, command="inspect", genes=["GENEA", "GENEB"])
    locks = {"europepmc_lock": asyncio.Lock()}

    code = asyncio.run(prerun.async_prerun_inspect(args, locks))

    assert code == 0
    report = pd.read_csv(
        tmp_path / "project" / "prerun_report.csv", keep_default_na=False)
    assert set(report["RetrievalStatus"]) == {"paper_resolution_failed"}
    assert len(report) == 2


def test_prerun_inspect_uses_local_text(tmp_path, monkeypatch):
    async def fake_target(args, europepmc_lock):
        return [{"pmid": "1", "pmcid": "PMC1", "title": "Target"}]

    async def fake_download(pmcid, pmc_lock, europepmc_lock,
                            *, local_index=None, save_dir=None):
        return {
            "xml_text": "SOX2 marks glioblastoma stem cells.",
            "note": "",
            "source": "local",
            "source_format": "md",
            "saved_path": "",
            "attempts": [],
        }

    monkeypatch.setattr(prerun, "get_target_paper", fake_target)
    monkeypatch.setattr(prerun, "download_paper_xml", fake_download)
    args = make_args(tmp_path, command="inspect", genes=["SOX2"])
    locks = {
        "europepmc_lock": asyncio.Lock(),
        "pmc_lock": asyncio.Lock(),
        "ncbi_lock": asyncio.Lock(),
    }

    code = asyncio.run(prerun.async_prerun_inspect(args, locks))

    assert code == 0
    report = pd.read_csv(
        tmp_path / "project" / "prerun_report.csv", keep_default_na=False)
    assert report.loc[0, "Mode"] == "inspect"
    assert report.loc[0, "RetrievalStatus"] == "ok"
    assert report.loc[0, "FullTextSource"] == "local"
