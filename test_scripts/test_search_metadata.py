"""Offline tests for reusing Europe PMC search metadata in references."""
import asyncio
import logging
from unittest.mock import MagicMock

import requests

import geneknow.api.europepmc as europepmc
import geneknow.api.pubmed as pubmed
from geneknow.api.europepmc import format_apa_from_europepmc
from geneknow.pipeline import discovery
from geneknow.pipeline.discovery import _format_paper_citation


LITE_RECORD = {
    "id": "111",
    "pmid": "111",
    "pmcid": "PMC111",
    "doi": "10.1/example",
    "title": "Example title.",
    "authorString": "Doe J, Roe R.",
    "journalTitle": "J Test",
    "journalVolume": "12",
    "issue": "3",
    "pageInfo": "1-9",
    "pubYear": "2024",
    "citedByCount": "7",
}


class NoSleepAsyncIO:
    async def sleep(self, seconds):
        pass


def make_esearch_response(pmids):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"esearchresult": {"idlist": list(pmids)}}
    return response


async def test_search_pubmed_retains_europepmc_metadata(monkeypatch):
    async def fake_get_with_retries(*args, **kwargs):
        return make_esearch_response(["111"])

    async def fake_metadata(europepmc_lock, pmids):
        return {pmid: [dict(LITE_RECORD, pmid=pmid)] for pmid in pmids}

    monkeypatch.setattr(pubmed, "get_with_retries", fake_get_with_retries)
    monkeypatch.setattr(pubmed, "get_metadata_for_pmids", fake_metadata)
    monkeypatch.setattr(pubmed, "asyncio", NoSleepAsyncIO())

    papers = await pubmed.search_pubmed(
        query="query",
        pubmed_lock=asyncio.Lock(),
        europepmc_lock=asyncio.Lock(),
        max_results=1,
    )

    assert len(papers) == 1
    paper = papers[0]
    assert paper["pmcid"] == "PMC111"
    assert paper["europepmc_metadata"][0]["authorString"] == "Doe J, Roe R."

    citation = format_apa_from_europepmc(paper["europepmc_metadata"])
    assert "J Test" in citation
    assert "https://doi.org/10.1/example" in citation


async def test_search_pubmed_keeps_going_when_metadata_fails(monkeypatch):
    async def fake_get_with_retries(*args, **kwargs):
        return make_esearch_response(["111"])

    async def fake_metadata(europepmc_lock, pmids):
        return {pmid: [] for pmid in pmids}

    monkeypatch.setattr(pubmed, "get_with_retries", fake_get_with_retries)
    monkeypatch.setattr(pubmed, "get_metadata_for_pmids", fake_metadata)
    monkeypatch.setattr(pubmed, "asyncio", NoSleepAsyncIO())

    papers = await pubmed.search_pubmed(
        query="query",
        pubmed_lock=asyncio.Lock(),
        europepmc_lock=asyncio.Lock(),
        max_results=1,
    )

    assert papers[0]["pmcid"] == ""
    assert papers[0]["europepmc_metadata"] is None


async def test_search_europepmc_retains_med_record(monkeypatch):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "resultList": {
            "result": [
                dict(LITE_RECORD, source="MED"),
                dict(LITE_RECORD, id="999", pmid="999",
                     pmcid="PMC999", source="PPR"),
            ]
        }
    }
    monkeypatch.setattr(
        europepmc.requests, "get", lambda *args, **kwargs: response)
    monkeypatch.setattr(europepmc, "asyncio", NoSleepAsyncIO())

    papers = await europepmc.search_europepmc(
        query="query",
        pubmed_lock=asyncio.Lock(),
        europepmc_lock=asyncio.Lock(),
        max_results=2,
    )

    assert len(papers) == 1
    assert papers[0]["pmid"] == "111"
    assert papers[0]["europepmc_metadata"][0]["authorString"] == "Doe J, Roe R."


def test_format_paper_citation_uses_retained_metadata():
    paper = {
        "pmid": "111",
        "pmcid": "PMC111",
        "europepmc_metadata": [LITE_RECORD],
    }

    citation = _format_paper_citation(paper)

    assert citation.startswith("Doe, J., & Roe, R. (2024).")
    assert "J Test" in citation
    assert citation != "PMID: 111"


def test_format_paper_citation_falls_back_without_metadata(caplog):
    caplog.set_level(logging.WARNING)
    paper = {"pmid": "111", "pmcid": "PMC111", "europepmc_metadata": None}

    assert _format_paper_citation(paper) == "PMID: 111"
    assert "No Europe PMC metadata retained" in caplog.text


def test_discovery_no_longer_imports_metadata_lookup():
    assert not hasattr(discovery, "get_metadata_from_europepmc")


def make_batch_response(records):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"resultList": {"result": records}}
    return response


def test_get_metadata_for_pmids_uses_one_batch(monkeypatch):
    calls = []

    async def fake_get_with_retries(url, **kwargs):
        calls.append(kwargs["params"])
        return make_batch_response([
            dict(LITE_RECORD, id="111", pmid="111"),
            dict(LITE_RECORD, id="222", pmid="222", pmcid="PMC222"),
        ])

    monkeypatch.setattr(europepmc, "get_with_retries", fake_get_with_retries)
    monkeypatch.setattr(europepmc, "asyncio", NoSleepAsyncIO())

    result = asyncio.run(europepmc.get_metadata_for_pmids(
        asyncio.Lock(), ["111", "222", "111"]))

    assert set(result) == {"111", "222"}
    assert result["222"][0]["pmcid"] == "PMC222"
    assert len(calls) == 1
    assert "EXT_ID:111" in calls[0]["query"]
    assert "EXT_ID:222" in calls[0]["query"]
    assert calls[0]["pageSize"] == 2


def test_get_metadata_for_pmids_chunks_requests(monkeypatch):
    calls = []

    async def fake_get_with_retries(url, **kwargs):
        calls.append(kwargs["params"])
        return make_batch_response([])

    monkeypatch.setattr(europepmc, "get_with_retries", fake_get_with_retries)
    monkeypatch.setattr(europepmc, "asyncio", NoSleepAsyncIO())

    asyncio.run(europepmc.get_metadata_for_pmids(
        asyncio.Lock(), ["111", "222"], batch_size=1))

    assert len(calls) == 2


def test_get_metadata_for_pmids_falls_back_on_batch_failure(monkeypatch):
    async def fail_batch(*args, **kwargs):
        raise requests.exceptions.ConnectionError("down")

    async def fake_metadata(europepmc_lock, pmid=None):
        return [dict(LITE_RECORD, pmid=pmid)]

    monkeypatch.setattr(europepmc, "get_with_retries", fail_batch)
    monkeypatch.setattr(europepmc, "get_metadata_from_europepmc", fake_metadata)
    monkeypatch.setattr(europepmc, "asyncio", NoSleepAsyncIO())

    result = asyncio.run(europepmc.get_metadata_for_pmids(
        asyncio.Lock(), ["111", "222"]))

    assert result["111"][0]["pmid"] == "111"
    assert result["222"][0]["pmid"] == "222"
