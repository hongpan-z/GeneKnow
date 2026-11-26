"""Simulated tests for HTTP retries and full-text fallback logging."""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import requests

from geneknow.api import pubmed
from geneknow.core import http
from geneknow.processing import retrieval


async def _no_sleep_async(_):
    return None


def _response(status_code=200, text=""):
    return SimpleNamespace(
        status_code=status_code,
        text=text,
        raise_for_status=lambda: None,
        json=lambda: {},
    )


def test_search_retries_three_times(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) < 3:
            raise requests.exceptions.ConnectionError("temporary")
        return _response()

    monkeypatch.setattr(http.requests, "get", fake_get)
    monkeypatch.setattr(http.asyncio, "sleep", _no_sleep_async)

    response = asyncio.run(http.get_with_retries(
        "https://example.test",
        lock=asyncio.Lock(),
        delays=http.SEARCH_RETRY_DELAYS,
        label="search test",
    ))

    assert response.status_code == 200
    assert len(calls) == 3


def test_blocking_http_does_not_block_event_loop(monkeypatch):
    def slow_get(url, **kwargs):
        time.sleep(0.2)
        return _response()

    monkeypatch.setattr(http.requests, "get", slow_get)
    ticks = 0

    async def ticker():
        nonlocal ticks
        for _ in range(10):
            await asyncio.sleep(0.01)
            ticks += 1

    async def main():
        await asyncio.gather(
            http.get_with_retries(
                "https://example.test",
                lock=asyncio.Lock(),
                delays=(),
                label="slow request",
            ),
            ticker(),
        )

    asyncio.run(main())
    assert ticks >= 5


def test_http_threads_are_bounded_by_lock(monkeypatch):
    active = 0
    max_active = 0
    guard = threading.Lock()

    def slow_get(url, **kwargs):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with guard:
            active -= 1
        return _response()

    monkeypatch.setattr(http.requests, "get", slow_get)

    async def main():
        lock = asyncio.Lock()
        await asyncio.gather(*(
            http.get_with_retries(
                "https://example.test",
                lock=lock,
                delays=(),
                label="serialized request",
            )
            for _ in range(10)
        ))

    asyncio.run(main())
    assert max_active == 1


def test_search_retries_retryable_status(monkeypatch):
    statuses = [503, 503, 200]
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return _response(status_code=statuses[len(calls) - 1])

    monkeypatch.setattr(http.requests, "get", fake_get)
    monkeypatch.setattr(http.asyncio, "sleep", _no_sleep_async)

    response = asyncio.run(http.get_with_retries(
        "https://example.test",
        lock=asyncio.Lock(),
        delays=http.SEARCH_RETRY_DELAYS,
        label="search test",
    ))

    assert response.status_code == 200
    assert len(calls) == 3


def test_search_retries_exhaust(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        raise requests.exceptions.ReadTimeout("still slow")

    monkeypatch.setattr(http.requests, "get", fake_get)
    monkeypatch.setattr(http.asyncio, "sleep", _no_sleep_async)

    try:
        asyncio.run(http.get_with_retries(
            "https://example.test",
            lock=asyncio.Lock(),
            delays=http.SEARCH_RETRY_DELAYS,
            label="search test",
        ))
    except requests.exceptions.ReadTimeout:
        pass
    else:
        raise AssertionError("expected ReadTimeout")

    assert len(calls) == 3


def test_fulltext_retries_twice(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise requests.exceptions.ConnectionError("temporary")
        return _response(text="<xml/>")

    monkeypatch.setattr(http.requests, "get", fake_get)
    monkeypatch.setattr(http.asyncio, "sleep", _no_sleep_async)

    response = asyncio.run(http.get_with_retries(
        "https://example.test/fulltext",
        lock=asyncio.Lock(),
        delays=http.FULLTEXT_RETRY_DELAYS,
        label="full text test",
    ))

    assert response.status_code == 200
    assert len(calls) == 2


def test_search_pubmed_handles_empty_batch_metadata(monkeypatch):
    fake_search_response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"esearchresult": {"idlist": ["111"]}},
    )

    async def fake_get_with_retries(*args, **kwargs):
        return fake_search_response

    async def fake_batch(*args, **kwargs):
        return {"111": []}

    monkeypatch.setattr(pubmed, "get_with_retries", fake_get_with_retries)
    monkeypatch.setattr(pubmed, "get_metadata_for_pmids", fake_batch)
    monkeypatch.setattr(pubmed.asyncio, "sleep", _no_sleep_async)

    papers = asyncio.run(pubmed.search_pubmed(
        query="test",
        pubmed_lock=asyncio.Lock(),
        europepmc_lock=asyncio.Lock(),
        max_results=1,
    ))

    assert papers[0]["pmcid"] == ""
    assert papers[0]["europepmc_metadata"] is None


def test_fulltext_fallback_has_no_warning_when_pmc_succeeds(
        monkeypatch, caplog):
    async def epmc_fail(*args, **kwargs):
        return {"xml_text": "failed", "note": "failed\n"}

    async def pmc_ok(*args, **kwargs):
        return {"xml_text": "<xml/>", "note": ""}

    monkeypatch.setattr(retrieval, "download_europepmc_xml", epmc_fail)
    monkeypatch.setattr(retrieval, "download_pmc_xml", pmc_ok)

    with caplog.at_level(logging.DEBUG, logger="geneknow"):
        result = asyncio.run(retrieval.download_paper_xml(
            "PMC1", object(), object()))

    assert result["note"] == ""
    warnings = [
        record for record in caplog.records
        if record.levelno >= logging.WARNING
        and "full text" in record.getMessage()
    ]
    assert warnings == []
    assert any(
        "Europe PMC full text unavailable" in record.getMessage()
        for record in caplog.records
    )


def test_fulltext_fallback_warns_once_when_both_fail(monkeypatch, caplog):
    async def epmc_fail(*args, **kwargs):
        return {"xml_text": "failed", "note": "epmc failed\n"}

    async def pmc_fail(*args, **kwargs):
        return {"xml_text": "failed", "note": "pmc failed\n"}

    monkeypatch.setattr(retrieval, "download_europepmc_xml", epmc_fail)
    monkeypatch.setattr(retrieval, "download_pmc_xml", pmc_fail)

    with caplog.at_level(logging.DEBUG, logger="geneknow"):
        result = asyncio.run(retrieval.download_paper_xml(
            "PMC1", object(), object()))

    assert result["note"] == "pmc failed\n"
    warnings = [
        record for record in caplog.records
        if record.levelno == logging.WARNING
        and "full text unavailable" in record.getMessage()
    ]
    assert len(warnings) == 1
