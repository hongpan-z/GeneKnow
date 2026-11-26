"""Offline tests for Europe PMC metadata retry behavior."""
import asyncio
from unittest.mock import MagicMock

import pytest
import requests

import geneknow.api.europepmc as europepmc


class FakeAsyncIO:
    def __init__(self, lock):
        self.sleeps = []
        self.lock_states = []
        self._lock = lock

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.lock_states.append((seconds, self._lock.locked()))

    async def to_thread(self, func, *args, **kwargs):
        return func(*args, **kwargs)


def make_response(status=200, payload=None):
    response = MagicMock()
    response.status_code = status
    response.json.return_value = payload if payload is not None else {
        "resultList": {"result": [{"pmid": "123"}]}
    }
    return response


def install_fakes(monkeypatch, lock, get_impl):
    calls = []

    def fake_get(url, timeout=None):
        calls.append((url, timeout))
        return get_impl(len(calls))

    fake_async = FakeAsyncIO(lock)
    monkeypatch.setattr(europepmc.requests, "get", fake_get)
    monkeypatch.setattr(europepmc, "asyncio", fake_async)
    return calls, fake_async


def test_retry_delays_are_five_and_ten_seconds():
    assert europepmc.EUROPEPMC_RETRY_DELAYS == (5, 10)


async def test_success_first_attempt(monkeypatch):
    lock = asyncio.Lock()
    calls, fake_async = install_fakes(
        monkeypatch, lock, lambda n: make_response())

    result = await europepmc.get_metadata_from_europepmc(lock, pmid="123")

    assert result == [{"pmid": "123"}]
    assert len(calls) == 1
    assert fake_async.sleeps == [0.1]


async def test_timeout_then_success(monkeypatch):
    lock = asyncio.Lock()

    def get_impl(n):
        if n == 1:
            raise requests.exceptions.Timeout("timed out")
        return make_response()

    calls, fake_async = install_fakes(monkeypatch, lock, get_impl)

    result = await europepmc.get_metadata_from_europepmc(lock, pmid="123")

    assert result == [{"pmid": "123"}]
    assert len(calls) == 2
    assert fake_async.sleeps == [5, 0.1]


async def test_three_timeouts_raise_after_two_retries(monkeypatch):
    lock = asyncio.Lock()

    def get_impl(n):
        raise requests.exceptions.Timeout("timed out")

    calls, fake_async = install_fakes(monkeypatch, lock, get_impl)

    with pytest.raises(requests.exceptions.Timeout):
        await europepmc.get_metadata_from_europepmc(lock, pmid="123")

    assert len(calls) == 3
    assert fake_async.sleeps == [5, 10]
    assert all(
        not locked for seconds, locked in fake_async.lock_states
        if seconds in (5, 10)
    )


async def test_503_is_retried_then_returns_empty(monkeypatch):
    lock = asyncio.Lock()

    def get_impl(n):
        return make_response(status=503)

    calls, fake_async = install_fakes(monkeypatch, lock, get_impl)

    result = await europepmc.get_metadata_from_europepmc(lock, pmid="123")

    assert result == ""
    assert len(calls) == 3
    assert fake_async.sleeps == [0.1, 5, 0.1, 10, 0.1]
    assert all(
        not locked for seconds, locked in fake_async.lock_states
        if seconds in (5, 10)
    )


async def test_429_is_retried(monkeypatch):
    lock = asyncio.Lock()

    def get_impl(n):
        if n == 1:
            return make_response(status=429)
        return make_response()

    calls, fake_async = install_fakes(monkeypatch, lock, get_impl)

    result = await europepmc.get_metadata_from_europepmc(lock, pmid="123")

    assert result == [{"pmid": "123"}]
    assert len(calls) == 2
    assert fake_async.sleeps == [0.1, 5, 0.1]


async def test_non_retryable_4xx_is_not_retried(monkeypatch):
    lock = asyncio.Lock()
    calls, fake_async = install_fakes(
        monkeypatch, lock, lambda n: make_response(status=404))

    result = await europepmc.get_metadata_from_europepmc(lock, pmid="123")

    assert result == ""
    assert len(calls) == 1
    assert fake_async.sleeps == [0.1]
