"""Bounded retries for synchronous HTTP requests used from async code."""

import asyncio

import requests

from geneknow.core.logging import get_logger

logger = get_logger(__name__)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
RETRYABLE_ERRORS = (
    requests.exceptions.Timeout,
    requests.exceptions.ConnectionError,
)
SEARCH_RETRY_DELAYS = (5, 10)
FULLTEXT_RETRY_DELAYS = (5,)


async def _run_with_retries(
    request,
    *,
    delays: tuple[int, ...],
    label: str,
) -> requests.Response:
    attempts = len(delays) + 1
    for attempt in range(attempts):
        try:
            response = await request()
        except RETRYABLE_ERRORS as exc:
            if attempt == attempts - 1:
                raise
            logger.debug(
                "http: %s attempt %d/%d failed: %s; retrying in %ss",
                label, attempt + 1, attempts, exc, delays[attempt])
            await asyncio.sleep(delays[attempt])
            continue

        if response.status_code in RETRYABLE_STATUS and attempt < attempts - 1:
            logger.debug(
                "http: %s attempt %d/%d returned HTTP %s; retrying in %ss",
                label, attempt + 1, attempts,
                response.status_code, delays[attempt])
            await asyncio.sleep(delays[attempt])
            continue

        return response

    raise RuntimeError("retry loop exhausted without a response")


async def get_with_retries(
    url: str,
    *,
    lock,
    delays: tuple[int, ...],
    label: str,
    **kwargs,
) -> requests.Response:
    async def request():
        async with lock:
            return await asyncio.to_thread(requests.get, url, **kwargs)

    return await _run_with_retries(request, delays=delays, label=label)


async def head_with_retries(
    url: str,
    *,
    lock,
    delays: tuple[int, ...],
    label: str,
    **kwargs,
) -> requests.Response:
    async def request():
        async with lock:
            return await asyncio.to_thread(requests.head, url, **kwargs)

    return await _run_with_retries(request, delays=delays, label=label)
