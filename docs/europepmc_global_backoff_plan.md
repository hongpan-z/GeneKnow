# Europe PMC Global Backoff Plan

**Status:** Proposed / deferred (not implemented)
**Date:** 2026-11-26

## Problem

Concurrent per-gene tasks can hit Europe PMC at the same time
(`geneknow/pipeline/discovery.py:396`, `geneknow/pipeline/prerun.py:188`).
All Europe PMC calls share `europepmc_lock`, but the lock is only held around
each individual `requests.get` (`geneknow/core/http.py:60-62`). Retry backoff
sleeps run after the lock is released (`geneknow/core/http.py:36`, `:44`), and
the post-call spacing `await asyncio.sleep(0.1)` is also outside the lock
(`geneknow/api/europepmc.py:191`, `:251`, `:285`).

Consequences:

- Concurrency is still capped at one in-flight Europe PMC request (good).
- A `429`/`5xx` backoff is **per-task, not global**: other queued tasks keep
  taking the lock and issuing requests during the backoff window.
- The `0.1s` spacing is **per-task, not a global rate limit**.

So the process can keep hitting Europe PMC's rate limit even though a lock is
used.

## Options considered

1. **Global rate limiter** — token bucket / minimum-interval pacer plus a shared
   cooldown deadline, honoring `Retry-After`. Most precise, but the most code.
2. **Hold `europepmc_lock` across the retry sleep** — minimal change; chosen but
   deferred. The failing task keeps the lock for the whole backoff, so every
   other Europe PMC caller pauses.
3. **Per-request lock plus a shared cooldown deadline** — middle ground; keeps
   concurrency-1 and stores a "not before" timestamp that all callers respect.

## Recommended design (option 2)

### `geneknow/core/http.py`

- Add `hold_lock_during_backoff: bool = False` to `get_with_retries` and
  `head_with_retries`.
- When `True`, acquire `async with lock:` once around the entire
  `_run_with_retries` loop so the existing `asyncio.sleep(delays[attempt])`
  runs while the lock is held.
- When `False`, keep the current behavior (lock only around each request).

```python
async def _run_locked(
    request, lock, *, delays, label, hold_lock_during_backoff,
):
    if hold_lock_during_backoff:
        async with lock:
            return await _run_with_retries(request, delays=delays, label=label)

    async def locked_request():
        async with lock:
            return await request()

    return await _run_with_retries(locked_request, delays=delays, label=label)
```

### `geneknow/api/europepmc.py`

- Pass `hold_lock_during_backoff=True` at the three `get_with_retries` sites:
  search (`europepmc.py:183`), full text (`europepmc.py:244`), and batch
  metadata (`europepmc.py:277`).
- `get_metadata_from_europepmc` (`europepmc.py:329-351`): move the whole attempt
  loop under a single `async with europepmc_lock:` so both retry sleeps execute
  while the lock is held.

No new configuration values are required; reuse the existing
`SEARCH_RETRY_DELAYS`, `FULLTEXT_RETRY_DELAYS`, and `EUROPEPMC_RETRY_DELAYS`.

## Async-safety notes

- `asyncio.Lock` only queues coroutines that acquire the *same* lock. Sleeping
  while holding it yields to the event loop, so other work continues.
- OpenAI calls use `openai_semaphore`, not `europepmc_lock`; no LLM work happens
  inside the Europe PMC lock, so there is no lock nesting or deadlock.
- Holding the lock across `asyncio.sleep` does not consume a worker thread, so
  the thread pool is not exhausted.
- OpenAI request timeouts start when a request is sent, so waiting on the Europe
  PMC lock does not advance them. There is no global `asyncio.wait_for` /
  pipeline deadline that the extra wait could trip.

## Tradeoffs

- A single failing Europe PMC request pauses **all** Europe PMC work for the
  backoff duration (`5s`/`10s` per `SEARCH_RETRY_DELAYS`). That is the intended
  global-cooldown behavior.
- It does not block the event loop or OpenAI requests; it only reduces Europe
  PMC throughput and delays a gene's downstream LLM stages.
- PubMed, Scopus, and PMC behavior is unchanged (the flag defaults to `False`).

## Tests to add

- `test_scripts/test_http_retry.py`: with `hold_lock_during_backoff=True`, the
  lock is held during the retry sleep; with the default, the lock is released.
- `test_scripts/test_europepmc_metadata_retry.py`: assert the lock **is** held
  during the `5`/`10` second sleeps in the timeout and `503` cases.
- Optional: a concurrency test showing a second task on the same lock cannot
  start until the first task's backoff completes.

## Revisit triggers

- Recurring `429`/`5xx`/rate-limit errors when many genes run concurrently.
- A need for finer-grained throttling (then prefer option 1 with a configurable
  minimum interval and `Retry-After`-aware cooldown).

## Note

An earlier experiment implemented option 2 and was reverted to keep the previous
version without a global rate limit. This document records the design so it can
be revived later; no corresponding code changes are currently present.
