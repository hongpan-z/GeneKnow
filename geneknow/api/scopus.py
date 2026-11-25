import os
import asyncio
import requests

from geneknow.api.europepmc import get_metadata_from_europepmc
from geneknow.core.http import SEARCH_RETRY_DELAYS, get_with_retries
from geneknow.core.logging import get_logger

logger = get_logger(__name__)


async def get_citation_count(pmid, scopus_lock):
    """
    Fetch citation count for a single PMID from the Scopus Search API.

    Args:
        pmid (str): PubMed ID.
        scopus_lock (asyncio.Lock): Lock to serialize Scopus requests.

    Returns:
        str: Citation count string, or "" if the lookup fails.
    """
    url = "https://api.elsevier.com/content/search/scopus"
    headers = {
        "X-ELS-APIKey": os.getenv("ELSEVIER_API_KEY")
    }
    params = {
        "query": f"PMID({pmid})",
        "field": "citedby-count"
    }

    try:
        async with scopus_lock:
            resp = requests.get(url, headers=headers,
                                params=params, timeout=(10, 15))
            await asyncio.sleep(0.1)

        resp.raise_for_status()
        data = resp.json()
        entries = data.get("search-results", {}).get("entry", [])
        if entries:
            return entries[0].get("citedby-count", "")
    except requests.exceptions.RequestException as exc:
        logger.warning(
            "search: citation count failed for PMID %s: %s", pmid, exc)
    except Exception:
        logger.exception(
            "search: citation count lookup failed for PMID %s", pmid)

    return ""


async def search_scopus(query, scopus_lock, europepmc_lock, max_results=50, **kwargs):
    """
    Search papers via Scopus Search API and return a list of metadata dicts:
    [
        {
            "pmid": str,
            "pmcid": str,       # "" if not available
            "title": str,
            "num_citations": str
        },
        ...
    ]
    """
    url = "https://api.elsevier.com/content/search/scopus"
    headers = {
        "X-ELS-APIKey": os.getenv("ELSEVIER_API_KEY")
    }

    all_entries = []
    start = 0
    page_size = 25  # Scopus max items per request

    try:
        while len(all_entries) < max_results:
            params = {
                "query": query,
                "start": start,
                "count": min(page_size, max_results - len(all_entries)),
                "sort": "relevancy",
                "field": "pubmed-id,dc:title,citedby-count"
            }

            resp = await get_with_retries(
                url,
                lock=scopus_lock,
                delays=SEARCH_RETRY_DELAYS,
                label=f"Scopus search start={start}",
                headers=headers,
                params=params,
                timeout=(10, 15),
            )
            await asyncio.sleep(0.2)

            resp.raise_for_status()
            data = resp.json()
            entries = data.get("search-results", {}).get("entry", [])

            if not entries:
                break

            for res in entries:
                pmid = res.get("pubmed-id", "")
                if not pmid:
                    continue
                all_entries.append({
                    "pmid": pmid,
                    "title": res.get("dc:title", ""),
                    "num_citations": res.get("citedby-count", "")
                })

            if len(entries) < params["count"]:
                break

            start += len(entries)
    except Exception:
        logger.exception("search: Scopus request failed")
        raise

    # Resolve PMCID for each PMID via Europe PMC
    metadata = []
    for entry in all_entries:
        try:
            full_metadata = await get_metadata_from_europepmc(
                europepmc_lock=europepmc_lock, pmid=entry["pmid"]
            )
        except requests.exceptions.RequestException as exc:
            logger.warning(
                "search: PMCID lookup failed for PMID %s: %s",
                entry["pmid"], exc)
            full_metadata = ""
        except Exception:
            logger.exception(
                "search: PMCID lookup failed for PMID %s", entry["pmid"])
            full_metadata = ""

        pmcid = ""
        if full_metadata and len(full_metadata) > 0:
            pmcid = full_metadata[0].get("pmcid", "") or ""

        metadata.append({
            "pmid": entry["pmid"],
            "pmcid": pmcid,
            "title": entry["title"],
            "num_citations": entry["num_citations"],
            "europepmc_metadata": full_metadata
            if isinstance(full_metadata, list) and full_metadata else None,
        })

    sort = kwargs.get("sort", "relevance")
    if sort == "cited":
        metadata.sort(
            key=lambda x: int(x.get("num_citations", 0) or 0),
            reverse=True
        )

    return metadata
