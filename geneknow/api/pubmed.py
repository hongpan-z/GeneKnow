import requests
from geneknow.api.europepmc import get_metadata_from_europepmc
from geneknow.core.http import SEARCH_RETRY_DELAYS, get_with_retries
from geneknow.core.logging import get_logger
import asyncio

logger = get_logger(__name__)


async def search_pubmed(query, pubmed_lock, europepmc_lock, max_results=50, **kwargs):
    """
    Search papers via PUBMED API and return a list of metadata dicts:
    [
        {
            "pmid": str,
            "pmcid": str,       # "" if not available
            "title": str,
            "authors": [str],   # list of author names
            "journal": str
        },
        ...
    ]
    """
    # Search for paper ids
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": max_results,
        "sort": "relevance"
    }
    try:
        resp = await get_with_retries(
            url,
            lock=pubmed_lock,
            delays=SEARCH_RETRY_DELAYS,
            label="PubMed search",
            params=params,
            timeout=(10, 15),
        )
        await asyncio.sleep(0.5)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        logger.exception("search: PubMed request failed")
        raise

    ids = data["esearchresult"]["idlist"]

    # # Fetch paper metadata
    # metadata = []
    # for pmid in ids:
    #     fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    #     fetch_params = {"db": "pubmed", "id": pmid, "retmode": "json"}
    #     try:
    #         r = requests.get(fetch_url, params=fetch_params,
    #                          timeout=(3, 5)).json()
    #     except Exception as e:
    #         print("Fetch metadata of PMID = " + str(pmid) + " error:")
    #         print(e)
    #         continue

    #     pmcid = ""  # blank if pmcid does not exist

    #     try:
    #         # get PMCID
    #         doc = r["result"][pmid]
    #         idlist = doc.get('articleids')
    #         for id_dict in idlist:
    #             if id_dict['idtype'] == "pmc":
    #                 pmcid = id_dict['value']
    #     except Exception as e:
    #         print("Fetch metadata of PMID = " + str(pmid) + " error:")
    #         print(e)
    #         continue

    #     metadata.append({
    #         "pmid": pmid,
    #         "pmcid": pmcid,
    #         "title": doc.get("title"),
    #         "authors": [a["name"] for a in doc.get("authors", [])],
    #         "journal": doc.get("fulljournalname")
    #     })

    #     time.sleep(0.35)  # avoid reaching request limit

    # Use europepmc to fetch paper metadata
    metadata = []
    for pmid in ids:
        try:
            full_metadata = await get_metadata_from_europepmc(europepmc_lock=europepmc_lock, pmid=pmid)
        except requests.exceptions.RequestException as exc:
            logger.warning(
                "search: metadata failed for PMID %s: %s", pmid, exc)
            full_metadata = ""
        except Exception:
            logger.exception(
                "search: metadata lookup failed for PMID %s", pmid)
            full_metadata = ""

        pmcid = ""
        title = ""
        num_citations = ""
        if full_metadata and len(full_metadata) > 0:
            pmcid = full_metadata[0].get("pmcid", "") or ""
            title = full_metadata[0].get("title", "") or ""
            num_citations = full_metadata[0].get("citedByCount", "") or ""

        metadata.append({
            "pmid": pmid,
            "pmcid": pmcid,
            "title": title,
            "num_citations": num_citations,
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
