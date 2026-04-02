import requests
from geneknow.api.europepmc import get_metadata_from_europepmc
import asyncio


async def search_pubmed(query, pubmed_lock, europepmc_lock, max_results=50):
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
    async with pubmed_lock:
        resp = requests.get(url, params=params, timeout=(10, 15)).json()
        await asyncio.sleep(0.5)

    ids = resp["esearchresult"]["idlist"]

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
        full_metadata = await get_metadata_from_europepmc(europepmc_lock=europepmc_lock, pmid=pmid)
        if full_metadata and len(full_metadata) > 0:
            metadata.append({
                "pmid": full_metadata[0].get("pmid", ""),
                "pmcid": full_metadata[0].get("pmcid", ""),
                "title": full_metadata[0].get("title", ""),
            })

    return metadata
