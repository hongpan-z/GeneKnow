import requests
from geneknow.api.europepmc import get_metadata_from_europepmc
from geneknow.api.scopus import get_citation_count
import asyncio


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
        async with pubmed_lock:
            resp = requests.get(url, params=params, timeout=(10, 15))
            await asyncio.sleep(0.5)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("PubMed search error:")
        print(e)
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
        except Exception as e:
            print(f"Fetch metadata for PMID {pmid} error:")
            print(e)
            full_metadata = ""

        pmcid = ""
        title = ""
        if full_metadata and len(full_metadata) > 0:
            pmcid = full_metadata[0].get("pmcid", "") or ""
            title = full_metadata[0].get("title", "") or ""

        metadata.append({
            "pmid": pmid,
            "pmcid": pmcid,
            "title": title,
        })

    sort = kwargs.get("sort", "relevance")
    if sort == "cited":
        scopus_lock = kwargs.get("scopus_lock")
        for paper in metadata:
            if paper["pmcid"] != "" and scopus_lock is not None:
                try:
                    paper["num_citations"] = await get_citation_count(
                        paper["pmid"], scopus_lock
                    )
                except Exception:
                    paper["num_citations"] = ""
            else:
                paper["num_citations"] = ""
        metadata.sort(
            key=lambda x: int(x.get("num_citations", 0) or 0),
            reverse=True
        )
    else:
        for paper in metadata:
            paper["num_citations"] = ""

    return metadata
