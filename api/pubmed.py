import time
import requests


def search_pubmed(query, max_results=20):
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
    resp = requests.get(url, params=params).json()
    ids = resp["esearchresult"]["idlist"]

    # Fetch paper details
    details = []
    for pmid in ids:
        fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        fetch_params = {"db": "pubmed", "id": pmid, "retmode": "json"}
        try:
            r = requests.get(fetch_url, params=fetch_params,
                             timeout=(3, 5)).json()
        except Exception as e:
            print("Fetch metadata of PMID = " + str(pmid) + " error:")
            print(e)
            continue

        pmcid = ""  # blank if pmcid does not exist

        try:
            # get PMCID
            doc = r["result"][pmid]
            idlist = doc.get('articleids')
            for id_dict in idlist:
                if id_dict['idtype'] == "pmc":
                    pmcid = id_dict['value']
        except Exception as e:
            print("Fetch metadata of PMID = " + str(pmid) + " error:")
            print(e)
            continue

        details.append({
            "pmid": pmid,
            "pmcid": pmcid,
            "title": doc.get("title"),
            "authors": [a["name"] for a in doc.get("authors", [])],
            "journal": doc.get("fulljournalname")
        })

        time.sleep(0.35)  # avoid reaching request limit

    return details
