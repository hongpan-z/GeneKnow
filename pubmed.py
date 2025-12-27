import time  # still imported in case you want to rate-limit elsewhere
import requests
from bs4 import BeautifulSoup
import re
import time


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


def search_europepmc(query, max_results=20):
    """
    Search papers via Europe PMC RESTful API and return a list of metadata dicts:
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

    # By default, Europe PMC sort search results by relevance
    base_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": query,
        "format": "json",
        "pageSize": max_results,
    }

    try:
        resp = requests.get(base_url, params=params, timeout=(5, 10))
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("Europe PMC search error:")
        print(e)
        raise

    results = data.get("resultList", {}).get("result", [])
    details = []

    for doc in results:
        # Europe PMC returns many sources; PubMed records have source == "MED"
        if doc.get("source") != "MED":
            continue

        pmid = doc.get("id", "")
        pmcid = doc.get("pmcid", "") or ""

        title = doc.get("title")
        journal = doc.get("journalTitle")

        # Build a list of author names
        authors = []
        author_list = doc.get("authorList", {}).get("author")

        if author_list:
            # authorList is a list of dicts with fullName / lastName / initials, etc.
            for a in author_list:
                name = (
                    a.get("fullName")
                    or " ".join(
                        part
                        for part in [a.get("lastName"), a.get("initials")]
                        if part
                    )
                )
                if name:
                    authors.append(name)
        else:
            # Fallback: split the authorString "Last1 A, Last2 B, ..."
            author_str = doc.get("authorString")
            if author_str:
                authors = [
                    s.strip()
                    for s in author_str.split(",")
                    if s.strip()
                ]

        details.append({
            "pmid": pmid,
            "pmcid": pmcid,
            "title": title,
            "authors": authors,
            "journal": journal
        })

    return details


def fetch_pubtator_txt(pmid):
    url = f"https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocxml?pmids={pmid}&full=true"
    r = requests.get(url)
    r.raise_for_status()

    return (r.text)


def get_fulltext_from_europepmc(pmcid, format="xml"):
    """
    Retrieve full text of an open access paper from Europe PMC using PMID.

    Args:
        pmid (str): PubMed ID of the article
        format (str): 'xml' or 'html' (Europe PMC provides both if available)

    Returns:
        str: Full text content if available, otherwise a message
    """
    # Europe PMC Full Text Article API endpoint
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

    response = requests.get(url, timeout=(3, 5))
    if response.status_code == 200 and response.text.strip():
        return response.text
    else:
        return f"No full text available for PMCID {pmcid}."


def clean_xml(text):
    # Remove XML headers
    clean = re.sub(r"<\?xml.*?\?>", "", text)
    # Remove tags like <collection>, <document>, <passage>, <infon>, etc.
    clean = re.sub(r"<[^>]+>", "", clean)
    # Collapse multiple newlines
    clean = re.sub(r"\n\s*\n", "\n\n", clean)
    return clean.strip()


def get_metadata_from_europepmc(pmcid):
    """
    Retrieve article metadata from Europe PMC using PMCID.
    """
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:{pmcid}&format=json"
    r = requests.get(url, timeout=(3, 5))
    if r.status_code == 200:
        return r.json()
    return ""


def format_apa_from_europepmc(json_data):
    """
    Format an APA 7th edition reference from Europe PMC JSON data.
    Assumes one article in resultList.
    """
    result = json_data["resultList"]["result"][0]

    # Authors (convert from "Vong KI, Leung CK, ..." → "Vong, K. I., Leung, C. K., ...")
    authors = result.get("authorString", "")
    authors_split = [a.strip() for a in authors.split(",")]
    author_fmt = []
    for a in authors_split:
        parts = a.split()
        if len(parts) > 1:
            last = parts[0]
            initials = " ".join(p + "." for p in parts[1])
            author_fmt.append(f"{last}, {initials}")
        else:
            author_fmt.append(parts[0])
    authors_str = ", ".join(author_fmt)

    year = result.get("pubYear", "")
    title = result.get("title", "")
    journal = result.get("journalTitle", "")
    volume = result.get("journalVolume", "")
    pages = result.get("pageInfo", "")
    doi = result.get("doi", "")

    apa_ref = f"{authors_str} ({year}). {title} *{journal}*, {volume}, {pages}. https://doi.org/{doi}"
    return apa_ref
