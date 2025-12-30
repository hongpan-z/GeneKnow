import requests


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


def get_fulltext_from_europepmc(pmcid):
    """
    Retrieve full text of an open access paper from Europe PMC using PMID.

    Args:
        pmid (str): PubMed ID of the article

    Returns:
        str: Full text content if available, otherwise a message
    """
    # Europe PMC Full Text Article API endpoint
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

    try:
        response = requests.get(url, timeout=(3, 5))
    except requests.exceptions.RequestException as e:
        return {"xml_text": f"Request full text failed for {pmcid}:{e}", "note": f"Request full text failed for {pmcid}:{e}\n"}

    if response.status_code == 200 and response.text.strip():
        return {"xml_text": response.text, "note": ""}
    else:
        return {"xml_text": f"No full text available for {pmcid}.", "note": f"No full text available for {pmcid}.\n"}


def get_metadata_from_europepmc(pmid: str = None, pmcid: str = None):
    """
    Retrieve article metadata from Europe PMC using pmid or pmcid.
    """
    if pmid is not None:
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:{pmid}%20AND%20SRC:MED&format=json"
    elif pmcid is not None:
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:{pmcid}&format=json"
    else:
        print("At least one of PMID and PMCID must be provided.")
        return ""

    r = requests.get(url, timeout=(3, 5))
    if r.status_code == 200:
        return r.json()['resultList']['result']
    return ""


def format_apa_from_europepmc(json_data):
    """
    Format an APA 7th edition reference from Europe PMC JSON data.
    Assumes one article in resultList.
    """
    result = json_data[0]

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
