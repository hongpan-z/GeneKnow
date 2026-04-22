from geneknow.api.pubmed import search_pubmed
from geneknow.utils.helpers import get_target_paper
from geneknow.api.scopus import search_scopus
from pprint import pprint
import asyncio
import requests
import os
import argparse

pubmed_lock = asyncio.Lock()
europepmc_lock = asyncio.Lock()
scopus_lock = asyncio.Lock()

pubmed_res = asyncio.run(search_pubmed(query="FOXR2 AND (neuroblastoma OR NB)",
                                       pubmed_lock=pubmed_lock, europepmc_lock=europepmc_lock, max_results=50))

# Only keep papers with PMCID
pubmed_res = [
    paper_dict for paper_dict in pubmed_res if paper_dict['pmcid'] != '']

# scopus get citation number
url = "http://api.elsevier.com/content/search/scopus"
headers = {
    "X-ELS-APIKey": os.getenv("ELSEVIER_API_KEY")
}

for i, paper in enumerate(pubmed_res):
    print(i)

    params = {
        "query": "PMID("+paper['pmid']+")",
        "field": "citedby-count"
    }

    response = requests.get(url, headers=headers, params=params)

    num_citations = response.json(
    )['search-results']['entry'][0]['citedby-count']

    paper["num_citations"] = num_citations


# scopus search papers
url = "http://api.elsevier.com/content/search/scopus"
headers = {
    "X-ELS-APIKey": os.getenv("ELSEVIER_API_KEY")
}

params = {
    "query": "FOXR2 AND (neuroblastoma OR NB)"
}

response = requests.get(url, headers=headers, params=params)

search_results = response.json()['search-results']['entry']

search_results[0]

metadata = []
for res in search_results:
    dict = {'pmid': res.get("pubmed-id", ""), 'pmcid': None}
    args = argparse.Namespace(**dict)

    paper_metadata = asyncio.run(get_target_paper(args, europepmc_lock))

    metadata.append({
        "pmid": res.get("pubmed-id", ""),
        "pmcid": paper_metadata[0].get("pmcid", ""),
        "title": res.get("dc:title", ""),
        "num_citations": res.get("citedby-count", ""),
    })

# scopus module test
papers = asyncio.run(search_scopus("(TEAD1) AND ((prostate cancer) OR (PCa))", scopus_lock=scopus_lock,
                     europepmc_lock=europepmc_lock))

pprint(papers)
