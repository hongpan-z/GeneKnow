import requests


def fetch_pubtator_txt(pmid):
    url = f"https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocxml?pmids={pmid}&full=true"
    r = requests.get(url)
    r.raise_for_status()

    return (r.text)
