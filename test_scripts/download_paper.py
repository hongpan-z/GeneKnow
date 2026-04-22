from geneknow.api.pmc import download_pmc_xml
from geneknow.api.europepmc import download_europepmc_xml
from geneknow.processing.retrieval import get_evidence_passages
from geneknow.processing.text import extract_paragraphs_from_xml
import asyncio

pmcid = "PMC6661172"
g_names = ["FOXA1"]
ct_names = ["prostate cancer"]
pmc_lock = asyncio.Lock()
europepmc_lock = asyncio.Lock()

full_text_return = asyncio.run(download_pmc_xml(pmcid, pmc_lock))

# full_text_return = asyncio.run(download_europepmc_xml(pmcid, europepmc_lock))

xml_text = full_text_return["xml_text"]

corpus = extract_paragraphs_from_xml(xml_text, upper_limit=500)

passage_df = get_evidence_passages(
    xml_full_text=xml_text,
    gene_names=g_names,
    celltype_names=ct_names,
    top_n_keep=3,
    celltype_suffix_allowed=True
)
