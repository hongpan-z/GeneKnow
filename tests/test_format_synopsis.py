import re


def multi_replace(text: str, mapping: dict) -> str:
    '''
    mapping is a dictionary with keys as targets and values as replacements
    '''
    # Longer first to avoid partial matches (e.g., replace "cell type" before "cell")
    pattern = re.compile(
        "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))))
    # Single pass; inserted text is NOT re-processed
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def format_synopsis(synopsis: str, papers_to_cite: list):
    # re-sort the citations
    citation_indices = re.findall("\\[([0-9]+)\\]", synopsis)
    citation_indices = [int(i) for i in citation_indices]

    c_indices_by_occurrence = []
    for i in citation_indices:
        if i not in c_indices_by_occurrence:
            c_indices_by_occurrence.append(i)

    new_indices = list(range(1, len(c_indices_by_occurrence) + 1))

    # map old indices to new indices
    index_mapper = dict(zip(c_indices_by_occurrence, new_indices))
    if c_indices_by_occurrence != new_indices:
        string_mapper = {f'[{k}]': f'[{v}]' for k, v in index_mapper.items()}
        synopsis = multi_replace(synopsis, string_mapper)

    # reformat citation blocks
    blocks_to_reformat = re.findall('(?:\\[[0-9]+\\]){2,}', synopsis)
    if blocks_to_reformat:
        blocks_reformatted = list(map(reformat_citation, blocks_to_reformat))
        string_mapper = dict(zip(blocks_to_reformat, blocks_reformatted))
        synopsis = multi_replace(synopsis, string_mapper)

    # sort the papers
    papers_sorted = [papers_to_cite[i-1] for i in list(index_mapper.keys())]

    bibliography = ""
    for i in range(len(papers_sorted)):
        bibliography += "[" + str(i+1) + "] " + \
            papers_sorted[i]["citation"] + "\n"

    # Extract PMIDs in the same order as bibliography
    pmids = [paper["pmid"] for paper in papers_sorted]

    return ({"synopsis": synopsis, "bibliography": bibliography, "pmids": pmids})


if __name__ == "__main__":
    synopsis = "SOX9 contributes to astrocyte differentiation during early neurodevelopment [3]. It acts alongside nuclear factor I-A and Notch pathways [3]. This role is described within a neuronal environment that may be compromised by genetic factors in schizophrenia [3]."
    papers_to_review = [
        {"id": 1, "pmid": "36759368", "citation":
            "McKee, A. C., Stein, T. D., Huber, B. R., Crary, J. F., Bieniek, K., Dickson, D., Alvarez, V. E., Cherry, J. D., Farrell, K., Butler, M., Uretsky, M., Abdolmohammadi, B., Alosco, M. L., Tripodis, Y., Mez, J., & Daneshvar, D. H. (2023). Chronic traumatic encephalopathy (CTE): criteria for neuropathological diagnosis and relationship to repetitive head impacts. <i>Acta Neuropathol</i>, 145(4), 371-394. https://doi.org/10.1007/s00401-023-02540-w"},
        {"id": 2, "pmid": "39985481", "citation":
            "Feng, Y., Cao, S. Q., Shi, Y., Sun, A., Flanagan, M. E., Leverenz, J. B., Pieper, A. A., Jung, J. U., Cummings, J., Fang, E. F., Zhang, P., & Cheng, F. (2025). Human herpesvirus-associated transposable element activation in human aging brains with Alzheimer's disease. <i>Alzheimers Dement</i>, 21(2), e14595. https://doi.org/10.1002/alz.14595"},
        {"id": 3, "pmid": "40427508", "citation":
            "Vellucci, L., Mazza, B., Barone, A., Nasti, A., De Simone, G., Iasevoli, F., & de Bartolomeis, A. (2025). The Role of Astrocytes in the Molecular Pathophysiology of Schizophrenia: Between Neurodevelopment and Neurodegeneration. <i>Biomolecules</i>, 15(5), 615. https://doi.org/10.3390/biom15050615"}
    ]
    res = format_synopsis(synopsis, papers_to_review)
    print(res)
