from GeneKnow.api.europepmc import get_fulltext_from_europepmc
from GeneKnow.retriever import get_evidence_passages


def retrive_passages_from_papers(paper_list: list, max_papers: int, max_passages: int, g_names: list, ct_names: list, celltype_suffix_allowed=True):
    """
    For each paper in the a paper list, retrieve {max_passages} number of evidence passages.
    """
    # second-step retrive: retrieve evidence passages
    n_paper_reviewed = 0
    papers_to_review = []
    passage_df_list = []
    note = ""

    for paper in paper_list:
        if n_paper_reviewed >= max_papers:
            print(
                f"Already retrieved {max_papers} full text papers")
            break

        full_text_return = get_fulltext_from_europepmc(paper['pmcid'])
        if full_text_return["note"] != "":
            print(note)
            note += full_text_return["note"]
            continue
        else:
            xml_text = full_text_return["xml_text"]

        # try to retrive evidence
        passage_df = get_evidence_passages(
            xml_full_text=xml_text,
            gene_names=g_names,
            celltype_names=ct_names,
            top_n_keep=max_passages,
            celltype_suffix_allowed=celltype_suffix_allowed
        )

        # None return indicates that no paragraph can be extracted (not full text)
        if passage_df is not None:
            n_paper_reviewed += 1
            papers_to_review.append(paper)
            passage_df_list.append(passage_df)
            print(
                f"Retrieved evidence from paper {n_paper_reviewed} for {g_names[0]}: PMID {paper["pmid"]}")
        else:
            print(
                f"No relevant evidence can be retrieved from paper {paper["pmid"]} for {g_names[0]}")

    return ({"papers_to_review": papers_to_review, "passage_df_list": passage_df_list, "note": note})
