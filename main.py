from pubmed import *
from gpt_prompts import *
from check_gene_aliases import *
from retriever import *
from text_process import *
import argparse
from openai import OpenAI
from pathlib import Path
import csv
import os
import time


def main():
    parser = argparse.ArgumentParser(
        prog="GeneKnow",
        description="Input a gene list and a constraint key word (e.g. cell type, disease) to get literature-based gene function synoposis."
    )

    parser.add_argument(
        "--gene_list", "-g",
        type=Path,
        help="Path of a input gene list"
    )

    parser.add_argument(
        "--constraint", "-c",
        nargs="+",          # one or more values
        help='List of contraint aliases; terms are interchangable. (e.g. treg, "regulatory t cell")'
    )

    parser.add_argument(
        "--output", "-o",
        type=Path,
        help='The directory to save output files'
    )

    parser.add_argument(
        "--species", "-s",
        type=str,
        default="human",
        help='species for gene aliases matching'
    )

    parser.add_argument(
        "--suffix_not_allowed", "-nsf",
        action="store_false",
        dest="suffix_allowed",
        help='DO NOT consider potential suffix for the constraint field (e.g. plural forms) if set'
    )
    parser.set_defaults(suffix_allowed=True)

    args = parser.parse_args()

    g_list_path = args.gene_list
    target_ct_list = args.constraint
    output_dir = args.output
    g_species = args.species
    celltype_suffix_allowed = args.suffix_allowed

    print("Gene list: ", g_list_path)
    print("Constraint: ", target_ct_list)
    print("Suffix allowed: ", celltype_suffix_allowed)

    g_list = []
    try:
        with open(g_list_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                g_list.append(line.strip())
    except FileNotFoundError:
        print(f"Error: The file {g_list_path} was not found.")

    # optional parameters
    # fast review 2/3, deep review 3/5
    max_papers_to_review = 5
    max_passages_to_review = 5
    auto_gene_alias = True
    model_used = "gpt-5-mini"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(output_dir/"synopses", exist_ok=True)
    os.makedirs(output_dir/"article_summaries", exist_ok=True)
    os.makedirs(output_dir/"evidence_passages", exist_ok=True)

    # g is short for gene, ct is short for cell type
    # users should try to include all the aliases of the target cell type including specific subtypes if they are interested in them. For example, nTreg.

    error_genes = []
    final_results_list = []
    token_usage_list = []

    for g_primary_name in g_list:
        # find gene aliases
        g_secondary_names = []
        if auto_gene_alias == True:
            try:
                g_secondary_names = get_gene_aliases(g_primary_name, g_species)
                if g_secondary_names == ['']:
                    g_secondary_names = []
            except Exception as e:
                print(
                    f"error occurred when search {g_primary_name} aliases from NCBI Gene, skip alias expansion: {e}")

        ct_primary_name = target_ct_list[0]
        ct_secondary_names = target_ct_list[1:]

        # initiate variables
        tracker = GPTUsageTracker()  # initiate token usage tracker
        final_results = {"gene": g_primary_name, "synopsis": "",
                         "references": "", "note": ""}

        # prepare prompts insert strings and query strings
        if len(g_secondary_names) == 0:
            gene_string = g_primary_name
            gene_query = "(" + g_primary_name + ")"
        else:
            gene_string = g_primary_name + " (" + "aliases: " + \
                ", ".join(g_secondary_names) + ")"
            g_all_names = [g_primary_name] + g_secondary_names
            g_all_names = ["("+i+")" for i in g_all_names]
            gene_query = "(" + " OR ".join(g_all_names) + ")"

        if len(ct_secondary_names) == 0:
            ct_string = ct_primary_name
            ct_query = "(" + ct_primary_name + ")"
        else:
            ct_string = ct_primary_name + \
                " (" + "aliases: " + ", ".join(ct_secondary_names) + ")"
            ct_all_names = ["("+i+")" for i in target_ct_list]
            ct_query = "(" + " OR ".join(ct_all_names) + ")"

        # construct prompt parameters
        # Load API key from environment variable
        client1 = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        prompt_paramters = {"gene_string": gene_string,
                            "ct_string": ct_string,
                            "client": client1}

        query_string = gene_query + " AND " + ct_query

        print(f"Search query: {query_string}")

        # frist-step retrieval: retrieve relevant papers
        try:
            # search for papers
            pubmed_res = search_europepmc(query=query_string, max_results=20)
        except Exception as e:
            print(f"Gene {g_primary_name} search error: {e}")
            error_genes.append(g_primary_name)

            final_results["note"] = "Error when search for papers"
            final_results_list.append(final_results)
            report_dict = tracker.report()
            report_dict["gene"] = g_primary_name
            token_usage_list.append(report_dict)
            continue

        # Only keep papers with PMCID
        pubmed_res = [
            paper_dict for paper_dict in pubmed_res if paper_dict['pmcid'] != '']

        if len(pubmed_res) == 0:
            final_results["note"] = "Relevant publications not found or not avaialble"
            final_results_list.append(final_results)
            report_dict = tracker.report()
            report_dict["gene"] = g_primary_name
            token_usage_list.append(report_dict)
            continue

        # second-step retrive: retrieve evidence passages
        n_paper_reviewed = 0
        papers_to_review = []
        passage_df_list = []

        for paper in pubmed_res:
            if n_paper_reviewed >= max_papers_to_review:
                print(
                    f"Already retrieved {max_papers_to_review} full text papers")
                break

            try:
                xml_text = get_fulltext_from_europepmc(paper['pmcid'])
            except Exception as e:
                print(f"PMCID {paper['pmcid']} get fulltext error: {e}")
                final_results["note"] = "Error when download paper full text"
                continue

            if xml_text.startswith("No full text available"):
                # print(f"PMID {paper["pmid"]} No full text available")
                continue

            # try to retrive evidence
            passage_df = get_evidence_passages(
                xml_full_text=xml_text,
                gene_names=[g_primary_name] + g_secondary_names,
                celltype_names=[ct_primary_name] + ct_secondary_names,
                top_n_keep=max_passages_to_review,
                celltype_suffix_allowed=celltype_suffix_allowed
            )

            # None return indicates that no paragraph can be extracted (not full text)
            if passage_df is not None:
                n_paper_reviewed += 1
                papers_to_review.append(paper)
                passage_df_list.append(passage_df)
                print(
                    f"Retrieved evidence from paper {n_paper_reviewed} for {g_primary_name}: PMID {paper["pmid"]}")

            # Generate passage and article summaries
            verified_article_summaries = {
                paper["pmid"]: "" for paper in papers_to_review}
            verified_claims = {paper["pmid"]: "" for paper in papers_to_review}

            for i, paper in enumerate(papers_to_review):
                passage_df = passage_df_list[i]

                # summarize evidence passages
                passage_summary = []
                for psg in passage_df["text"]:
                    passage_summary.append(
                        summarize_passage(psg, tracker, prompt_paramters, model=model_used))

                passage_df["summary"] = passage_summary

                # skip if none of the passages revealed function
                valid_indices = passage_df[passage_df["summary"]
                                           != "no function revealed"].index
                if len(valid_indices) == 0:
                    continue

                print(f"Generating summary for PMID {paper["pmid"]}")
                article_summary = summarize_article(
                    passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, model=model_used)

                # verify article summaries
                veri_output = verify_article_summary(
                    article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, model=model_used)

                verified_article_summaries[paper["pmid"]
                                           ] = veri_output["verified_summary"]
                verified_claims[paper["pmid"]] = veri_output["claims"]
                passage_df_list[i] = passage_df

        # get verified cliams
        claims_to_cite = {key: verified_claims[key] for key in verified_claims if len(
            verified_claims[key]) > 0}

        # construct citations
        for paper in papers_to_review:
            try:
                paper["citation"] = format_apa_from_europepmc(
                    get_metadata_from_europepmc(paper["pmcid"]))
            except:
                paper["citation"] = f"PMID: {paper["pmid"]}"

        # Compose synopsis
        if len(claims_to_cite) > 0:
            synopsis = generate_synopsis(
                claims_to_cite, tracker, prompt_paramters, model=model_used)

            papers_to_cite = [i for i in papers_to_review if i["pmid"]
                              in list(claims_to_cite.keys())]

            synopsis_out = format_synopsis(synopsis, papers_to_cite)
            synopsis_text_integrated = synopsis_out["synopsis"] + \
                "\n\n" + synopsis_out['bibliography']

            final_results["synopsis"] = synopsis_out["synopsis"]
            final_results["references"] = synopsis_out["bibliography"]

            # save synopsis
            with open(output_dir / "synopses" / f"{g_primary_name}_synopsis.txt", "w") as file:
                file.write(synopsis_text_integrated)
        else:
            final_results["note"] = "No verified evidence for synopsis generation"

        # save evidence passages
        for i, df in enumerate(passage_df_list):
            df.to_csv(output_dir / "evidence_passages" /
                      f"{g_primary_name}_PMID{papers_to_review[i]["pmid"]}_evidence_passages.csv", index=False)

        paper_summaries_out = []
        for paper in papers_to_review:
            pmid = paper["pmid"]
            citation = paper["citation"]
            paper_summaries_out.append(
                {"Gene": g_primary_name, "Summary": verified_article_summaries[pmid], "PMID": pmid, "Reference": citation})

        # save article summaries
        save_output_to_csv(
            paper_summaries_out, output_dir / "article_summaries" / f"{g_primary_name}_paper_summaries.csv")

        final_results_list.append(final_results)
        report_dict = tracker.report()
        report_dict["gene"] = g_primary_name
        token_usage_list.append(report_dict)

    pd.DataFrame(final_results_list).to_csv(
        output_dir / "GeneKnow_report.csv", index=False)
    pd.DataFrame(token_usage_list).to_csv(
        output_dir / "token_usage.csv"
    )
    if len(error_genes) > 0:
        with open(output_dir / "error_genes.txt", "w") as file:
            file.write("\n".join(error_genes))


if __name__ == "__main__":
    main()
