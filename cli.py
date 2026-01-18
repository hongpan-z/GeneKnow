from GeneKnow.gpt_prompts import *
from GeneKnow.check_gene_aliases import *
from GeneKnow.retriever import *
from GeneKnow.text_process import *
from GeneKnow.api.europepmc import search_europepmc, get_metadata_from_europepmc, format_apa_from_europepmc, get_fulltext_from_europepmc
from GeneKnow.api.pubmed import search_pubmed
from GeneKnow.discover import retrive_passages_from_papers
import time
import pandas as pd
import argparse
from openai import OpenAI
from pathlib import Path
import os


def main():
    SEARCH_DISPATCH = {
        "pubmed": search_pubmed,
        "europepmc": search_europepmc,
    }

    def run_discover_mode(args: argparse.Namespace):
        # args = argparse.Namespace(gene_list=Path("/project/zanglab_project/hz9fq/RAG_project/input/test.txt"), constraint=[
        #     "astrocyte", "astrocytic"], output=Path("/sfs/gpfs/tardis/project/zanglab_project/hz9fq/RAG_project/output/test/"), species="human", auto_alias=False, suffix_allowed=True)
        print("discover mode:", args)

        g_list_path = args.gene_list
        ct_all_names = args.constraint
        output_dir = args.output
        g_species = args.species
        max_papers_to_review = args.max_papers
        max_passages_to_review = args.max_passages
        auto_gene_alias = args.auto_alias
        celltype_suffix_allowed = args.suffix_allowed
        search_fun = SEARCH_DISPATCH[args.search_engine]

        # read in gene list
        g_list = read_in_gene_list(g_list_path)

        # optional parameters
        model_used = "gpt-5-mini"
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir/"synopses", exist_ok=True)
        os.makedirs(output_dir/"article_summaries", exist_ok=True)
        os.makedirs(output_dir/"evidence_passages", exist_ok=True)

        # g is short for gene, ct is short for constraint
        error_genes = []
        report_dict_list = []
        token_usage_list = []

        # initiate time variable
        t1 = 0

        for g_primary_name in g_list:
            # find gene aliases
            g_secondary_names = []
            if auto_gene_alias == True:
                try:
                    g_secondary_names = get_gene_aliases(
                        g_primary_name, g_species)
                    if g_secondary_names == ['']:
                        g_secondary_names = []
                except Exception as e:
                    print(
                        f"error occurred when search {g_primary_name} aliases from NCBI Gene, skip alias expansion: {e}")

            # initiate variables
            tracker = GPTUsageTracker()  # initiate token usage tracker
            report_dict = {"Gene": g_primary_name, "Synopsis": "",
                           "References": "", "Note": ""}

            # generate query string
            query_string = generate_query(g_primary_name, g_secondary_names,
                                          ct_all_names)
            print(f"Search query: {query_string}")

            # generate prompt inserts
            inserts = generate_prompt_insert(
                g_primary_name, g_secondary_names, ct_all_names)

            # construct prompt parameters
            # Load API key from environment variable
            client1 = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            prompt_paramters = {"g_insert": inserts["g_insert"],
                                "ct_insert": inserts["ct_insert"],
                                "client": client1}

            # make sure there's a time gap between two retrievals
            time_gap = time.time() - t1
            if time_gap < 1:
                time.sleep(time_gap)

            # first-step retrieval: retrieve relevant papers
            try:
                # search for papers
                pubmed_res = search_fun(
                    query=query_string, max_results=20)
            except Exception as e:
                t1 = time.time()
                print(f"Gene {g_primary_name} search error: {e}")
                error_genes.append(g_primary_name)
                report_dict["Note"] += "Error when search for papers\n"
                report_dict_list.append(report_dict)
                usage_dict = tracker.report()
                usage_dict["Gene"] = g_primary_name
                token_usage_list.append(usage_dict)
                continue

            t1 = time.time()

            # Only keep papers with PMCID
            pubmed_res = [
                paper_dict for paper_dict in pubmed_res if paper_dict['pmcid'] != '']

            if len(pubmed_res) == 0:
                report_dict["Note"] += "Relevant publications not found or not avaialble\n"
                report_dict_list.append(report_dict)
                usage_dict = tracker.report()
                usage_dict["Gene"] = g_primary_name
                token_usage_list.append(usage_dict)
                continue

            # second-step retrive: retrieve evidence passages
            out_dict = retrive_passages_from_papers(pubmed_res, max_papers_to_review, max_passages_to_review, [
                                                    g_primary_name] + g_secondary_names, ct_all_names, celltype_suffix_allowed)
            papers_to_review = out_dict["papers_to_review"]
            passage_df_list = out_dict["passage_df_list"]
            report_dict["Note"] += out_dict["note"]

            # Generate passage summaries and article summaries
            verified_article_summaries = {
                paper["pmid"]: "" for paper in papers_to_review}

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

                # generate article summary
                print(f"Generating summary for PMID {paper["pmid"]}")
                article_summary = summarize_article(
                    passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, model=model_used)

                # verify article summaries
                veri_summary = verify_article_summary(
                    article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, model=model_used)

                verified_article_summaries[paper["pmid"]
                                           ] = veri_summary
                passage_df_list[i] = passage_df

            # construct citations
            for paper in papers_to_review:
                try:
                    paper["citation"] = format_apa_from_europepmc(
                        get_metadata_from_europepmc(pmcid=paper["pmcid"]))
                except:
                    paper["citation"] = f"PMID: {paper["pmid"]}"

            # Compose synopsis
            synopsis = generate_synopsis(
                verified_article_summaries, tracker, prompt_paramters, model=model_used)

            if len(synopsis) > 0:
                synopsis_out = format_synopsis(synopsis, papers_to_review)

                synopsis_text_integrated = synopsis_out["synopsis"] + \
                    "\n\n" + synopsis_out['bibliography']

                report_dict["Synopsis"] = synopsis_out["synopsis"]
                report_dict["References"] = synopsis_out["bibliography"]

                # save synopsis
                with open(output_dir / "synopses" / f"{g_primary_name}_synopsis.txt", "w") as file:
                    file.write(synopsis_text_integrated)
            else:
                report_dict["Note"] = "No verified evidence for synopsis generation"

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

            report_dict_list.append(report_dict)
            usage_dict = tracker.report()
            usage_dict["Gene"] = g_primary_name
            token_usage_list.append(usage_dict)

        pd.DataFrame(report_dict_list).to_csv(
            output_dir / "GeneKnow_report.csv", index=False)
        pd.DataFrame(token_usage_list).to_csv(
            output_dir / "token_usage.csv"
        )
        if len(error_genes) > 0:
            with open(output_dir / "error_genes.txt", "w") as file:
                file.write("\n".join(error_genes))
        return 0

    def run_inspect_mode(args: argparse.Namespace):
        # args = argparse.Namespace(gene_list=Path("/project/zanglab_project/hz9fq/RAG_project/input/test.txt"), constraint=[
        #     "astrocyte", "astrocytic"], output=Path("/sfs/gpfs/tardis/project/zanglab_project/hz9fq/RAG_project/output/test/"), species="human", auto_alias=False, suffix_allowed=True, pmid="41271638", pmcid=None)
        print("inspect mode:", args)

        g_list_path = args.gene_list
        ct_all_names = args.constraint
        output_dir = args.output
        g_species = args.species
        max_passages_to_review = args.max_passages
        auto_gene_alias = args.auto_alias
        celltype_suffix_allowed = args.suffix_allowed
        target_pmid = args.pmid
        target_pmcid = args.pmcid

        if target_pmid is None and target_pmcid is None:
            print(
                "At least one of PMID and PMCID must be provided.\nHint: --pmid <PMID> or --pmcid <PMCID>")
            exit()

        # optional parameters
        model_used = "gpt-5-mini"
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir/"evidence_passages", exist_ok=True)

        # read in gene list
        g_list = read_in_gene_list(g_list_path)

        # frist-step retrieval: retrieve target paper
        # test PMID: 41271638 PMCID: PMC12639169
        if target_pmid is not None:
            meta_return = get_metadata_from_europepmc(pmid=target_pmid)
            if len(meta_return) == 0:
                print("Requesting paper metadata failed, please provide valid PMID.")
                exit()
            if "pmcid" not in meta_return[0]:
                print("Requested PMID does not have full text on PMC.")
                exit()
            else:
                target_pmcid = meta_return[0]["pmcid"]
        elif target_pmcid is not None:
            meta_return = get_metadata_from_europepmc(pmcid=target_pmcid)
            if len(meta_return) == 0:
                print("Requesting paper metadata failed, please provide valid PMCID.")
                exit()
            target_pmid = meta_return[0]["pmid"]

        # read full text
        full_text_return = get_fulltext_from_europepmc(target_pmcid)
        if full_text_return["note"] != "":
            print(full_text_return["note"])
            exit()
        else:
            xml_text = full_text_return["xml_text"]

        # build citation
        citation = format_apa_from_europepmc(
            get_metadata_from_europepmc(pmcid=target_pmcid))

        # g is short for gene, ct is short for constraint
        error_genes = []
        report_dict_list = []
        token_usage_list = []

        for g_primary_name in g_list:
            # find gene aliases
            g_secondary_names = []
            if auto_gene_alias == True:
                try:
                    g_secondary_names = get_gene_aliases(
                        g_primary_name, g_species)
                    if g_secondary_names == ['']:
                        g_secondary_names = []
                except Exception as e:
                    print(
                        f"error occurred when search {g_primary_name} aliases from NCBI Gene, skip alias expansion: {e}")

            # initiate variables
            tracker = GPTUsageTracker()  # initiate token usage tracker
            report_dict = {"Gene": g_primary_name, "Summary": "",
                           "PMID": target_pmid, "Reference": citation, "Note": ""}

            # generate prompt inserts
            inserts = generate_prompt_insert(
                g_primary_name, g_secondary_names, ct_all_names)

            # construct prompt parameters
            # Load API key from environment variable
            client1 = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            prompt_paramters = {"g_insert": inserts["g_insert"],
                                "ct_insert": inserts["ct_insert"],
                                "client": client1}

            # second-step retrive: retrieve evidence passages
            # try to retrive evidence
            passage_df = get_evidence_passages(
                xml_full_text=xml_text,
                gene_names=[g_primary_name] + g_secondary_names,
                celltype_names=ct_all_names,
                top_n_keep=max_passages_to_review,
                celltype_suffix_allowed=celltype_suffix_allowed
            )

            if passage_df is None:
                report_dict["Note"] += "No relevant passages."
                report_dict_list.append(report_dict)
                usage_dict = tracker.report()
                usage_dict["gene"] = g_primary_name
                token_usage_list.append(usage_dict)
                continue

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
                report_dict["Note"] += "No function revealed."
                report_dict_list.append(report_dict)
                usage_dict = tracker.report()
                usage_dict["gene"] = g_primary_name
                token_usage_list.append(usage_dict)
                continue

            # generate article summary
            print(f"Generating summary for {g_primary_name}")
            article_summary = summarize_article(
                passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, model=model_used)

            # verify article summaries
            veri_summary = verify_article_summary(
                article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, model=model_used)

            if veri_summary == "":
                report_dict["Note"] += "No function revealed."
                report_dict_list.append(report_dict)
                usage_dict = tracker.report()
                usage_dict["gene"] = g_primary_name
                token_usage_list.append(usage_dict)
                continue
            else:
                report_dict["Summary"] = veri_summary

            # save evidence passages
            passage_df.to_csv(output_dir / "evidence_passages" /
                              f"{g_primary_name}_PMID{target_pmid}_evidence_passages.csv", index=False)

            report_dict_list.append(report_dict)
            usage_dict = tracker.report()
            usage_dict["gene"] = g_primary_name
            token_usage_list.append(usage_dict)

        pd.DataFrame(report_dict_list).to_csv(
            output_dir / "GeneKnow_report.csv", index=False)
        pd.DataFrame(token_usage_list).to_csv(
            output_dir / "token_usage.csv"
        )

        if len(error_genes) > 0:
            with open(output_dir / "error_genes.txt", "w") as file:
                file.write("\n".join(error_genes))

        return 0

    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="GeneKnow",
            description="GeneKnow tool with subcommand discover and inspect"
        )

        subparsers = parser.add_subparsers(
            dest="command",
            required=True,  # require subcommand
            metavar="{discover,inspect}"  # available subcommands
        )

        # --- subcommand: discover ---
        p_discover = subparsers.add_parser(
            "discover", help="Automatically search papers through PUBMED"
        )
        p_discover.add_argument(
            "-g", "--gene-list", type=Path,
            help="Path of a input gene list"
        )
        p_discover.add_argument(
            "-c", "--constraint",
            nargs="+",          # one or more values
            help='List of contraint aliases; terms are interchangable. (e.g. treg, "regulatory t cell")'
        )
        p_discover.add_argument(
            "-o", "--output",
            type=Path, help='The directory to save output files'
        )
        p_discover.add_argument(
            "-s", "--species",
            type=str,
            default="human",
            help='species for gene aliases matching'
        )
        p_discover.add_argument(
            "--max-papers",
            type=int,
            default=3,
            help='Max number of papers to review'
        )
        p_discover.add_argument(
            "--max-passages",
            type=int,
            default=3,
            help='Max number of passages (paragraphs) to review per passage'
        )
        p_discover.add_argument(
            "--search-engine",
            default="pubmed",
            choices=SEARCH_DISPATCH.keys(),
            help="Search engine to use"
        )
        p_discover.add_argument(
            "-E", "--exact-gene-name",
            action="store_false",
            dest="auto_alias",
            help='Match exact gene name, BAN automatic aliases matching.'
        )
        p_discover.add_argument(
            "-N", "--suffix-not-allowed",
            action="store_false",
            dest="suffix_allowed",
            help='DO NOT consider potential suffix for the constraint field (e.g. plural forms) if set'
        )
        p_discover.set_defaults(func=run_discover_mode,
                                auto_alias=True, suffix_allowed=True)

        # --- subcommand: inspect ---
        p_inspect = subparsers.add_parser(
            "inspect", help="Inspect a specific paper using PMID"
        )
        p_inspect.add_argument(
            "-g", "--gene-list", type=Path,
            help="Path of a input gene list"
        )
        p_inspect.add_argument(
            "-c", "--constraint",
            nargs="+",          # one or more values
            help='List of contraint aliases; terms are interchangable. (e.g. treg, "regulatory t cell")'
        )
        p_inspect.add_argument(
            "-o", "--output",
            type=Path, help='The directory to save output files'
        )
        p_inspect.add_argument(
            "-s", "--species",
            type=str,
            default="human",
            help='species for gene aliases matching'
        )
        p_inspect.add_argument(
            "--max-passages",
            type=int,
            default=3,
            help='Max number of passages (paragraphs) to review per passage'
        )
        p_inspect.add_argument(
            "-E", "--exact-gene-name",
            action="store_false",
            dest="auto_alias",
            help='Match exact gene name, BAN automatic aliases matching.'
        )
        p_inspect.add_argument(
            "--pmid",
            type=str,
            help='PMID for paper to inspect'
        )
        p_inspect.add_argument(
            "--pmcid",
            type=str,
            help='PMCID for paper to inspect'
        )
        p_inspect.add_argument(
            "-N", "--suffix-not-allowed",
            action="store_false",
            dest="suffix_allowed",
            help='DO NOT consider potential suffix for the constraint field (e.g. plural forms) if set'
        )
        p_inspect.set_defaults(func=run_inspect_mode,
                               auto_alias=True, suffix_allowed=True)

        return parser

    parser = build_parser()
    args = parser.parse_args()

    args.func(args)


if __name__ == "__main__":
    main()
