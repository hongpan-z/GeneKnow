from GeneKnow.gpt_prompts import *
from GeneKnow.check_gene_aliases import *
from GeneKnow.retriever import *
from GeneKnow.text_process import *
from GeneKnow.api.europepmc import search_europepmc, get_metadata_from_europepmc, format_apa_from_europepmc, get_fulltext_from_europepmc
from GeneKnow.discover import retrive_passages_from_papers
from GeneKnow.test import summarize_full_article
import pandas as pd
import argparse
from openai import OpenAI
from pathlib import Path
import os


def main():
    def run_inspect_mode(args: argparse.Namespace):
        print("inspect mode:", args)
        print()

        g_list_path = args.gene_list
        ct_all_names = args.constraint
        output_dir = args.output
        g_species = args.species
        auto_gene_alias = args.auto_alias
        celltype_suffix_allowed = args.suffix_allowed
        target_pmid = args.pmid
        target_pmcid = args.pmcid

        if target_pmid is None and target_pmcid is None:
            print(
                "At least one of PMID and PMCID must be provided.\nHint: --pmid <PMID> or --pmcid <PMCID>")
            exit()

        # optional parameters
        # fast review 3, deep review 5
        max_passages_to_review = 3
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
            veri_return = verify_article_summary(
                article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, model=model_used)

            if len(veri_return["claims"]) == 0:
                report_dict["Note"] += "No function revealed."
                report_dict_list.append(report_dict)
                usage_dict = tracker.report()
                usage_dict["gene"] = g_primary_name
                token_usage_list.append(usage_dict)
                continue
            else:
                report_dict["Summary"] = veri_return["verified_summary"]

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

    def run_inspect2_mode(args: argparse.Namespace):
        print("inspect mode:", args)
        print("inspect2 does second-step retrival, without self-verification")

        g_list_path = args.gene_list
        ct_all_names = args.constraint
        output_dir = args.output
        g_species = args.species
        auto_gene_alias = args.auto_alias
        celltype_suffix_allowed = args.suffix_allowed
        target_pmid = args.pmid
        target_pmcid = args.pmcid

        if target_pmid is None and target_pmcid is None:
            print(
                "At least one of PMID and PMCID must be provided.\nHint: --pmid <PMID> or --pmcid <PMCID>")
            exit()

        # optional parameters
        # fast review 3, deep review 5
        max_passages_to_review = 3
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

            if len(article_summary) == 0:
                report_dict["Note"] += "No function revealed."
                report_dict_list.append(report_dict)
                usage_dict = tracker.report()
                usage_dict["gene"] = g_primary_name
                token_usage_list.append(usage_dict)
                continue
            else:
                report_dict["Summary"] = article_summary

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

    def run_inspect3_mode(args: argparse.Namespace):
        print("inspect3 mode:", args)
        print("inspect3 does not do second-step retrival, does not do self-verification")

        g_list_path = args.gene_list
        ct_all_names = args.constraint
        output_dir = args.output
        g_species = args.species
        auto_gene_alias = args.auto_alias
        celltype_suffix_allowed = args.suffix_allowed
        target_pmid = args.pmid
        target_pmcid = args.pmcid

        if target_pmid is None and target_pmcid is None:
            print(
                "At least one of PMID and PMCID must be provided.\nHint: --pmid <PMID> or --pmcid <PMCID>")
            exit()

        # optional parameters
        # fast review 3, deep review 5
        max_passages_to_review = 3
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

        full_text = extract_paragraphs_from_xml(xml_text)
        full_text = "\n".join(full_text)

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

            # generate article summary
            print(f"Generating summary for {g_primary_name}")
            article_summary = summarize_full_article(
                full_text, tracker, prompt_paramters, model=model_used)

            report_dict["Summary"] = article_summary

            report_dict_list.append(report_dict)
            usage_dict = tracker.report()
            usage_dict["gene"] = g_primary_name
            token_usage_list.append(usage_dict)

        # save evidence passages
        passage_df = [{"text": full_text, "jr_score": "", "summary": ""}]
        pd.DataFrame(passage_df).to_csv(output_dir / "evidence_passages" /
                                        f"{g_primary_name}_PMID{target_pmid}_evidence_passages.csv", index=False)

        pd.DataFrame(report_dict_list).to_csv(
            output_dir / "GeneKnow_report.csv", index=False)
        pd.DataFrame(token_usage_list).to_csv(
            output_dir / "token_usage.csv"
        )

        if len(error_genes) > 0:
            with open(output_dir / "error_genes.txt", "w") as file:
                file.write("\n".join(error_genes))

        return 0

    def run_inspect4_mode(args: argparse.Namespace):
        print("inspect4 mode:", args)
        return 0

    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="GeneKnow",
            description="GeneKnow tool with subcommand discover and inspect"
        )

        subparsers = parser.add_subparsers(
            dest="command",
            required=True,  # require subcommand
            # available subcommands
            metavar="{inspect, insepct2, insepct3, insepct4}"
        )

        # --- subcommand: inspect ---
        p_inspect = subparsers.add_parser(
            "inspect", help="Inspect a specific paper using PMID"
        )
        p_inspect.add_argument(
            "-g", "--gene_list", type=Path,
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

        # --- subcommand: inspect2 ---
        p_inspect2 = subparsers.add_parser(
            "inspect2", help="Inspect a specific paper using PMID"
        )
        p_inspect2.add_argument(
            "-g", "--gene_list", type=Path,
            help="Path of a input gene list"
        )
        p_inspect2.add_argument(
            "-c", "--constraint",
            nargs="+",          # one or more values
            help='List of contraint aliases; terms are interchangable. (e.g. treg, "regulatory t cell")'
        )
        p_inspect2.add_argument(
            "-o", "--output",
            type=Path, help='The directory to save output files'
        )
        p_inspect2.add_argument(
            "-s", "--species",
            type=str,
            default="human",
            help='species for gene aliases matching'
        )
        p_inspect2.add_argument(
            "-E", "--exact-gene-name",
            action="store_false",
            dest="auto_alias",
            help='Match exact gene name, BAN automatic aliases matching.'
        )
        p_inspect2.add_argument(
            "--pmid",
            type=str,
            help='PMID for paper to inspect'
        )
        p_inspect2.add_argument(
            "--pmcid",
            type=str,
            help='PMCID for paper to inspect'
        )
        p_inspect2.add_argument(
            "-N", "--suffix-not-allowed",
            action="store_false",
            dest="suffix_allowed",
            help='DO NOT consider potential suffix for the constraint field (e.g. plural forms) if set'
        )
        p_inspect2.set_defaults(func=run_inspect2_mode,
                                auto_alias=True, suffix_allowed=True)

        # --- subcommand: inspect3 ---
        p_inspect3 = subparsers.add_parser(
            "inspect3", help="Inspect a specific paper using PMID"
        )
        p_inspect3.add_argument(
            "-g", "--gene_list", type=Path,
            help="Path of a input gene list"
        )
        p_inspect3.add_argument(
            "-c", "--constraint",
            nargs="+",          # one or more values
            help='List of contraint aliases; terms are interchangable. (e.g. treg, "regulatory t cell")'
        )
        p_inspect3.add_argument(
            "-o", "--output",
            type=Path, help='The directory to save output files'
        )
        p_inspect3.add_argument(
            "-s", "--species",
            type=str,
            default="human",
            help='species for gene aliases matching'
        )
        p_inspect3.add_argument(
            "-E", "--exact-gene-name",
            action="store_false",
            dest="auto_alias",
            help='Match exact gene name, BAN automatic aliases matching.'
        )
        p_inspect3.add_argument(
            "--pmid",
            type=str,
            help='PMID for paper to inspect'
        )
        p_inspect3.add_argument(
            "--pmcid",
            type=str,
            help='PMCID for paper to inspect'
        )
        p_inspect3.add_argument(
            "-N", "--suffix-not-allowed",
            action="store_false",
            dest="suffix_allowed",
            help='DO NOT consider potential suffix for the constraint field (e.g. plural forms) if set'
        )
        p_inspect3.set_defaults(func=run_inspect3_mode,
                                auto_alias=True, uffix_allowed=True)

        # --- subcommand: inspect4 ---
        p_inspect4 = subparsers.add_parser(
            "inspect4", help="Inspect a specific paper using PMID"
        )
        p_inspect4.add_argument(
            "-g", "--gene_list", type=Path,
            help="Path of a input gene list"
        )
        p_inspect4.add_argument(
            "-c", "--constraint",
            nargs="+",          # one or more values
            help='List of contraint aliases; terms are interchangable. (e.g. treg, "regulatory t cell")'
        )
        p_inspect4.add_argument(
            "-o", "--output",
            type=Path, help='The directory to save output files'
        )
        p_inspect4.add_argument(
            "-s", "--species",
            type=str,
            default="human",
            help='species for gene aliases matching'
        )
        p_inspect4.add_argument(
            "-E", "--exact-gene-name",
            action="store_false",
            dest="auto_alias",
            help='Match exact gene name, BAN automatic aliases matching.'
        )
        p_inspect4.add_argument(
            "--pmid",
            type=str,
            help='PMID for paper to inspect'
        )
        p_inspect4.add_argument(
            "--pmcid",
            type=str,
            help='PMCID for paper to inspect'
        )
        p_inspect4.add_argument(
            "-N", "--suffix-not-allowed",
            action="store_false",
            dest="suffix_allowed",
            help='DO NOT consider potential suffix for the constraint field (e.g. plural forms) if set'
        )
        p_inspect4.set_defaults(func=run_inspect4_mode,
                                auto_alias=True, suffix_allowed=True)

        return parser

    parser = build_parser()
    args = parser.parse_args()

    args.func(args)


if __name__ == "__main__":
    main()
