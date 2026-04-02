#!/usr/bin/env python3
"""Dual-output inspection mode pipeline - generates both verified and unverified outputs."""

import asyncio
import argparse
import logging
from pathlib import Path
import os
import sys
from openai import AsyncOpenAI

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from geneknow.core.config import CONFIG
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.llm.prompts import summarize_passage, summarize_article, verify_article_summary
from geneknow.api.europepmc import get_fulltext_from_europepmc, format_apa_from_europepmc
from geneknow.processing.retrieval import get_evidence_passages
from geneknow.utils.helpers import (
    validate_project_name, initialize_output_files, resolve_gene_source,
    get_target_paper, write_report_entry, write_usage_entry, early_cancel,
    prepare_gene_context
)

logger = logging.getLogger(__name__)


async def async_naive_inspect_2(args, locks_dict):
    """Run dual-output inspection mode asynchronously (generates both verified and unverified outputs).

    Args:
        args: Parsed command line arguments
        locks_dict: Dictionary of async locks
    """
    # Set global locks from dict
    global out_report_lock, out_usage_lock, europepmc_lock, ncbi_lock, tracker_lock, error_genes_lock
    out_report_lock = locks_dict['out_report_lock']
    out_usage_lock = locks_dict['out_usage_lock']
    europepmc_lock = locks_dict['europepmc_lock']
    ncbi_lock = locks_dict['ncbi_lock']
    tracker_lock = locks_dict['tracker_lock']
    error_genes_lock = locks_dict['error_genes_lock']

    print("dual_output_inspect mode:", args)

    # Validate project names
    if not validate_project_name(args.name):
        logger.error(
            "Project name must contain only alphanumeric characters, hyphens, and underscores.")
        return 1
    if not validate_project_name(args.pseudo_name):
        logger.error(
            "Pseudo project name must contain only alphanumeric characters, hyphens, and underscores.")
        return 1

    # Create project subdirectories
    project_dir_final = args.outdir / args.name
    project_dir_pseudo = args.outdir / args.pseudo_name

    ct_all_names = args.constraint

    # optional parameters
    model_used = CONFIG.DEFAULT_MODEL

    # Initialize output files and directories for both
    await initialize_output_files(project_dir_final, "inspect")
    await initialize_output_files(project_dir_pseudo, "inspect_pseudo")

    # read in gene list
    g_list = resolve_gene_source(args)

    # Load API key from environment variable
    client_async = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"))
    openai_semaphore = asyncio.Semaphore(CONFIG.OPENAI_SEMAPHORE_LIMIT)

    # Initialize error genes tracking
    error_genes = []

    # first-step retrieval: retrieve target paper
    # test PMID: 41271638 PMCID: PMC12639169
    paper_metadata = await get_target_paper(args, europepmc_lock)
    target_pmid = paper_metadata[0]["pmid"]
    target_pmcid = paper_metadata[0]["pmcid"]

    # read full text
    full_text_return = await get_fulltext_from_europepmc(target_pmcid, europepmc_lock)
    if full_text_return["note"] != "":
        print(full_text_return["note"])
        return 1
    xml_text = full_text_return["xml_text"]

    # build citation
    try:
        citation = format_apa_from_europepmc(paper_metadata)
    except Exception:
        citation = f"PMID: {target_pmid}"

    async def per_gene_inspect(g_primary_name, args, client, semaphore, error_genes):
        report_dict = {"Gene": g_primary_name, "Summary": "",
                       "PMID": target_pmid, "Reference": citation, "Note": ""}
        tracker = GPTUsageTracker()

        # Prepare gene context (aliases and prompt parameters)
        gene_context = await prepare_gene_context(
            g_primary_name, args.species, args.auto_alias,
            ct_all_names, ncbi_lock, client
        )
        g_secondary_names = gene_context["secondary_names"]
        prompt_paramters = gene_context["prompt_parameters"]

        passage_df = get_evidence_passages(
            xml_full_text=xml_text,
            gene_names=[g_primary_name] + g_secondary_names,
            celltype_names=ct_all_names,
            top_n_keep=args.max_passages,
            celltype_suffix_allowed=args.suffix_allowed
        )

        if passage_df is None or len(passage_df) == 0:
            await early_cancel(project_dir_final, g_primary_name, "No relevant passages.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        print(
            f"[PMID {target_pmid}] Generating passage summaries for {g_primary_name}...")
        passage_summaries = await asyncio.gather(*(summarize_passage(psg, tracker, prompt_paramters, tracker_lock, semaphore, model=model_used) for psg in passage_df["text"]), return_exceptions=True)
        passage_df["summary"] = passage_summaries

        valid_indices = passage_df[passage_df["summary"]
                                   != CONFIG.NO_FUNCTION_MARKER].index
        if len(valid_indices) == 0:
            await early_cancel(project_dir_final, g_primary_name,
                               "No function was revealed by this paper.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        print(
            f"[PMID {target_pmid}] Generating the article summary for {g_primary_name}...")
        try:
            article_summary = await summarize_article(
                passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, tracker_lock, semaphore, model=model_used)
        except Exception:
            await early_cancel(project_dir_final, g_primary_name,
                               "An error occurred while generating the summary.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        if article_summary == "" or article_summary == CONFIG.NO_FUNCTION_MARKER:
            await early_cancel(project_dir_final, g_primary_name,
                               "No function was revealed by this paper.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        # Save pseudo output (unverified) BEFORE verification
        report_dict_pseudo = report_dict.copy()
        report_dict_pseudo["Summary"] = article_summary

        # Write identical passage CSVs to both directories
        passage_df.to_csv(project_dir_pseudo / CONFIG.EVIDENCE_PASSAGES_SUBDIR /
                          f"{g_primary_name}_PMID{target_pmid}_evidence_passages.csv", index=False)
        passage_df.to_csv(project_dir_final / CONFIG.EVIDENCE_PASSAGES_SUBDIR /
                          f"{g_primary_name}_PMID{target_pmid}_evidence_passages.csv", index=False)

        # Write pseudo report (unverified)
        await write_report_entry(project_dir_pseudo, report_dict_pseudo, out_report_lock, "inspect_pseudo")

        # Now run verification step
        print(
            f"[PMID {target_pmid}] Verifying the article summary for {g_primary_name}...")
        try:
            veri_result = await verify_article_summary(
                article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, tracker_lock, semaphore, model=model_used)
            # Unpack the tuple: (verified_summary, final_claims, revision_list)
            veri_summary = veri_result[0]
        except Exception:
            await early_cancel(project_dir_final, g_primary_name,
                               "An error occurred while verifying the summary.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        if veri_summary == "" or veri_summary == CONFIG.NO_FUNCTION_MARKER:
            await early_cancel(project_dir_final, g_primary_name,
                               "No function was revealed by this paper.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        # Save final output (verified)
        report_dict["Summary"] = veri_summary
        await write_report_entry(project_dir_final, report_dict, out_report_lock, "inspect")
        await write_usage_entry(project_dir_final, tracker, g_primary_name, out_usage_lock)

        # Check if report has an error note (only for genes that weren't early cancelled)
        if report_dict.get("Note", "").startswith("An error"):
            async with error_genes_lock:
                error_genes.append(g_primary_name)

        return None

    await asyncio.gather(*(per_gene_inspect(g, args, client_async, openai_semaphore, error_genes) for g in g_list), return_exceptions=True)

    # Write error genes to both directories
    if error_genes:
        error_genes_path_final = project_dir_final / "error_genes.txt"
        error_genes_path_pseudo = project_dir_pseudo / "error_genes.txt"
        with open(error_genes_path_final, "w") as file:
            file.write("\n".join(error_genes))
        with open(error_genes_path_pseudo, "w") as file:
            file.write("\n".join(error_genes))
        print(f"Error genes written to: {error_genes_path_final} and {error_genes_path_pseudo}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    from geneknow.core.config import CONFIG

    parser = argparse.ArgumentParser(
        prog="dual_output_inspect",
        description="Dual-output inspection mode - generates both verified and unverified outputs"
    )

    parser.add_argument(
        "-g", "--genes",
        nargs="+",          # one or more values
        help="Genes you want to inspect"
    )
    parser.add_argument(
        "-G", "--genes-file", type=Path,
        help="Path of a input gene list"
    )
    parser.add_argument(
        "-c", "--constraint",
        nargs="+",          # one or more values
        help='List of contraint aliases; terms are interchangable. (e.g. treg, "regulatory t cell")'
    )
    parser.add_argument(
        "-o", "--outdir",
        type=Path,
        default=Path("output"),
        help='The directory to save output files (default: output)'
    )
    parser.add_argument(
        "-n", "--name",
        type=str,
        required=True,
        help='Project name for final verified output (alphanumeric, hyphens, underscores only). Output will be saved to outdir/name/'
    )
    parser.add_argument(
        "--pseudo-name",
        type=str,
        required=True,
        help='Project name for unverified mid-way output (alphanumeric, hyphens, underscores only). Output will be saved to outdir/pseudo_name/'
    )
    parser.add_argument(
        "-s", "--species",
        type=str,
        default="human",
        help='species for gene aliases matching'
    )
    parser.add_argument(
        "--max-passages",
        type=int,
        default=CONFIG.DEFAULT_MAX_PASSAGES,
        help='Max number of passages (paragraphs) to review per passage'
    )
    parser.add_argument(
        "-E", "--exact-gene-name",
        action="store_false",
        dest="auto_alias",
        help='Match exact gene name, BAN automatic aliases matching.'
    )
    parser.add_argument(
        "--pmid",
        type=str,
        help='PMID for paper to inspect'
    )
    parser.add_argument(
        "--pmcid",
        type=str,
        help='PMCID for paper to inspect'
    )
    parser.add_argument(
        "-N", "--suffix-not-allowed",
        action="store_false",
        dest="suffix_allowed",
        help='DO NOT consider potential suffix for the constraint field (e.g. plural forms) if set'
    )
    parser.set_defaults(auto_alias=True, suffix_allowed=True)

    return parser


def main():
    """Main entry point."""
    parser = build_parser()
    args = parser.parse_args()

    # Setup locks
    out_report_lock = asyncio.Lock()
    out_usage_lock = asyncio.Lock()
    europepmc_lock = asyncio.Lock()
    ncbi_lock = asyncio.Lock()
    tracker_lock = asyncio.Lock()
    error_genes_lock = asyncio.Lock()

    locks_dict = {
        'out_report_lock': out_report_lock,
        'out_usage_lock': out_usage_lock,
        'europepmc_lock': europepmc_lock,
        'ncbi_lock': ncbi_lock,
        'tracker_lock': tracker_lock,
        'error_genes_lock': error_genes_lock
    }

    result = asyncio.run(async_naive_inspect_2(args, locks_dict))
    sys.exit(result)


if __name__ == "__main__":
    main()
