from GeneKnow.gpt_prompts import *
from GeneKnow.check_gene_aliases import get_gene_aliases
from GeneKnow.retriever import *
from GeneKnow.text_process import *
from GeneKnow.api.europepmc import search_europepmc, get_metadata_from_europepmc, format_apa_from_europepmc, get_fulltext_from_europepmc
from GeneKnow.api.pubmed import search_pubmed
from GeneKnow.discover import retrieve_passages_from_papers
from GeneKnow.config import CONFIG, CSV_HEADERS
from GeneKnow.html_generator import generate_html_report, generate_paper_html_report
import time
import pandas as pd
import argparse
from openai import OpenAI, AsyncOpenAI
from pathlib import Path
import os
import asyncio
import logging
import re

# initiate locks
out_report_lock = asyncio.Lock()
out_usage_lock = asyncio.Lock()
pubmed_lock = asyncio.Lock()
europepmc_lock = asyncio.Lock()
ncbi_lock = asyncio.Lock()
tracker_lock = asyncio.Lock()
error_genes_lock = asyncio.Lock()
# initiate global variables
N_OPENAI_SEMAPHORE = CONFIG.OPENAI_SEMAPHORE_LIMIT

# Setup logging
logger = logging.getLogger(__name__)


def validate_project_name(name: str) -> bool:
    """Validate that project name only contains alphanumeric, hyphens, and underscores.

    Args:
        name: Project name to validate

    Returns:
        bool: True if valid, False otherwise
    """
    if not name:
        return False
    # Pattern: alphanumeric + hyphen + underscore only, max 255 chars
    pattern = r'^[a-zA-Z0-9_-]+$'
    return bool(re.match(pattern, name)) and len(name) <= 255


async def initialize_output_files(outdir: Path, mode: str) -> None:
    """Create output directories and CSV files with headers.

    Args:
        outdir: Output directory path
        mode: Either "discover" or "inspect"
    """
    try:
        os.makedirs(outdir, exist_ok=True)

        if mode == "discover":
            os.makedirs(outdir / CONFIG.SYNOPSES_SUBDIR, exist_ok=True)
            os.makedirs(outdir / CONFIG.ARTICLE_SUMMARIES_SUBDIR,
                        exist_ok=True)
            os.makedirs(outdir / "html", exist_ok=True)

        os.makedirs(outdir / CONFIG.EVIDENCE_PASSAGES_SUBDIR, exist_ok=True)

        # Create report file with standardized header
        report_path = outdir / CONFIG.REPORT_FILENAME
        with open(report_path, "w") as file:
            file.write(",".join(CSV_HEADERS["report"]) + "\n")

        # Create usage file with standardized header
        usage_path = outdir / CONFIG.USAGE_FILENAME
        with open(usage_path, "w") as file:
            file.write(",".join(CSV_HEADERS["usage"]) + "\n")

    except Exception as e:
        logger.error(f"Failed to initialize output files: {e}")
        raise


async def write_report_entry(outdir: Path, report_dict: dict, lock: asyncio.Lock, mode: str = "discover") -> None:
    """Thread-safe CSV report writing.

    Args:
        outdir: Output directory path
        report_dict: Dictionary with report data matching CSV_HEADERS["report"]
        lock: Async lock for thread safety
        mode: Either "discover" or "inspect" (for logging purposes)
    """
    try:
        async with lock:
            pd.DataFrame([report_dict]).to_csv(
                outdir / CONFIG.REPORT_FILENAME,
                mode="a",
                index=False,
                header=False
            )
    except Exception as e:
        logger.error(
            f"Failed to write report entry for gene {report_dict.get('Gene', 'unknown')}: {e}")


async def write_usage_entry(outdir: Path, tracker, gene: str, lock: asyncio.Lock) -> None:
    """Thread-safe token usage CSV writing.

    Args:
        outdir: Output directory path
        tracker: GPTUsageTracker instance
        gene: Gene name
        lock: Async lock for thread safety
    """
    try:
        usage_dict = tracker.report()
        usage_dict["gene"] = gene

        async with lock:
            pd.DataFrame([usage_dict]).to_csv(
                outdir / CONFIG.USAGE_FILENAME,
                mode="a",
                index=False,
                header=False
            )
    except Exception as e:
        logger.error(f"Failed to write usage entry for gene {gene}: {e}")


async def early_cancel(outdir: Path, gene: str, message: str, report_dict: dict,
                       tracker, report_lock: asyncio.Lock, usage_lock: asyncio.Lock,
                       mode: str = "discover",
                       error_genes: list = None) -> dict:
    """Handle early termination with both report and usage output.

    Catches all exceptions internally and logs them. Never propagates exceptions.
    If message starts with "An error", adds gene to error_genes list.

    Args:
        outdir: Output directory path
        gene: Gene name
        message: Error/cancellation message
        report_dict: Report dictionary to update
        tracker: GPTUsageTracker instance
        report_lock: Lock for report file
        usage_lock: Lock for usage file
        mode: Either "discover" or "inspect"
        error_genes: Optional list to collect genes with error messages

    Returns:
        The report_dict with the note set
    """
    try:
        report_dict["Note"] = message
        await write_report_entry(outdir, report_dict, report_lock, mode)
        await write_usage_entry(outdir, tracker, gene, usage_lock)

        # Track genes with error messages
        if message.startswith("An error") and error_genes is not None:
            async with error_genes_lock:
                error_genes.append(gene)
    except Exception as e:
        logger.error(
            f"Failed to write early cancel output for gene {gene}: {e}")

    return report_dict


async def prepare_gene_context(g_primary_name: str, species: str, auto_alias: bool,
                               ct_all_names: list, ncbi_lock: asyncio.Lock,
                               client) -> dict:
    """Fetch gene aliases and generate prompt parameters.

    Args:
        g_primary_name: Primary gene name
        species: Species for gene aliases
        auto_alias: Whether to fetch aliases automatically
        ct_all_names: List of constraint/cell type names
        ncbi_lock: Lock for NCBI API calls
        client: AsyncOpenAI client

    Returns:
        Dictionary with secondary_names, inserts, and prompt_parameters
    """
    # Find gene aliases
    g_secondary_names = []
    if auto_alias:
        g_secondary_names = await get_gene_aliases(ncbi_lock, g_primary_name, species)
        if g_secondary_names == ['']:
            g_secondary_names = []

    # Generate prompt inserts
    inserts = generate_prompt_insert(
        g_primary_name, g_secondary_names, ct_all_names)

    # Construct prompt parameters
    prompt_parameters = {
        "g_insert": inserts["g_insert"],
        "ct_insert": inserts["ct_insert"],
        "client": client
    }

    return {
        "secondary_names": g_secondary_names,
        "inserts": inserts,
        "prompt_parameters": prompt_parameters
    }


def main():
    SEARCH_DISPATCH = {
        "pubmed": search_pubmed,
        "europepmc": search_europepmc,
    }

    def run_discover_mode(args: argparse.Namespace):
        asyncio.run(async_discover(args))

    async def async_discover(args: argparse.Namespace):
        # args = argparse.Namespace(gene_list=Path("/project/zanglab_project/hz9fq/RAG_project/input/test.txt"), constraint=[
        #     "astrocyte", "astrocytic"], outdir=Path("/sfs/gpfs/tardis/project/zanglab_project/hz9fq/RAG_project/output/test/"), species="human", auto_alias=False, suffix_allowed=True, search_engine="pubmed", max_papers=3, max_passages=3)

        print("discover mode:", args)

        # Validate project name
        if not validate_project_name(args.name):
            print(
                "Error: Project name must contain only alphanumeric characters, hyphens, and underscores.")
            return 1

        # Create project subdirectory
        project_dir = args.outdir / args.name

        search_fun = SEARCH_DISPATCH[args.search_engine]

        # read in gene list
        g_list = read_in_gene_list(args.gene_list)

        # optional parameters
        model_used = CONFIG.DEFAULT_MODEL

        # Initialize output files and directories
        await initialize_output_files(project_dir, "discover")

        # g is short for gene, ct is short for constraint
        # error_genes = []

        # Load API key from environment variable
        client_async = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"))
        # at most 5 ChatGPT calls will be excuted at the same time
        openai_semaphore = asyncio.Semaphore(N_OPENAI_SEMAPHORE)

        # Initialize error genes tracking
        error_genes = []

        async def per_gene_discover(g_primary_name, args, client, semaphore, error_genes):
            ct_all_names = args.constraint

            report_note = ""

            # initiate variables
            tracker = GPTUsageTracker()  # initiate token usage tracker
            # Use standardized CSV headers (Summary instead of Synopsis, PMID field added)
            report_dict = {"Gene": g_primary_name, "Summary": "",
                           "PMID": "", "References": "", "Note": ""}

            # Prepare gene context (aliases and prompt parameters)
            gene_context = await prepare_gene_context(
                g_primary_name, args.species, args.auto_alias,
                ct_all_names, ncbi_lock, client
            )
            g_secondary_names = gene_context["secondary_names"]
            prompt_paramters = gene_context["prompt_parameters"]

            # generate query string
            query_string = generate_query(g_primary_name, g_secondary_names,
                                          ct_all_names)
            print(f"Search query: {query_string}")

            # first-step retrieval: retrieve relevant papers
            try:
                pubmed_res = await search_fun(
                    query=query_string, pubmed_lock=pubmed_lock, europepmc_lock=europepmc_lock, max_results=CONFIG.MAX_SEARCH_RESULTS)
            except Exception as e:
                return await early_cancel(project_dir, g_primary_name,
                                          "An error occurred while searching for papers.",
                                          report_dict, tracker, out_report_lock, out_usage_lock, "discover",
                                          error_genes)

            # Only keep papers with PMCID
            pubmed_res = [
                paper_dict for paper_dict in pubmed_res if paper_dict['pmcid'] != '']

            if len(pubmed_res) == 0:
                return await early_cancel(project_dir, g_primary_name,
                                          "No relevant papers with PMCID were found or available.",
                                          report_dict, tracker, out_report_lock, out_usage_lock, "discover",
                                          error_genes)

            # second-step retreive: retrieve evidence passages
            out_dict = await retrieve_passages_from_papers(pubmed_res, args.max_papers, args.max_passages, [
                g_primary_name] + g_secondary_names, ct_all_names, europepmc_lock, args.suffix_allowed)
            papers_to_review = out_dict["papers_to_review"]
            passage_df_list = out_dict["passage_df_list"]
            report_note += out_dict["note"]

            # review a paper, return a verified summary
            async def review_the_paper(paper: dict, passage_df: pd.core.frame.DataFrame, args, semaphore):
                if len(passage_df) == 0:
                    return {"id": paper["pmid"], "summary": "", "note": "No relevant passage was found in this paper."}

                # summarize evidence passages
                print(
                    f"[PMID {paper['pmid']}] Generating passage summaries...")
                passage_summary = await asyncio.gather(*(summarize_passage(psg, tracker, prompt_paramters, tracker_lock, openai_semaphore, model=model_used) for psg in passage_df["text"]), return_exceptions=True)

                passage_df["summary"] = passage_summary

                # output evidence passages and passage summaries
                passage_df.to_csv(project_dir / CONFIG.EVIDENCE_PASSAGES_SUBDIR /
                                  f"{g_primary_name}_PMID{paper['pmid']}_evidence_passages.csv", index=False)

                # skip if none of the passages revealed function
                valid_indices = passage_df[passage_df["summary"]
                                           != CONFIG.NO_FUNCTION_MARKER].index
                if len(valid_indices) == 0:
                    return {"id": paper["pmid"], "summary": "", "note": "No function was revealed by this paper."}

                # generate article summary
                print(
                    f"[PMID {paper['pmid']}] Generating the article summary...")
                try:
                    article_summary = await summarize_article(
                        passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, tracker_lock, openai_semaphore, model=model_used)
                except Exception as e:
                    return {"id": paper["pmid"], "summary": "", "note": "An error occurred while generating the summary."}

                # verify article summaries
                print(
                    f"[PMID {paper['pmid']}] Verifying the article summary...")
                try:
                    veri_summary = await verify_article_summary(
                        article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, tracker_lock, openai_semaphore, model=model_used)
                except Exception as e:
                    return {"id": paper["pmid"], "summary": "", "note": "An error occurred while verifying the summary."}

                return {"id": paper["pmid"], "summary": veri_summary, "note": ""}

            # verified_article_summaries has the same length as papers_to_review
            verified_article_summaries = await asyncio.gather(*(review_the_paper(papers_to_review[i], passage_df_list[i], args, openai_semaphore) for i in range(len(papers_to_review))), return_exceptions=True)

            # Check if any paper had an error note
            if any(d.get("note", "").startswith("An error") for d in verified_article_summaries if isinstance(d, dict)):
                async with error_genes_lock:
                    error_genes.append(g_primary_name)

            # construct citations
            for paper in papers_to_review:
                try:
                    full_meta = await get_metadata_from_europepmc(
                        europepmc_lock=europepmc_lock, pmcid=paper["pmcid"])
                    paper["citation"] = format_apa_from_europepmc(full_meta)
                except:
                    paper["citation"] = f"PMID: {paper['pmid']}"

            # Compose synopsis
            # skip if all the article summaries are blank
            if all(d["summary"] == "" for d in verified_article_summaries):
                return await early_cancel(project_dir, g_primary_name,
                                          "No verified evidence for synopsis generation.",
                                          report_dict, tracker, out_report_lock, out_usage_lock, "discover",
                                          error_genes)

            print("Generating synopsis...")
            synopsis = await generate_synopsis(
                verified_article_summaries, tracker, prompt_paramters, tracker_lock, semaphore, model=model_used)

            if len(synopsis) > 0:
                synopsis_out = format_synopsis(synopsis, papers_to_review)

                synopsis_text_integrated = synopsis_out["synopsis"] + \
                    "\n\n" + synopsis_out['bibliography']

                report_dict["Summary"] = synopsis_out["synopsis"]
                report_dict["References"] = synopsis_out["bibliography"]
                report_dict["PMID"] = "\n".join(synopsis_out["pmids"])

                # save synopsis
                print(f"{g_primary_name} synopsis finished")
                with open(project_dir / CONFIG.SYNOPSES_SUBDIR / f"{g_primary_name}_synopsis.txt", "w") as file:
                    file.write(synopsis_text_integrated)
            else:
                report_dict["Note"] = "Article summaries do not support the generation of synopsis."

            # regular output
            paper_summaries_out = []
            for i, paper in enumerate(papers_to_review):
                pmid = paper["pmid"]
                citation = paper["citation"]
                paper_summaries_out.append(
                    {"Gene": g_primary_name, "Summary": verified_article_summaries[i]["summary"],
                     "PMID": pmid, "Reference": citation, "Note": verified_article_summaries[i]["note"]})

            # save article summaries
            pd.DataFrame(paper_summaries_out).to_csv(
                project_dir / CONFIG.ARTICLE_SUMMARIES_SUBDIR / f"{g_primary_name}_paper_summaries.csv", index=False)

            # generate paper-level HTML reports
            print(
                f"Generating paper-level HTML reports for {g_primary_name}...")
            for i, paper in enumerate(papers_to_review):
                pmid = paper["pmid"]
                citation = paper["citation"]
                article_summary = verified_article_summaries[i]["summary"]
                note = verified_article_summaries[i]["note"]
                passage_df = passage_df_list[i]

                # Only generate HTML if we have a valid summary
                if article_summary:
                    try:
                        html_path = project_dir / "html" / \
                            f"{g_primary_name}_PMID{pmid}.html"
                        generate_paper_html_report(
                            gene=g_primary_name,
                            pmid=pmid,
                            reference=citation,
                            article_summary=article_summary,
                            passage_df=passage_df,
                            output_path=html_path,
                            note=note
                        )
                        # print(f"  Generated HTML: {html_path.name}")
                    except Exception as e:
                        logger.error(
                            f"Failed to generate HTML for {g_primary_name} PMID {pmid}: {e}")

            # append to report and usage files using helper functions
            await write_report_entry(project_dir, report_dict, out_report_lock, "discover")
            await write_usage_entry(project_dir, tracker, g_primary_name, out_usage_lock)

            # Check if report has an error note
            if report_dict.get("Note", "").startswith("An error"):
                async with error_genes_lock:
                    error_genes.append(g_primary_name)

            return report_dict

        results = await asyncio.gather(*(per_gene_discover(g, args, client_async, openai_semaphore, error_genes) for g in g_list), return_exceptions=True)

        # Collect all report_dicts from successful results (filter out exceptions and None values)
        all_report_dicts = []
        for result in results:
            if isinstance(result, dict):
                all_report_dicts.append(result)
            elif isinstance(result, Exception):
                logger.error(
                    f"Gene processing failed with exception: {result}")

        # Generate HTML report after all genes are processed
        try:
            html_path = generate_html_report(
                project_dir=project_dir,
                report_dicts=all_report_dicts,
                title=f"GeneKnow Discover Report - {args.name}",
                output_filename=CONFIG.REPORT_HTML_FILENAME,
                sort_by_gene=True
            )
            print(f"HTML report generated: {html_path}")
        except Exception as e:
            print(f"Warning: Failed to generate HTML report: {e}")

        # Write error genes to file
        if error_genes:
            error_genes_path = project_dir / "error_genes.txt"
            with open(error_genes_path, "w") as file:
                file.write("\n".join(error_genes))
            print(f"Error genes written to: {error_genes_path}")

        return 0

    def run_inspect_mode(args: argparse.Namespace):
        asyncio.run(async_inspect(args))

    async def async_inspect(args: argparse.Namespace):
        # args = argparse.Namespace(gene_list=Path("/project/zanglab_project/hz9fq/RAG_project/input/test.txt"), constraint=[
        #     "astrocyte", "astrocytic"], output=Path("/sfs/gpfs/tardis/project/zanglab_project/hz9fq/RAG_project/output/test/"), species="human", auto_alias=False, suffix_allowed=True, pmid="41271638", pmcid=None)
        print("inspect mode:", args)

        # Validate project name
        if not validate_project_name(args.name):
            print(
                "Error: Project name must contain only alphanumeric characters, hyphens, and underscores.")
            return 1

        # Create project subdirectory
        project_dir = args.outdir / args.name

        g_list_path = args.gene_list
        ct_all_names = args.constraint
        g_species = args.species
        max_passages_to_review = args.max_passages
        auto_gene_alias = args.auto_alias
        celltype_suffix_allowed = args.suffix_allowed
        target_pmid = args.pmid
        target_pmcid = args.pmcid

        if target_pmid is None and target_pmcid is None:
            print(
                "At least one of PMID and PMCID must be provided.\nHint: --pmid <PMID> or --pmcid <PMCID>")
            return 1

        # optional parameters
        model_used = CONFIG.DEFAULT_MODEL

        # Initialize output files and directories
        await initialize_output_files(project_dir, "inspect")

        # read in gene list
        g_list = read_in_gene_list(g_list_path)

        # Load API key from environment variable
        client_async = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"))
        openai_semaphore = asyncio.Semaphore(N_OPENAI_SEMAPHORE)

        # Initialize error genes tracking
        error_genes = []

        # first-step retrieval: retrieve target paper
        # test PMID: 41271638 PMCID: PMC12639169
        if target_pmid is not None:
            meta_return = await get_metadata_from_europepmc(europepmc_lock=europepmc_lock, pmid=target_pmid)
            if len(meta_return) == 0:
                print("Requesting paper metadata failed, please provide valid PMID.")
                return 1
            if "pmcid" not in meta_return[0] or meta_return[0]["pmcid"] == "":
                print("Requested PMID does not have full text on PMC.")
                return 1
            target_pmcid = meta_return[0]["pmcid"]
        elif target_pmcid is not None:
            meta_return = await get_metadata_from_europepmc(europepmc_lock=europepmc_lock, pmcid=target_pmcid)
            if len(meta_return) == 0:
                print("Requesting paper metadata failed, please provide valid PMCID.")
                return 1
            target_pmid = meta_return[0]["pmid"]

        # read full text
        full_text_return = await get_fulltext_from_europepmc(target_pmcid, europepmc_lock)
        if full_text_return["note"] != "":
            print(full_text_return["note"])
            return 1
        xml_text = full_text_return["xml_text"]

        # build citation
        try:
            citation = format_apa_from_europepmc(meta_return)
        except Exception:
            citation = f"PMID: {target_pmid}"

        async def per_gene_inspect(g_primary_name, args, client, semaphore, error_genes):
            report_dict = {"Gene": g_primary_name, "Summary": "",
                           "PMID": target_pmid, "Reference": citation, "Note": ""}
            tracker = GPTUsageTracker()

            # Prepare gene context (aliases and prompt parameters)
            gene_context = await prepare_gene_context(
                g_primary_name, g_species, auto_gene_alias,
                ct_all_names, ncbi_lock, client
            )
            g_secondary_names = gene_context["secondary_names"]
            prompt_paramters = gene_context["prompt_parameters"]

            passage_df = get_evidence_passages(
                xml_full_text=xml_text,
                gene_names=[g_primary_name] + g_secondary_names,
                celltype_names=ct_all_names,
                top_n_keep=max_passages_to_review,
                celltype_suffix_allowed=celltype_suffix_allowed
            )

            if passage_df is None or len(passage_df) == 0:
                await early_cancel(project_dir, g_primary_name, "No relevant passages.",
                                   report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                                   error_genes)
                return None

            print(
                f"[PMID {target_pmid}] Generating passage summaries for {g_primary_name}...")
            passage_summary = await asyncio.gather(*(summarize_passage(psg, tracker, prompt_paramters, tracker_lock, semaphore, model=model_used) for psg in passage_df["text"]), return_exceptions=True)
            passage_df["summary"] = passage_summary

            passage_df.to_csv(project_dir / CONFIG.EVIDENCE_PASSAGES_SUBDIR /
                              f"{g_primary_name}_PMID{target_pmid}_evidence_passages.csv", index=False)

            valid_indices = passage_df[passage_df["summary"]
                                       != CONFIG.NO_FUNCTION_MARKER].index
            if len(valid_indices) == 0:
                await early_cancel(project_dir, g_primary_name,
                                   "No function was revealed by this paper.",
                                   report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                                   error_genes)
                return None

            print(
                f"[PMID {target_pmid}] Generating the article summary for {g_primary_name}...")
            try:
                article_summary = await summarize_article(
                    passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, tracker_lock, semaphore, model=model_used)
            except Exception:
                await early_cancel(project_dir, g_primary_name,
                                   "An error occurred while generating the summary.",
                                   report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                                   error_genes)
                return None

            if article_summary == "" or article_summary == CONFIG.NO_FUNCTION_MARKER:
                await early_cancel(project_dir, g_primary_name,
                                   "No function was revealed by this paper.",
                                   report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                                   error_genes)
                return None

            print(
                f"[PMID {target_pmid}] Verifying the article summary for {g_primary_name}...")
            try:
                veri_summary = await verify_article_summary(
                    article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, tracker_lock, semaphore, model=model_used)
            except Exception:
                await early_cancel(project_dir, g_primary_name,
                                   "An error occurred while verifying the summary.",
                                   report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                                   error_genes)
                return None

            if veri_summary == "" or veri_summary == CONFIG.NO_FUNCTION_MARKER:
                await early_cancel(project_dir, g_primary_name,
                                   "No function was revealed by this paper.",
                                   report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                                   error_genes)
                return None

            report_dict["Summary"] = veri_summary
            # Use helper functions for output
            await write_report_entry(project_dir, report_dict, out_report_lock, "inspect")
            await write_usage_entry(project_dir, tracker, g_primary_name, out_usage_lock)

            # Check if report has an error note (only for genes that weren't early cancelled)
            if report_dict.get("Note", "").startswith("An error"):
                async with error_genes_lock:
                    error_genes.append(g_primary_name)

            return None

        await asyncio.gather(*(per_gene_inspect(g, args, client_async, openai_semaphore, error_genes) for g in g_list), return_exceptions=True)

        # Write error genes to file
        if error_genes:
            error_genes_path = project_dir / "error_genes.txt"
            with open(error_genes_path, "w") as file:
                file.write("\n".join(error_genes))
            print(f"Error genes written to: {error_genes_path}")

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
            "-o", "--outdir",
            type=Path, help='The directory to save output files'
        )
        p_discover.add_argument(
            "-n", "--name",
            type=str,
            required=True,
            help='Project name (alphanumeric, hyphens, underscores only). Output will be saved to outdir/name/'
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
            default=CONFIG.DEFAULT_MAX_PAPERS,
            help='Max number of papers to review'
        )
        p_discover.add_argument(
            "--max-passages",
            type=int,
            default=CONFIG.DEFAULT_MAX_PASSAGES,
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
            "-o", "--outdir",
            type=Path, help='The directory to save output files'
        )
        p_inspect.add_argument(
            "-n", "--name",
            type=str,
            required=True,
            help='Project name (alphanumeric, hyphens, underscores only). Output will be saved to outdir/name/'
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
            default=CONFIG.DEFAULT_MAX_PASSAGES,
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
