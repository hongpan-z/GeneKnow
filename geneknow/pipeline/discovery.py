"""Discovery mode pipeline for geneknow."""

import asyncio
import logging
from pathlib import Path
import pandas as pd
from openai import AsyncOpenAI
import os

from geneknow.core.config import CONFIG
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.llm.prompts import (summarize_passage, summarize_article, verify_article_summary,
                                  generate_synopsis, generate_brief_from_summary, generate_synopsis_from_briefs)
from geneknow.api.europepmc import format_apa_from_europepmc
from geneknow.processing.retrieval import retrieve_passages_from_papers
from geneknow.processing.html import generate_html_report, generate_paper_html_report
from geneknow.processing.text import generate_query, format_synopsis
from geneknow.utils.helpers import (
    validate_project_name, initialize_output_files, resolve_gene_source,
    write_report_entry, write_usage_entry, early_cancel, prepare_gene_context,
    write_text_utf8
)

logger = logging.getLogger(__name__)


def _format_paper_citation(paper: dict) -> str:
    """Assemble a reference from metadata retained during search."""
    metadata = paper.get("europepmc_metadata")
    if metadata:
        try:
            return format_apa_from_europepmc(metadata)
        except Exception as exc:
            logger.warning(
                f"Failed to format reference for PMID {paper.get('pmid')} "
                f"(PMCID {paper.get('pmcid')}): {exc}")
    else:
        logger.warning(
            f"No Europe PMC metadata retained for PMID {paper.get('pmid')} "
            f"(PMCID {paper.get('pmcid')}).")
    return f"PMID: {paper['pmid']}"


async def async_discover(args, locks_dict, search_dispatch):
    """Run discovery mode asynchronously.

    Args:
        args: Parsed command line arguments
        locks_dict: Dictionary of async locks
        search_dispatch: Dictionary mapping search engine names to functions
    """
    # Set global locks from dict
    global out_report_lock, out_usage_lock, pubmed_lock, europepmc_lock, scopus_lock, ncbi_lock, tracker_lock, error_genes_lock
    out_report_lock = locks_dict['out_report_lock']
    out_usage_lock = locks_dict['out_usage_lock']
    pubmed_lock = locks_dict['pubmed_lock']
    pmc_lock = locks_dict['pmc_lock']
    europepmc_lock = locks_dict['europepmc_lock']
    scopus_lock = locks_dict['scopus_lock']
    ncbi_lock = locks_dict['ncbi_lock']
    tracker_lock = locks_dict['tracker_lock']
    error_genes_lock = locks_dict['error_genes_lock']

    print("discover mode:", args)

    # Validate project name
    if not validate_project_name(args.name):
        logger.error(
            "Project name must contain only alphanumeric characters, hyphens, and underscores.")
        return 1

    # Create project subdirectory
    project_dir = args.outdir / args.name

    search_fun = search_dispatch[args.search_engine]

    # read in gene list
    g_list = resolve_gene_source(args)

    # optional parameters
    model_used = getattr(args, "model", None) or CONFIG.DEFAULT_MODEL

    # Initialize output files and directories
    await initialize_output_files(project_dir, "discover")

    # Initialize error genes tracking
    error_genes = []

    # Load API key from environment variable
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY environment variable is not set.")
        return 1

    base_url = getattr(args, "base_url", None) or CONFIG.OPENAI_BASE_URL
    client_async = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=CONFIG.REQUEST_TIMEOUT,
        max_retries=CONFIG.MAX_RETRIES,
    )
    # at most N LLM calls will be executed at the same time
    openai_semaphore = asyncio.Semaphore(CONFIG.OPENAI_SEMAPHORE_LIMIT)

    async def per_gene_discover(g_primary_name, args, client, semaphore, error_genes, citations_map):
        ct_all_names = args.context

        # initiate variables
        tracker = GPTUsageTracker()  # initiate token usage tracker
        # Use standardized CSV headers (Summary instead of Synopsis, PMID field added)
        report_dict = {"Gene": g_primary_name, "Summary": "",
                       "PMID": "", "References": "", "Note": ""}

        # Prepare gene context (aliases and prompt parameters)
        gene_context = await prepare_gene_context(
            g_primary_name, args.species, args.auto_alias,
            ct_all_names, ncbi_lock, client, args.max_aliases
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
                query=query_string, pubmed_lock=pubmed_lock, europepmc_lock=europepmc_lock, scopus_lock=scopus_lock, max_results=args.search_limit, sort="cited" if args.sort_cited else "relevance")
        except Exception as e:
            return await early_cancel(project_dir, g_primary_name,
                                      "An error occurred while searching for papers.",
                                      report_dict, tracker, out_report_lock, out_usage_lock, "discover",
                                      error_genes, error_genes_lock)

        # Only keep papers with PMCID
        pubmed_res = [
            paper_dict for paper_dict in pubmed_res if paper_dict['pmcid'] != '']

        if len(pubmed_res) == 0:
            return await early_cancel(project_dir, g_primary_name,
                                      "No relevant papers with PMCID were found or available.",
                                      report_dict, tracker, out_report_lock, out_usage_lock, "discover",
                                      error_genes, error_genes_lock)

        # second-step retreive: retrieve evidence passages
        out_dict = await retrieve_passages_from_papers(pubmed_res, args.max_papers, args.max_passages, [
            g_primary_name] + g_secondary_names, ct_all_names, pmc_lock, europepmc_lock, args.suffix_allowed)
        papers_to_review = out_dict["papers_to_review"]
        passage_df_list = out_dict["passage_df_list"]

        # review a paper, return a verified summary
        async def review_the_paper(paper: dict, passage_df: pd.core.frame.DataFrame, args, semaphore):
            if len(passage_df) == 0:
                return {"pmid": paper["pmid"], "summary": "", "note": "No relevant passage was found in this paper."}

            # summarize evidence passages
            print(
                f"[PMID {paper['pmid']}] Generating passage summaries...")
            passage_summaries = await asyncio.gather(*(summarize_passage(psg, tracker, prompt_paramters, tracker_lock, openai_semaphore, model=model_used) for psg in passage_df["text"]), return_exceptions=True)

            passage_df["summary"] = passage_summaries

            # output evidence passages and passage summaries
            passage_df.to_csv(project_dir / CONFIG.EVIDENCE_PASSAGES_SUBDIR /
                              f"{g_primary_name}_PMID{paper['pmid']}_evidence_passages.csv", index=False)

            # skip if none of the passages revealed function
            valid_indices = passage_df[passage_df["summary"]
                                       != CONFIG.NO_FUNCTION_MARKER].index
            if len(valid_indices) == 0:
                return {"pmid": paper["pmid"], "summary": "", "note": "No function was revealed by this paper."}

            # generate article summary
            print(
                f"[PMID {paper['pmid']}] Generating the article summary...")
            try:
                article_summary = await summarize_article(
                    passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, tracker_lock, openai_semaphore, model=model_used)
            except Exception as e:
                return {"pmid": paper["pmid"], "summary": "", "note": "An error occurred while generating the summary."}

            # verify article summaries
            print(
                f"[PMID {paper['pmid']}] Verifying the article summary...")
            try:
                veri_summary, final_claims, revision_list = await verify_article_summary(
                    article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, tracker_lock, openai_semaphore, model=model_used)
            except Exception as e:
                return {"pmid": paper["pmid"], "summary": "", "brief": "", "note": "An error occurred while verifying the summary."}

            # generate brief from verified summary
            print(f"[PMID {paper['pmid']}] Generating brief...")
            try:
                brief_obj = await generate_brief_from_summary(
                    veri_summary, prompt_paramters, tracker, tracker_lock, openai_semaphore, model=model_used)
            except Exception as e:
                brief_obj = {}

            return {"pmid": paper["pmid"], "summary": veri_summary, "brief": brief_obj, "note": "", "unrevised_summary": article_summary, "revision_list": revision_list}

        # verified_article_summaries has the same length as papers_to_review
        verified_article_summaries = await asyncio.gather(*(review_the_paper(papers_to_review[i], passage_df_list[i], args, openai_semaphore) for i in range(len(papers_to_review))), return_exceptions=True)

        # Check if any paper had an error note
        if any(d.get("note", "").startswith("An error") for d in verified_article_summaries if isinstance(d, dict)):
            async with error_genes_lock:
                error_genes.append(g_primary_name)

        # construct citations from metadata retained during search
        for paper in papers_to_review:
            paper["citation"] = _format_paper_citation(paper)

        # Compose synopsis
        # skip if all the article summaries are blank
        if all(d["summary"] == "" for d in verified_article_summaries):
            return await early_cancel(project_dir, g_primary_name,
                                      "No verified evidence for synopsis generation.",
                                      report_dict, tracker, out_report_lock, out_usage_lock, "discover",
                                      error_genes, error_genes_lock)

        # Extract briefs for synopsis generation (use pre-assigned internal IDs from papers_to_review)
        structured_briefs = []
        for i, summary_dict in enumerate(verified_article_summaries):
            if isinstance(summary_dict, dict) and summary_dict.get("brief"):
                brief_obj = summary_dict["brief"]
                # Handle both old string format and new dict format
                if isinstance(brief_obj, dict) and brief_obj.get("brief"):
                    structured_briefs.append({
                        "id": str(papers_to_review[i]["id"]),
                        "type": brief_obj.get("type", "factual"),
                        "brief": brief_obj["brief"]
                    })
                elif isinstance(brief_obj, str) and brief_obj:
                    # Backward compatibility: old string format
                    structured_briefs.append({
                        "id": str(papers_to_review[i]["id"]),
                        "type": "factual",
                        "brief": brief_obj
                    })

        # Generate synopsis from briefs
        print("Generating synopsis from briefs...")
        synopsis = await generate_synopsis_from_briefs(
            structured_briefs, prompt_paramters, tracker, tracker_lock, semaphore, model=model_used)

        if len(synopsis) > 0:
            synopsis_out = format_synopsis(synopsis, papers_to_review)

            synopsis_text_integrated = synopsis_out["synopsis"] + \
                "\n\n" + synopsis_out['bibliography']

            report_dict["Summary"] = synopsis_out["synopsis"]
            report_dict["References"] = synopsis_out["bibliography"]
            report_dict["PMID"] = "\n".join(synopsis_out["pmids"])

            # save synopsis
            print(f"{g_primary_name} synopsis finished")
            synopsis_path = project_dir / CONFIG.SYNOPSES_SUBDIR / f"{g_primary_name}_synopsis.txt"
            try:
                write_text_utf8(synopsis_path, synopsis_text_integrated)
            except (OSError, UnicodeError) as e:
                logger.error(
                    f"Failed to write synopsis for {g_primary_name}: {e}")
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

        # save unrevised summaries and revisions to intermediate folder
        intermediate_dir = project_dir / CONFIG.ARTICLE_SUMMARIES_SUBDIR / CONFIG.INTERMEDIATE_SUBDIR
        os.makedirs(intermediate_dir, exist_ok=True)
        for i, paper in enumerate(papers_to_review):
            s = verified_article_summaries[i]
            if isinstance(s, dict) and s.get("unrevised_summary"):
                write_text_utf8(
                    intermediate_dir / f"{g_primary_name}_PMID{paper['pmid']}_unrevised_summary.txt",
                    s["unrevised_summary"])
                if s.get("revision_list"):
                    pd.DataFrame(s["revision_list"]).to_csv(
                        intermediate_dir / f"{g_primary_name}_PMID{paper['pmid']}_revisions.csv", index=False)

        # Accumulate citation counts for main report
        for paper in papers_to_review:
            if paper.get("num_citations"):
                citations_map[str(paper["pmid"])] = str(paper["num_citations"])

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
                        note=note,
                        num_citations=paper.get("num_citations", "")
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

    # Initialize citation counts map for HTML reports
    citations_map = {}

    results = await asyncio.gather(*(per_gene_discover(g, args, client_async, openai_semaphore, error_genes, citations_map) for g in g_list), return_exceptions=True)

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
            sort_by_gene=True,
            citations_map=citations_map
        )
        print(f"HTML report generated: {html_path}")
    except Exception as e:
        print(f"Warning: Failed to generate HTML report: {e}")

    # Write error genes to file
    if error_genes:
        error_genes_path = project_dir / "error_genes.txt"
        with open(error_genes_path, "w", encoding="utf-8") as file:
            file.write("\n".join(error_genes))
        print(f"Error genes written to: {error_genes_path}")

    return 0
