"""Inspection mode pipeline for geneknow."""

import asyncio
from pathlib import Path
import os
import pandas as pd
from openai import AsyncOpenAI

from geneknow.core.config import CONFIG
from geneknow.core.logging import (
    configure_logging, get_logger, log_exception, register_query, set_query_id
)
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.llm.prompts import summarize_passage, summarize_article, verify_article_summary
from geneknow.api.europepmc import format_apa_from_europepmc
from geneknow.processing.retrieval import (
    download_paper_xml, get_evidence_passages_from_source,
    prepare_local_fulltext_index,
)
from geneknow.utils.helpers import (
    TargetPaperError, validate_project_name, initialize_output_files,
    resolve_gene_source, resolve_fulltext_save_dir, get_target_paper,
    write_report_entry, write_usage_entry, early_cancel, prepare_gene_context,
    write_text_utf8
)

logger = get_logger(__name__)


async def async_inspect(args, locks_dict):
    """Run inspection mode asynchronously.

    Args:
        args: Parsed command line arguments
        locks_dict: Dictionary of async locks
    """
    # Set global locks from dict
    global out_report_lock, out_usage_lock, europepmc_lock, ncbi_lock, tracker_lock, error_genes_lock
    out_report_lock = locks_dict['out_report_lock']
    out_usage_lock = locks_dict['out_usage_lock']
    pmc_lock = locks_dict['pmc_lock']
    europepmc_lock = locks_dict['europepmc_lock']
    ncbi_lock = locks_dict['ncbi_lock']
    tracker_lock = locks_dict['tracker_lock']
    error_genes_lock = locks_dict['error_genes_lock']

    # Validate project name
    if not validate_project_name(args.name):
        logger.error(
            "Project name must contain only alphanumeric characters, hyphens, and underscores.")
        return 1

    # Create project subdirectory
    project_dir = args.outdir / args.name
    configure_logging(project_dir / CONFIG.LOG_FILENAME)

    try:
        local_index = prepare_local_fulltext_index(
            getattr(args, "local_fulltext_dir", None))
    except OSError as exc:
        logger.error("%s", exc)
        return 1

    save_dir = resolve_fulltext_save_dir(args, project_dir)
    if save_dir is not None:
        logger.info("retrieve: XML downloads saved to %s", save_dir)

    ct_all_names = args.context

    # optional parameters
    model_used = getattr(args, "model", None) or CONFIG.DEFAULT_MODEL

    # Initialize output files and directories
    await initialize_output_files(project_dir, "inspect")

    # read in gene list
    g_list = resolve_gene_source(args)

    logger.info(
        "inspect project=%s genes=%d model=%s",
        args.name, len(g_list), model_used)
    logger.info("log file: %s", project_dir / CONFIG.LOG_FILENAME)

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
    openai_semaphore = asyncio.Semaphore(CONFIG.OPENAI_SEMAPHORE_LIMIT)

    # Initialize error genes tracking
    error_genes = []

    # first-step retrieval: retrieve target paper
    # test PMID: 41271638 PMCID: PMC12639169
    try:
        paper_metadata = await get_target_paper(args, europepmc_lock)
    except TargetPaperError as exc:
        logger.error("%s", exc)
        return 1
    target_pmid = paper_metadata[0]["pmid"]
    target_pmcid = paper_metadata[0]["pmcid"]
    logger.info(
        "target: PMID %s PMCID %s", target_pmid, target_pmcid)

    # read full text
    full_text_return = await download_paper_xml(
        target_pmcid, pmc_lock, europepmc_lock, local_index=local_index,
        save_dir=save_dir)
    if full_text_return["note"] != "":
        return 1

    # build citation
    try:
        citation = format_apa_from_europepmc(paper_metadata)
    except Exception:
        logger.exception("target: citation formatting failed")
        citation = f"PMID: {target_pmid}"

    async def per_gene_inspect(qid, gene_spec, args, client, semaphore, error_genes):
        g_primary_name = gene_spec.primary
        set_query_id(qid)
        register_query(qid, g_primary_name)
        logger.info("%s", g_primary_name)

        report_dict = {"QueryID": qid, "Gene": g_primary_name, "Summary": "",
                       "PMID": target_pmid, "Reference": citation, "Note": ""}
        tracker = GPTUsageTracker()

        # Prepare gene context (aliases and prompt parameters)
        gene_context = await prepare_gene_context(
            g_primary_name, args.species, args.auto_alias,
            ct_all_names, ncbi_lock, client, args.max_aliases,
            extra_aliases=gene_spec.aliases
        )
        g_secondary_names = gene_context["secondary_names"]
        prompt_paramters = gene_context["prompt_parameters"]

        passage_df = get_evidence_passages_from_source(
            full_text_return,
            gene_names=[g_primary_name] + g_secondary_names,
            celltype_names=ct_all_names,
            top_n_keep=args.max_passages,
            celltype_suffix_allowed=args.suffix_allowed
        )

        if passage_df is None or len(passage_df) == 0:
            await early_cancel(project_dir, g_primary_name, "No relevant passages.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        logger.info("passage-summary: PMID %s start", target_pmid)
        passage_summaries = await asyncio.gather(*(summarize_passage(psg, tracker, prompt_paramters, tracker_lock, semaphore, model=model_used) for psg in passage_df["text"]), return_exceptions=True)
        for i, item in enumerate(passage_summaries):
            if isinstance(item, Exception):
                log_exception(
                    logger,
                    f"passage-summary: PMID {target_pmid} passage {i + 1} failed",
                    item,
                )
                passage_summaries[i] = CONFIG.NO_FUNCTION_MARKER
        passage_df["summary"] = passage_summaries

        passage_df.to_csv(project_dir / CONFIG.EVIDENCE_PASSAGES_SUBDIR /
                          f"{g_primary_name}_PMID{target_pmid}_evidence_passages.csv", index=False)

        valid_indices = passage_df[passage_df["summary"]
                                   != CONFIG.NO_FUNCTION_MARKER].index
        if len(valid_indices) == 0:
            await early_cancel(project_dir, g_primary_name,
                               "No function was revealed by this paper.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        logger.info("article-summary: PMID %s start", target_pmid)
        try:
            article_summary = await summarize_article(
                passage_df.loc[valid_indices, "summary"], tracker, prompt_paramters, tracker_lock, semaphore, model=model_used)
        except Exception:
            logger.exception(
                "article-summary: PMID %s failed", target_pmid)
            await early_cancel(project_dir, g_primary_name,
                               "An error occurred while generating the summary.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock, is_error=True)
            return None

        if article_summary == "" or article_summary == CONFIG.NO_FUNCTION_MARKER:
            await early_cancel(project_dir, g_primary_name,
                               "No function was revealed by this paper.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        logger.info("verify: PMID %s start", target_pmid)
        try:
            veri_summary, final_claims, revision_list = await verify_article_summary(
                article_summary, passage_df.loc[valid_indices, "text"], tracker, prompt_paramters, tracker_lock, semaphore, model=model_used)
        except Exception:
            logger.exception("verify: PMID %s failed", target_pmid)
            await early_cancel(project_dir, g_primary_name,
                               "An error occurred while verifying the summary.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock, is_error=True)
            return None

        if veri_summary == "Verification Failed":
            logger.error(
                "verify: PMID %s returned no verified claims", target_pmid)

        if veri_summary == "" or veri_summary == CONFIG.NO_FUNCTION_MARKER:
            await early_cancel(project_dir, g_primary_name,
                               "No function was revealed by this paper.",
                               report_dict, tracker, out_report_lock, out_usage_lock, "inspect",
                               error_genes, error_genes_lock)
            return None

        # save unrevised summary and revisions to intermediate folder
        intermediate_dir = project_dir / CONFIG.INTERMEDIATE_SUBDIR
        os.makedirs(intermediate_dir, exist_ok=True)
        write_text_utf8(
            intermediate_dir / f"{g_primary_name}_PMID{target_pmid}_unrevised_summary.txt",
            article_summary)
        if revision_list:
            pd.DataFrame(revision_list).to_csv(
                intermediate_dir / f"{g_primary_name}_PMID{target_pmid}_revisions.csv", index=False)

        report_dict["Summary"] = veri_summary
        # Use helper functions for output
        await write_report_entry(project_dir, report_dict, out_report_lock, "inspect")
        await write_usage_entry(project_dir, tracker, g_primary_name, out_usage_lock)

        # Check if report has an error note (only for genes that weren't early cancelled)
        if report_dict.get("Note", "").startswith("An error"):
            async with error_genes_lock:
                error_genes.append(g_primary_name)

        return None

    results = await asyncio.gather(*(per_gene_inspect(qid, spec, args, client_async, openai_semaphore, error_genes) for qid, spec in enumerate(g_list, start=1)), return_exceptions=True)
    for (qid, spec), result in zip(enumerate(g_list, start=1), results):
        if isinstance(result, Exception):
            set_query_id(qid)
            log_exception(
                logger, f"gene processing failed: {spec.primary}", result)
    set_query_id(0)

    # Write error genes to file
    if error_genes:
        error_genes_path = project_dir / "error_genes.txt"
        with open(error_genes_path, "w", encoding="utf-8") as file:
            file.write("\n".join(error_genes))
        logger.info("errors: genes written to %s", error_genes_path)

    logger.info(
        "done: queries=%d errors=%d", len(g_list), len(error_genes))
    return 0
