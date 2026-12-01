"""Search/retrieval-only prerun pipelines."""

import asyncio
from pathlib import Path

import pandas as pd

from geneknow.core.config import CONFIG
from geneknow.core.logging import (
    configure_logging, get_logger, log_exception, register_query, set_query_id,
)
from geneknow.processing.retrieval import (
    download_paper_xml, get_evidence_passages_from_source,
    prepare_local_fulltext_index, retrieve_passages_from_papers,
)
from geneknow.processing.text import generate_query
from geneknow.services.gene_lookup import get_gene_aliases
from geneknow.utils.helpers import (
    TargetPaperError, get_target_paper, merge_gene_aliases, resolve_gene_source,
    resolve_fulltext_save_dir, validate_project_name,
)

logger = get_logger(__name__)

PRERUN_COLUMNS = [
    "Mode", "QueryID", "Gene", "Query", "SearchStatus", "SearchHits",
    "PapersWithPMCID", "PMID", "PMCID", "Title", "RetrievalStatus",
    "FullTextSource", "SavedXML", "FullTextNote", "Passages", "Note",
]


def _row(mode, qid, gene, query="", search_status="", search_hits="",
         papers_with_pmcid="", paper=None, retrieval_status="",
         source="", saved_xml="", full_text_note="", passages=0, note=""):
    """Build one prerun report row."""
    paper = paper or {}
    return {
        "Mode": mode,
        "QueryID": qid,
        "Gene": gene,
        "Query": query,
        "SearchStatus": search_status,
        "SearchHits": search_hits,
        "PapersWithPMCID": papers_with_pmcid,
        "PMID": paper.get("pmid", ""),
        "PMCID": paper.get("pmcid", ""),
        "Title": paper.get("title", ""),
        "RetrievalStatus": retrieval_status,
        "FullTextSource": source,
        "SavedXML": saved_xml,
        "FullTextNote": full_text_note,
        "Passages": passages,
        "Note": note,
    }


def _write_report(project_dir: Path, rows: list) -> None:
    """Write the combined prerun report."""
    project_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=PRERUN_COLUMNS).to_csv(
        project_dir / CONFIG.PRERUN_REPORT_FILENAME,
        index=False,
        encoding="utf-8",
    )


def _format_attempts(attempts: list) -> str:
    return "; ".join(
        f"{item['source']}: {item['note']}"
        for item in attempts if item.get("note"))


def _prepare(args):
    """Validate the project and load shared prerun inputs."""
    if not validate_project_name(args.name):
        logger.error(
            "Project name must contain only alphanumeric characters, "
            "hyphens, and underscores.")
        return None

    project_dir = args.outdir / args.name
    configure_logging(project_dir / CONFIG.LOG_FILENAME)
    try:
        local_index = prepare_local_fulltext_index(
            getattr(args, "local_fulltext_dir", None))
    except OSError as exc:
        logger.error("%s", exc)
        return None

    g_list = resolve_gene_source(args)
    save_dir = resolve_fulltext_save_dir(args, project_dir)

    logger.info(
        "prerun %s project=%s genes=%d",
        getattr(args, "command", ""), args.name, len(g_list))
    logger.info("log file: %s", project_dir / CONFIG.LOG_FILENAME)
    if save_dir is not None:
        logger.info("prerun: XML downloads saved to %s", save_dir)
    else:
        logger.info("prerun: XML saving disabled (use --save-xml to enable)")
    return project_dir, local_index, g_list, save_dir


async def _aliases(gene_spec, args, ncbi_lock) -> list:
    primary = gene_spec.primary
    ncbi_aliases = []
    if getattr(args, "auto_alias", False):
        ncbi_aliases = await get_gene_aliases(
            ncbi_lock, primary, args.species, args.max_aliases)
        if ncbi_aliases == [""]:
            ncbi_aliases = []
    return merge_gene_aliases(primary, gene_spec.aliases, ncbi_aliases)


async def _prerun_gene_discover(qid, gene_spec, args, search_fun, locks,
                                local_index, save_dir):
    """Collect search and retrieval rows for one discover gene."""
    gene = gene_spec.primary
    set_query_id(qid)
    register_query(qid, gene)
    logger.info("%s", gene)

    secondary = await _aliases(gene_spec, args, locks["ncbi_lock"])
    query = generate_query(gene, secondary, args.context)
    register_query(qid, gene, query)
    logger.info("query: %s", query)

    try:
        papers = await search_fun(
            query=query,
            pubmed_lock=locks["pubmed_lock"],
            europepmc_lock=locks["europepmc_lock"],
            scopus_lock=locks["scopus_lock"],
            max_results=args.search_limit,
            sort="cited" if args.sort_cited else "relevance",
        )
    except Exception as exc:
        logger.exception("search: failed")
        return [_row("discover", qid, gene, query, "failed", 0, 0,
                     note=f"search failed: {exc}")]

    papers = papers or []
    with_pmcid = [paper for paper in papers if paper.get("pmcid")]
    search_fields = {
        "search_status": "ok" if papers else "no_results",
        "search_hits": len(papers),
        "papers_with_pmcid": len(with_pmcid),
    }
    rows = [
        _row("discover", qid, gene, query, paper=paper,
             retrieval_status="no_pmcid", **search_fields)
        for paper in papers if not paper.get("pmcid")
    ]
    if not papers:
        return [_row("discover", qid, gene, query, **search_fields,
                     note="no search results")]

    attempt_log = []
    await retrieve_passages_from_papers(
        with_pmcid, args.max_papers, args.max_passages,
        [gene] + secondary, args.context,
        locks["pmc_lock"], locks["europepmc_lock"], args.suffix_allowed,
        local_index=local_index, attempt_log=attempt_log,
        save_dir=save_dir)
    attempts_by_pmid = {str(item["pmid"]): item for item in attempt_log}

    for paper in with_pmcid:
        attempt = attempts_by_pmid.get(str(paper["pmid"]))
        if attempt is None:
            rows.append(_row(
                "discover", qid, gene, query, paper=paper,
                retrieval_status="not_attempted",
                note="max-papers reached", **search_fields))
            continue
        rows.append(_row(
            "discover", qid, gene, query, paper=paper,
            retrieval_status=attempt["status"],
            source=attempt["source"], saved_xml=attempt.get("saved_path", ""),
            full_text_note=attempt["note"],
            passages=attempt["passages"], **search_fields))
    return rows


async def async_prerun_discover(args, locks_dict, search_dispatch):
    """Run discover search/retrieval without LLM work."""
    prepared = _prepare(args)
    if prepared is None:
        return 1
    project_dir, local_index, g_list, save_dir = prepared
    search_fun = search_dispatch[args.search_engine]

    results = await asyncio.gather(*(
        _prerun_gene_discover(
            qid, spec, args, search_fun, locks_dict, local_index, save_dir)
        for qid, spec in enumerate(g_list, start=1)
    ), return_exceptions=True)

    rows = []
    for (qid, spec), result in zip(enumerate(g_list, start=1), results):
        if isinstance(result, Exception):
            set_query_id(qid)
            log_exception(logger, f"prerun failed: {spec.primary}", result)
            rows.append(_row(
                "discover", qid, spec.primary, search_status="failed",
                note=f"prerun failed: {result}"))
        else:
            rows.extend(result)
    set_query_id(0)

    try:
        _write_report(project_dir, rows)
    except Exception:
        logger.exception("prerun: failed to write report")
        return 1
    logger.info("prerun: report written to %s",
                project_dir / CONFIG.PRERUN_REPORT_FILENAME)
    return 0


async def _prerun_gene_inspect(qid, gene_spec, args, full_text, target_pmid,
                               target_pmcid, title, locks):
    """Collect retrieval rows for one inspect gene."""
    gene = gene_spec.primary
    set_query_id(qid)
    register_query(qid, gene)
    logger.info("%s", gene)

    secondary = await _aliases(gene_spec, args, locks["ncbi_lock"])
    paper = {"pmid": target_pmid, "pmcid": target_pmcid, "title": title}
    fields = {
        "search_status": "not_applicable",
        "search_hits": 1,
        "papers_with_pmcid": 1 if target_pmcid else 0,
        "paper": paper,
    }
    if full_text["note"] != "":
        return [_row(
            "inspect", qid, gene, retrieval_status="full_text_failed",
            saved_xml=full_text.get("saved_path", ""),
            full_text_note=_format_attempts(full_text.get("attempts", [])),
            **fields)]

    try:
        passage_df = get_evidence_passages_from_source(
            full_text,
            gene_names=[gene] + secondary,
            celltype_names=args.context,
            top_n_keep=args.max_passages,
            celltype_suffix_allowed=args.suffix_allowed,
        )
    except Exception as exc:
        log_exception(
            logger, f"retrieve: extraction failed for {gene}", exc)
        return [_row(
            "inspect", qid, gene, retrieval_status="extraction_failed",
            source=full_text.get("source", ""),
            saved_xml=full_text.get("saved_path", ""),
            note=str(exc), **fields)]

    if passage_df is None:
        status, passages = "no_paragraphs", 0
    elif len(passage_df) == 0:
        status, passages = "no_relevant_passages", 0
    else:
        status, passages = "ok", len(passage_df)
    return [_row(
        "inspect", qid, gene, retrieval_status=status,
        source=full_text.get("source", ""),
        saved_xml=full_text.get("saved_path", ""),
        passages=passages, **fields)]


async def async_prerun_inspect(args, locks_dict):
    """Run inspect retrieval without LLM work."""
    prepared = _prepare(args)
    if prepared is None:
        return 1
    project_dir, local_index, g_list, save_dir = prepared

    try:
        metadata = await get_target_paper(args, locks_dict["europepmc_lock"])
    except TargetPaperError as exc:
        logger.error("%s", exc)
        paper = {
            "pmid": getattr(args, "pmid", "") or "",
            "pmcid": getattr(args, "pmcid", "") or "",
        }
        rows = [
            _row("inspect", qid, spec.primary, search_status="not_applicable",
                 paper=paper, retrieval_status="paper_resolution_failed",
                 note=str(exc))
            for qid, spec in enumerate(g_list, start=1)
        ]
        try:
            _write_report(project_dir, rows)
        except Exception:
            logger.exception("prerun: failed to write report")
            return 1
        return 0

    target = metadata[0]
    target_pmid = target.get("pmid", "")
    target_pmcid = target.get("pmcid", "")
    title = target.get("title", "")
    logger.info("target: PMID %s PMCID %s", target_pmid, target_pmcid)

    full_text = await download_paper_xml(
        target_pmcid, locks_dict["pmc_lock"], locks_dict["europepmc_lock"],
        local_index=local_index, save_dir=save_dir)

    results = await asyncio.gather(*(
        _prerun_gene_inspect(
            qid, spec, args, full_text, target_pmid, target_pmcid, title,
            locks_dict)
        for qid, spec in enumerate(g_list, start=1)
    ), return_exceptions=True)

    rows = []
    for (qid, spec), result in zip(enumerate(g_list, start=1), results):
        if isinstance(result, Exception):
            set_query_id(qid)
            log_exception(logger, f"prerun failed: {spec.primary}", result)
            rows.append(_row(
                "inspect", qid, spec.primary, search_status="not_applicable",
                retrieval_status="extraction_failed",
                note=f"prerun failed: {result}"))
        else:
            rows.extend(result)
    set_query_id(0)

    try:
        _write_report(project_dir, rows)
    except Exception:
        logger.exception("prerun: failed to write report")
        return 1
    logger.info("prerun: report written to %s",
                project_dir / CONFIG.PRERUN_REPORT_FILENAME)
    return 0
