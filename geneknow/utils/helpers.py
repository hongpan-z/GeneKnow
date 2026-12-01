"""Utility helper functions for geneknow CLI."""

import argparse
import asyncio
import logging
import re
from pathlib import Path
import os
import pandas as pd
import requests

from geneknow.core.config import CONFIG, CSV_HEADERS
from geneknow.processing.text import (
    GeneSpec, generate_prompt_insert, parse_gene_specs, read_in_gene_list,
)
from geneknow.api.europepmc import get_metadata_from_europepmc
from geneknow.services.gene_lookup import get_gene_aliases

# Setup logging
logger = logging.getLogger(__name__)


class TargetPaperError(RuntimeError):
    """Raised when an inspect target paper cannot be resolved."""

# Global locks (defined in cli.py, imported here for reference)
# These are passed as parameters to avoid circular imports


def write_text_utf8(path, text: str) -> None:
    """Write text to a file using UTF-8 encoding."""
    Path(path).write_text(text, encoding="utf-8")


def resolve_gene_source(args: argparse.Namespace) -> list[GeneSpec]:
    """Resolve gene specifications from -g or -G arguments.

    Each token may be a bare symbol, ``GENE:ALIAS1:ALIAS2`` (canonical),
    or a quoted comma/parenthesized group. ``-G`` files use the same
    per-line grammar.

    Priority:
    1. If -g/--genes is provided, use command line genes (print warning if -G also provided)
    2. If -G/--genes-file is provided, read genes from file
    3. If neither is provided, exit with error

    Args:
        args: Parsed arguments with genes and genes_file attributes

    Returns:
        List of GeneSpec records (primary symbol plus explicit aliases)
    """
    if args.genes is not None and args.genes_file is not None:
        logger.warning(
            "Both -g/--genes and -G/--genes-file are provided, will use -g/--genes.")
        raw_genes = args.genes
    elif args.genes is not None:
        raw_genes = args.genes
    elif args.genes_file is not None:
        raw_genes = read_in_gene_list(args.genes_file)
    else:
        logger.error(
            "At least one of -g/--genes and -G/--genes-file should be provided.")
        exit(1)

    try:
        specs = parse_gene_specs(raw_genes)
    except ValueError as exc:
        logger.error("Invalid gene specification: %s", exc)
        exit(1)

    if not specs:
        logger.error("No valid gene symbols were provided.")
        exit(1)
    return specs


def merge_gene_aliases(primary: str, *alias_lists) -> list[str]:
    """Merge alias lists, dropping blanks and duplicates of the primary."""
    seen = {primary.casefold()}
    merged = []
    for alias_list in alias_lists:
        for alias in alias_list or []:
            if not isinstance(alias, str):
                continue
            alias = alias.strip()
            if not alias:
                continue
            key = alias.casefold()
            if key in seen:
                continue
            seen.add(key)
            merged.append(alias)
    return merged



def resolve_fulltext_save_dir(args: argparse.Namespace, project_dir: Path):
    """Return the XML save directory for this run, or None when disabled."""
    if not getattr(args, "save_xml", False):
        return None
    save_dir = Path(project_dir) / CONFIG.FULLTEXT_SUBDIR
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


async def get_target_paper(args: argparse.Namespace, europepmc_lock) -> list:
    """Resolve specified paper from --pmid or --pmcid arguments.

    Priority:
    1. If --pmid is provided, use it. otherwise, use --pmcid
    3. If neither is provided, exit with error

    Args:
        args: Parsed arguments with pmid and pmcid attributes
        europepmc_lock: Lock for Europe PMC API calls

    Returns:
        Paper metadata dict

    Raises:
        TargetPaperError: If the target paper cannot be resolved.
    """
    if args.pmid is not None:
        if args.pmcid is not None:
            logger.warning(
                "Both --pmid and --pmcid are provided, will use --pmid.")
        try:
            meta_return = await get_metadata_from_europepmc(
                europepmc_lock=europepmc_lock, pmid=args.pmid)
        except requests.exceptions.RequestException as exc:
            raise TargetPaperError(
                f"Requesting paper metadata failed: {exc}") from exc
        if len(meta_return) == 0:
            raise TargetPaperError(
                "Requesting paper metadata failed, please provide valid PMID.")
        if "pmcid" not in meta_return[0] or meta_return[0]["pmcid"] == "":
            raise TargetPaperError(
                "Requested paper has not been archived by PubMed Central (PMC).")
    elif args.pmcid is not None:
        try:
            meta_return = await get_metadata_from_europepmc(
                europepmc_lock=europepmc_lock, pmcid=args.pmcid)
        except requests.exceptions.RequestException as exc:
            raise TargetPaperError(
                f"Requesting paper metadata failed: {exc}") from exc
        if len(meta_return) == 0:
            raise TargetPaperError(
                "Requesting paper metadata failed, please provide valid PMCID.")
    else:
        raise TargetPaperError(
            "At least one of --pmid and --pmcid should be provided.")

    return meta_return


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
        with open(report_path, "w", encoding="utf-8") as file:
            file.write(",".join(CSV_HEADERS["report"]) + "\n")

        # Create usage file with standardized header
        usage_path = outdir / CONFIG.USAGE_FILENAME
        with open(usage_path, "w", encoding="utf-8") as file:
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
                       error_genes: list = None,
                       error_genes_lock: asyncio.Lock = None,
                       is_error: bool = False) -> dict:
    """Handle early termination with both report and usage output.

    Catches all exceptions internally and logs them. Never propagates exceptions.
    Adds gene to error_genes list when is_error is true or the message starts
    with "An error" (legacy callers).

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
        error_genes_lock: Lock for error_genes list

    Returns:
        The report_dict with the note set
    """
    try:
        report_dict["Note"] = message
        if is_error or message.startswith("An error"):
            logger.error(message)
        else:
            logger.info(message)
        await write_report_entry(outdir, report_dict, report_lock, mode)
        await write_usage_entry(outdir, tracker, gene, usage_lock)

        # Track genes with error messages
        if (is_error or message.startswith("An error")) and error_genes is not None and error_genes_lock is not None:
            async with error_genes_lock:
                error_genes.append(gene)
    except Exception as e:
        logger.error(
            f"Failed to write early cancel output for gene {gene}: {e}")

    return report_dict


async def prepare_gene_context(g_primary_name: str, species: str, auto_alias: bool,
                               ct_all_names: list, ncbi_lock: asyncio.Lock,
                               client, max_aliases: int = 2,
                               extra_aliases=None) -> dict:
    """Fetch gene aliases and generate prompt parameters.

    Args:
        g_primary_name: Primary gene name
        species: Species for gene aliases
        auto_alias: Whether to fetch aliases automatically
        ct_all_names: List of context/cell type names
        ncbi_lock: Lock for NCBI API calls
        client: AsyncOpenAI client
        max_aliases: Maximum number of NCBI aliases to fetch
        extra_aliases: Explicit aliases supplied by the caller. These are
            merged ahead of NCBI aliases and are not subject to max_aliases.

    Returns:
        Dictionary with secondary_names, inserts, and prompt_parameters
    """
    # Find gene aliases
    ncbi_aliases = []
    if auto_alias:
        ncbi_aliases = await get_gene_aliases(
            ncbi_lock, g_primary_name, species, max_aliases)
        if ncbi_aliases == ['']:
            ncbi_aliases = []

    g_secondary_names = merge_gene_aliases(
        g_primary_name, extra_aliases or [], ncbi_aliases)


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
