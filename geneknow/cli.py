#!/usr/bin/env python3
"""geneknow CLI - Command line interface for gene function discovery."""

import argparse
import asyncio
from pathlib import Path

from geneknow.core.config import CONFIG
from geneknow.core.logging import configure_logging
from geneknow.api.pubmed import search_pubmed
from geneknow.api.europepmc import search_europepmc
from geneknow.api.scopus import search_scopus
from geneknow.pipeline.discovery import async_discover
from geneknow.pipeline.inspection import async_inspect
from geneknow.pipeline.prerun import async_prerun_discover, async_prerun_inspect


# Global locks
out_report_lock = asyncio.Lock()
out_usage_lock = asyncio.Lock()
pubmed_lock = asyncio.Lock()
pmc_lock = asyncio.Lock()
scopus_lock = asyncio.Lock()
europepmc_lock = asyncio.Lock()
ncbi_lock = asyncio.Lock()
tracker_lock = asyncio.Lock()
error_genes_lock = asyncio.Lock()


def run_discover_mode(args: argparse.Namespace):
    """Run discovery mode."""
    locks_dict = {
        'out_report_lock': out_report_lock,
        'out_usage_lock': out_usage_lock,
        'pubmed_lock': pubmed_lock,
        "pmc_lock": pmc_lock,
        'europepmc_lock': europepmc_lock,
        'scopus_lock': scopus_lock,
        'ncbi_lock': ncbi_lock,
        'tracker_lock': tracker_lock,
        'error_genes_lock': error_genes_lock
    }
    search_dispatch = {
        "pubmed": search_pubmed,
        "europepmc": search_europepmc,
        "scopus": search_scopus,
    }

    if getattr(args, "prerun", False):
        asyncio.run(async_prerun_discover(args, locks_dict, search_dispatch))
    else:
        asyncio.run(async_discover(args, locks_dict, search_dispatch))


def run_inspect_mode(args: argparse.Namespace):
    """Run inspection mode."""
    locks_dict = {
        'out_report_lock': out_report_lock,
        'out_usage_lock': out_usage_lock,
        "pmc_lock": pmc_lock,
        'europepmc_lock': europepmc_lock,
        'ncbi_lock': ncbi_lock,
        'tracker_lock': tracker_lock,
        'error_genes_lock': error_genes_lock
    }
    if getattr(args, "prerun", False):
        asyncio.run(async_prerun_inspect(args, locks_dict))
    else:
        asyncio.run(async_inspect(args, locks_dict))


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    SEARCH_DISPATCH = {
        "pubmed": search_pubmed,
        "europepmc": search_europepmc,
        "scopus": search_scopus,
    }

    parser = argparse.ArgumentParser(
        prog="geneknow",
        description="geneknow tool with subcommand discover and inspect"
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
        "-g", "--genes",
        nargs="+",          # one or more values
        help="Space-separated gene specs. Each spec is a primary symbol with optional aliases: GENE, GENE:ALIAS1:ALIAS2 (recommended), or a quoted \"GENE,ALIAS1,ALIAS2\" / \"(GENE, ALIAS1, ALIAS2)\" group. Mixtures are allowed (e.g., -g SOX9 PAX3-FOXO1:P3F MYC:MYCN). Overrides -G if both are provided."
    )
    p_discover.add_argument(
        "-G", "--genes-file", type=Path,
        help="Path to a file with one gene spec per line (same GENE[:ALIAS...] grammar as -g). Ignored if -g/--genes is provided."
    )
    p_discover.add_argument(
        "-c", "--context",
        nargs="+",          # one or more values
        required=True,
        help='Required. Space-separated context aliases (e.g., -c "prostate cancer" PCa).'
    )
    p_discover.add_argument(
        "-o", "--outdir",
        type=Path, default=Path("."),
        help='Output directory. Defaults to the current directory.'
    )
    p_discover.add_argument(
        "-n", "--name",
        type=str,
        required=True,
        help='Required. Project name (alphanumeric, hyphens, underscores only). Output goes to outdir/name/'
    )
    p_discover.add_argument(
        "-s", "--species",
        type=str,
        default="human",
        help='Species for gene-alias lookup. Default: human.'
    )
    p_discover.add_argument(
        "--model",
        type=str,
        default=CONFIG.DEFAULT_MODEL,
        help='OpenAI model to use. Default: env OPENAI_MODEL or gpt-5-mini.'
    )
    p_discover.add_argument(
        "--base-url",
        type=str,
        default=None,
        help='Optional OpenAI-compatible base URL. Default: env OPENAI_BASE_URL or the OpenAI API.'
    )
    p_discover.add_argument(
        "--max-papers",
        type=int,
        default=CONFIG.DEFAULT_MAX_PAPERS,
        help='Max papers to review per gene. Default: 3.'
    )
    p_discover.add_argument(
        "--max-passages",
        type=int,
        default=CONFIG.DEFAULT_MAX_PASSAGES,
        help='Max evidence passages to review per paper. Default: 3.'
    )
    p_discover.add_argument(
        "--search-engine",
        default="pubmed",
        choices=SEARCH_DISPATCH.keys(),
        help="pubmed (default), europepmc, or scopus. Requires ELSEVIER_API_KEY when using Scopus."
    )
    p_discover.add_argument(
        "--sort-cited",
        action="store_true",
        dest="sort_cited",
        help="After fetching search-limit number of most relevant papers, geneknow reviews the most relevant max-papers by default. By setting this flag, geneknow will first sort results by citation count, thus the most cited papers among the search-limit number of most relevant papers are reviewed."
    )
    p_discover.add_argument(
        "--search-limit",
        type=int,
        default=CONFIG.MAX_SEARCH_RESULTS,
        help=f"Max papers to fetch from the search engine per gene. Default: {CONFIG.MAX_SEARCH_RESULTS}."
    )
    p_discover.add_argument(
        "--prerun",
        action="store_true",
        help='Run search and retrieval only (no LLM work) and write prerun_report.csv.'
    )
    p_discover.add_argument(
        "--local-fulltext-dir",
        type=Path,
        default=None,
        help='Folder of manually downloaded .xml/.txt/.md full texts, matched by PMCID.'
    )
    p_discover.add_argument(
        "--save-xml",
        action="store_true",
        dest="save_xml",
        help='Save API-downloaded full-text XML files to <outdir>/<name>/fulltext/.'
    )
    p_discover.add_argument(
        "--auto-alias",
        action="store_true",
        dest="auto_alias",
        help='Enable automatic gene alias matching via NCBI Gene.'
    )
    p_discover.add_argument(
        "--max-aliases",
        type=int,
        default=CONFIG.DEFAULT_MAX_GENE_ALIASES,
        help=f'Max number of gene aliases accepted (includes the official NCBI symbol). Default: {CONFIG.DEFAULT_MAX_GENE_ALIASES}.'
    )
    p_discover.add_argument(
        "-N", "--suffix-not-allowed",
        action="store_false",
        dest="suffix_allowed",
        help='Disable suffix matching on context terms (e.g., plurals). Only exact context terms will be used. This does not affect gene-name suffix handling.'
    )
    p_discover.set_defaults(func=run_discover_mode,
                            auto_alias=False, suffix_allowed=True)

    # --- subcommand: inspect ---
    p_inspect = subparsers.add_parser(
        "inspect", help="Inspect a specific paper using PMID"
    )
    p_inspect.add_argument(
        "-g", "--genes",
        nargs="+",          # one or more values
        help="Space-separated gene specs. Each spec is a primary symbol with optional aliases: GENE, GENE:ALIAS1:ALIAS2 (recommended), or a quoted \"GENE,ALIAS1,ALIAS2\" / \"(GENE, ALIAS1, ALIAS2)\" group. Mixtures are allowed (e.g., -g SOX9 PAX3-FOXO1:P3F MYC:MYCN). Overrides -G if both are provided."
    )
    p_inspect.add_argument(
        "-G", "--genes-file", type=Path,
        help="Path to a file with one gene spec per line (same GENE[:ALIAS...] grammar as -g). Ignored if -g/--genes is provided."
    )
    p_inspect.add_argument(
        "-c", "--context",
        nargs="+",          # one or more values
        required=True,
        help='Required. Space-separated context aliases (e.g., -c "prostate cancer" PCa).'
    )
    p_inspect.add_argument(
        "-o", "--outdir",
        type=Path, default=Path("."),
        help='Output directory. Defaults to the current directory.'
    )
    p_inspect.add_argument(
        "-n", "--name",
        type=str,
        required=True,
        help='Required. Project name (alphanumeric, hyphens, underscores only). Output goes to outdir/name/'
    )
    p_inspect.add_argument(
        "-s", "--species",
        type=str,
        default="human",
        help='Species for gene-alias lookup. Default: human.'
    )
    p_inspect.add_argument(
        "--model",
        type=str,
        default=CONFIG.DEFAULT_MODEL,
        help='OpenAI model to use. Default: env OPENAI_MODEL or gpt-5-mini.'
    )
    p_inspect.add_argument(
        "--base-url",
        type=str,
        default=None,
        help='Optional OpenAI-compatible base URL. Default: env OPENAI_BASE_URL or the OpenAI API.'
    )
    p_inspect.add_argument(
        "--max-passages",
        type=int,
        default=CONFIG.DEFAULT_MAX_PASSAGES,
        help='Max evidence passages to review per paper. Default: 3.'
    )
    p_inspect.add_argument(
        "--prerun",
        action="store_true",
        help='Run retrieval only (no LLM work) and write prerun_report.csv.'
    )
    p_inspect.add_argument(
        "--local-fulltext-dir",
        type=Path,
        default=None,
        help='Folder of manually downloaded .xml/.txt/.md full texts, matched by PMCID.'
    )
    p_inspect.add_argument(
        "--save-xml",
        action="store_true",
        dest="save_xml",
        help='Save API-downloaded full-text XML files to <outdir>/<name>/fulltext/.'
    )
    p_inspect.add_argument(
        "--auto-alias",
        action="store_true",
        dest="auto_alias",
        help='Enable automatic gene alias matching via NCBI Gene.'
    )
    p_inspect.add_argument(
        "--max-aliases",
        type=int,
        default=CONFIG.DEFAULT_MAX_GENE_ALIASES,
        help=f'Max number of gene aliases accepted (includes the official NCBI symbol). Default: {CONFIG.DEFAULT_MAX_GENE_ALIASES}.'
    )
    p_inspect.add_argument(
        "--pmid",
        type=str,
        help='PubMed ID of the target paper.'
    )
    p_inspect.add_argument(
        "--pmcid",
        type=str,
        help='PubMed Central ID of the target paper.'
    )
    p_inspect.add_argument(
        "-N", "--suffix-not-allowed",
        action="store_false",
        dest="suffix_allowed",
        help='Disable suffix matching on context terms (e.g., plurals). Only exact context terms will be used. This does not affect gene-name suffix handling.'
    )
    p_inspect.set_defaults(func=run_inspect_mode,
                           auto_alias=False, suffix_allowed=True)

    return parser


def main():
    """Main entry point."""
    parser = build_parser()
    args = parser.parse_args()
    configure_logging()
    args.func(args)


if __name__ == "__main__":
    main()
