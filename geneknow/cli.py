#!/usr/bin/env python3
"""geneknow CLI - Command line interface for gene function discovery."""

import argparse
import asyncio
from pathlib import Path

from geneknow.core.config import CONFIG
from geneknow.api.pubmed import search_pubmed
from geneknow.api.europepmc import search_europepmc
from geneknow.api.scopus import search_scopus
from geneknow.pipeline.discovery import async_discover
from geneknow.pipeline.inspection import async_inspect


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
        help="Space-separated list of gene symbols to query (e.g., -g TP53 KRAS). This argument overrides -G/--genes-file if both are provided.)"
    )
    p_discover.add_argument(
        "-G", "--genes-file", type=Path,
        help="Path to a text file containing gene symbols, one gene per line. This argument is ignored if -g/--genes is provided."
    )
    p_discover.add_argument(
        "-c", "--context",
        nargs="+",          # one or more values
        required=True,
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
        help='Max number of papers to review (default: 3)'
    )
    p_discover.add_argument(
        "--max-passages",
        type=int,
        default=CONFIG.DEFAULT_MAX_PASSAGES,
        help='Max number of passages (paragraphs) to review per passage (default: 3)'
    )
    p_discover.add_argument(
        "--search-engine",
        default="pubmed",
        choices=SEARCH_DISPATCH.keys(),
        help="Search engine to use"
    )
    p_discover.add_argument(
        "--sort",
        default="relevance",
        choices=["relevance", "cited"],
        help="Sort results by relevance (default) or citation count. When 'cited' is used with pubmed/europepmc, citation counts are fetched via the Scopus API."
    )
    p_discover.add_argument(
        "--auto-alias",
        action="store_true",
        dest="auto_alias",
        help='Enable automatic gene alias matching via NCBI Gene.'
    )
    p_discover.add_argument(
        "-N", "--suffix-not-allowed",
        action="store_false",
        dest="suffix_allowed",
        help='DO NOT consider potential suffix for the context field (e.g. plural forms) if set'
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
        help="Genes you want to inspect"
    )
    p_inspect.add_argument(
        "-G", "--genes-file", type=Path,
        help="Path of a input gene list"
    )
    p_inspect.add_argument(
        "-c", "--context",
        nargs="+",          # one or more values
        required=True,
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
        "--auto-alias",
        action="store_true",
        dest="auto_alias",
        help='Enable automatic gene alias matching via NCBI Gene.'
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
        help='DO NOT consider potential suffix for the context field (e.g. plural forms) if set'
    )
    p_inspect.set_defaults(func=run_inspect_mode,
                           auto_alias=False, suffix_allowed=True)

    return parser


def main():
    """Main entry point."""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
