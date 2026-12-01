"""Tests for grouped gene specifications (--genes / --genes-file)."""

import asyncio
from types import SimpleNamespace

import pytest

from geneknow.processing.text import (
    GeneSpec, parse_gene_spec, parse_gene_specs,
)
from geneknow.utils.helpers import (
    merge_gene_aliases, prepare_gene_context, resolve_gene_source,
)


def test_parse_bare_gene():
    assert parse_gene_spec("SOX9") == GeneSpec("SOX9", ())


def test_parse_colon_aliases():
    assert parse_gene_spec("PAX3-FOXO1:P3F") == GeneSpec(
        "PAX3-FOXO1", ("P3F",))


def test_parse_multiple_colon_aliases():
    assert parse_gene_spec("MYC:MYCN:MYCL") == GeneSpec(
        "MYC", ("MYCN", "MYCL"))


def test_parse_comma_group():
    assert parse_gene_spec("PAX3-FOXO1,P3F") == GeneSpec(
        "PAX3-FOXO1", ("P3F",))


def test_parse_parenthesized_group():
    assert parse_gene_spec("(PAX3-FOXO1, P3F)") == GeneSpec(
        "PAX3-FOXO1", ("P3F",))


def test_parse_dedups_and_drops_primary():
    assert parse_gene_spec("SOX9:SOX9:SOX9A:sox9a") == GeneSpec(
        "SOX9", ("SOX9A",))


def test_parse_strips_quotes():
    assert parse_gene_spec("'PAX3-FOXO1','P3F'") == GeneSpec(
        "PAX3-FOXO1", ("P3F",))


def test_parse_empty_raises():
    with pytest.raises(ValueError):
        parse_gene_spec("   ")
    with pytest.raises(ValueError):
        parse_gene_spec("()")


def test_mixed_specs():
    specs = parse_gene_specs(["SOX9", "PAX3-FOXO1:P3F", "MYC:MYCN:MYCL"])
    assert specs == [
        GeneSpec("SOX9", ()),
        GeneSpec("PAX3-FOXO1", ("P3F",)),
        GeneSpec("MYC", ("MYCN", "MYCL")),
    ]


def test_duplicate_primary_merges_aliases():
    specs = parse_gene_specs(["SOX9:SOX9A", "SOX9:SOX9B:sox9a"])
    assert specs == [GeneSpec("SOX9", ("SOX9A", "SOX9B"))]


def test_parse_gene_specs_skips_blank_and_accepts_specs():
    specs = parse_gene_specs(["", "  ", GeneSpec("SOX9", ("SOX9A",))])
    assert specs == [GeneSpec("SOX9", ("SOX9A",))]


def test_resolve_gene_source_from_cli():
    args = SimpleNamespace(
        genes=["SOX9", "PAX3-FOXO1:P3F"], genes_file=None)
    assert resolve_gene_source(args) == [
        GeneSpec("SOX9", ()),
        GeneSpec("PAX3-FOXO1", ("P3F",)),
    ]


def test_resolve_gene_source_from_file(tmp_path):
    gene_file = tmp_path / "genes.txt"
    gene_file.write_text(
        "SOX9\nPAX3-FOXO1:P3F\nMYC:MYCN:MYCL\n", encoding="utf-8")
    args = SimpleNamespace(genes=None, genes_file=gene_file)
    assert resolve_gene_source(args) == [
        GeneSpec("SOX9", ()),
        GeneSpec("PAX3-FOXO1", ("P3F",)),
        GeneSpec("MYC", ("MYCN", "MYCL")),
    ]


def test_merge_gene_aliases_dedups_and_drops_primary():
    assert merge_gene_aliases(
        "SOX9", ["SOX9A", "SOX9"], ["sox9a", "SOX9B"]
    ) == ["SOX9A", "SOX9B"]


def test_prepare_gene_context_includes_explicit_aliases():
    result = asyncio.run(prepare_gene_context(
        "PAX3-FOXO1", "human", False, ["rhabdomyosarcoma"], None, None,
        extra_aliases=["P3F"],
    ))
    assert result["secondary_names"] == ["P3F"]
    assert "P3F" in result["inserts"]["g_insert"]
