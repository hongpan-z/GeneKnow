"""
BM25-based passage retrieval module for geneknow.

This module implements a two-step retrieval system using BM25 scoring
to identify relevant passages containing both gene and context mentions.
"""

import io
import re
from contextlib import redirect_stdout
from pathlib import Path
from typing import List, Tuple, Optional

# bm25s prints a Windows compatibility notice at import time.
with redirect_stdout(io.StringIO()):
    import bm25s
    from bm25s.tokenization import Tokenizer
import Stemmer
import numpy as np
import pandas as pd

from geneknow.core.logging import get_logger, log_exception
from geneknow.processing.text import (
    extract_paragraphs_from_text, extract_paragraphs_from_xml,
)
from geneknow.api.pmc import download_pmc_xml
from geneknow.api.europepmc import download_europepmc_xml

logger = get_logger(__name__)


# Constants for token replacement
GENE_TOKEN = "__gene_token__"
CELLTYPE_TOKEN = "__celltype_token__"


def custom_splitter(
    text: str,
    keyword_list_1: List[str],
    keyword_list_2: List[str],
    k2_suffix_allowed: bool = True
) -> List[str]:
    """
    Tokenize text while replacing gene and context keywords with special tokens.

    This function performs case-insensitive matching and replaces matched keywords
    with GENE_TOKEN or CELLTYPE_TOKEN before tokenizing. Longer keywords are matched
    first to avoid partial matches (e.g., "T cell" before "cell").

    Args:
        text: Input text to tokenize.
        keyword_list_1: List of gene name keywords (replaced with GENE_TOKEN).
        keyword_list_2: List of context keywords (replaced with CELLTYPE_TOKEN).
        k2_suffix_allowed: If True, allows word suffixes after context names
            (e.g., "Tregs" matches "Treg"). If False, requires exact matches.

    Returns:
        List of tokens with gene/context keywords replaced by special tokens.

    Example:
        >>> custom_splitter(
        ...     "FOXP3 is expressed in Tregs",
        ...     ["FOXP3"],
        ...     ["Treg", "regulatory T cell"],
        ...     k2_suffix_allowed=True
        ... )
        ['__gene_token__', 'is', 'expressed', 'in', '__celltype_token__']
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}")

    if not text.strip():
        return []

    # Normalize to lowercase
    text = text.lower()
    keyword_list_1 = [item.lower() for item in keyword_list_1 if item]
    keyword_list_2 = [item.lower() for item in keyword_list_2 if item]

    # Sort by length (longest first) to avoid partial matches
    # Use sorted() to avoid mutating input lists
    keyword_list_1 = sorted(keyword_list_1, key=len, reverse=True)
    keyword_list_2 = sorted(keyword_list_2, key=len, reverse=True)

    # Replace context keywords with special token
    # When k2_suffix_allowed, match keyword followed by any word characters
    if k2_suffix_allowed:
        for kw in keyword_list_2:
            if kw:  # Skip empty strings
                text = re.sub(
                    rf'(?u)\b{re.escape(kw)}\w*\b', CELLTYPE_TOKEN, text)
    else:
        for kw in keyword_list_2:
            if kw:  # Skip empty strings
                text = re.sub(rf'(?u)\b{re.escape(kw)}\b',
                              CELLTYPE_TOKEN, text)

    # Replace gene keywords with special token (always strict matching)
    for kw in keyword_list_1:
        if kw:  # Skip empty strings
            text = re.sub(rf'(?u)\b{re.escape(kw)}\b', GENE_TOKEN, text)

    # Extract word tokens (2+ characters)
    pattern = r'(?u)\b\w\w+\b'
    tokens = re.findall(pattern, text)

    return tokens


def create_tokenizer(
    gene_aliases: List[str],
    celltype_aliases: List[str],
    stemmer_use: Optional[Stemmer.Stemmer],
    celltype_suffix_allowed: bool = True
) -> Tokenizer:
    """
    Create a custom BM25 tokenizer for gene and context passage retrieval.

    The tokenizer replaces gene and context keywords with special tokens
    before applying stemming, enabling BM25 scoring on these semantic tokens.

    Args:
        gene_aliases: List of gene name variations to match.
        celltype_aliases: List of context name variations to match.
        stemmer_use: Stemmer instance (e.g., from Stemmer.Stemmer("english"))
            or None for no stemming.
        celltype_suffix_allowed: Whether to allow suffixes after context names
            (e.g., "Tregs" matches "Treg").

    Returns:
        Configured bm25s Tokenizer instance.

    Raises:
        ValueError: If gene_aliases or celltype_aliases are not lists.

    Example:
        >>> stemmer = Stemmer.Stemmer("english")
        >>> tokenizer = create_tokenizer(
        ...     gene_aliases=["FOXP3"],
        ...     celltype_aliases=["Treg"],
        ...     stemmer_use=stemmer
        ... )
    """
    # Validate inputs
    if not isinstance(gene_aliases, (list, tuple)):
        raise ValueError(
            f"gene_aliases must be a list, got {type(gene_aliases).__name__}")
    if not isinstance(celltype_aliases, (list, tuple)):
        raise ValueError(
            f"celltype_aliases must be a list, got {type(celltype_aliases).__name__}")

    def splitter(txt: str) -> List[str]:
        """Wrapper function for custom_splitter with fixed parameters."""
        return custom_splitter(
            txt,
            keyword_list_1=list(gene_aliases),
            keyword_list_2=list(celltype_aliases),
            k2_suffix_allowed=celltype_suffix_allowed
        )

    tokenizer = Tokenizer(
        stemmer=stemmer_use,
        splitter=splitter
    )

    return tokenizer


def get_joint_scores(
    corpus: List[str],
    gene_names: List[str],
    celltype_names: List[str],
    celltype_suffix_allowed: bool = True
) -> np.ndarray:
    """
    Calculate joint BM25 relevance scores for passages containing both gene and context.

    This function computes a joint score by:
    1. Tokenizing the corpus with gene/context keywords replaced by special tokens
    2. Computing BM25 scores for gene token presence
    3. Computing BM25 scores for context token presence  
    4. Combining scores using log(1 + gene_score * celltype_score)

    The log(1 + x) transformation ensures:
    - Both gene and context must be present for a positive score
    - Higher individual scores produce higher joint scores
    - Scores are numerically stable (no division by zero issues)

    Args:
        corpus: List of text passages to score.
        gene_names: List of gene name variations to search for.
        celltype_names: List of context name variations to search for.
        celltype_suffix_allowed: Whether to allow suffixes after context names
            (e.g., "Tregs" matches "Treg").

    Returns:
        numpy array of joint scores, one per passage.

    Raises:
        ValueError: If corpus is empty or if gene_names/celltype_names are empty.

    Example:
        >>> corpus = ["FOXP3 regulates Treg function", "Random text"]
        >>> scores = get_joint_scores(
        ...     corpus,
        ...     gene_names=["FOXP3"],
        ...     celltype_names=["Treg"]
        ... )
        >>> print(scores[0] > 0, scores[1] == 0)
        True True
    """
    # Input validation
    if not corpus:
        raise ValueError("Corpus cannot be empty")
    if not gene_names:
        raise ValueError("gene_names cannot be empty")
    if not celltype_names:
        raise ValueError("celltype_names cannot be empty")

    # Initialize stemmer
    stemmer = Stemmer.Stemmer("english")

    # Prepare context names: stem them when suffix matching is enabled
    # This ensures we match both stemmed and hyphenated variations
    processed_celltype_names = list(celltype_names)
    if celltype_suffix_allowed:
        processed_celltype_names = stemmer.stemWords(processed_celltype_names)

    # Add hyphenated versions of context names (e.g., "regulatory T cell" -> "regulatory-T-cell")
    hyphenated_names = [re.sub(r"\s+", "-", ct)
                        for ct in processed_celltype_names]
    processed_celltype_names = list(
        set(processed_celltype_names + hyphenated_names))

    # Create custom tokenizer
    custom_tokenizer = create_tokenizer(
        gene_aliases=list(gene_names),
        celltype_aliases=processed_celltype_names,
        stemmer_use=stemmer,
        celltype_suffix_allowed=celltype_suffix_allowed
    )

    # Tokenize corpus
    corpus_tokens = custom_tokenizer.tokenize(
        corpus, return_as="tuple", show_progress=False)
    custom_tokenizer.reset_vocab()

    # Build BM25 index
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)

    # Get BM25 scores for gene and context tokens
    gene_bm25 = retriever.get_scores([GENE_TOKEN])
    celltype_bm25 = retriever.get_scores([CELLTYPE_TOKEN])

    # Compute joint score: log(1 + gene_score * celltype_score)
    # This rewards passages containing both tokens with high BM25 scores
    joint_scores = np.log(1 + gene_bm25 * celltype_bm25)

    return joint_scores


def _rank_paragraphs(
    corpus: List[str],
    gene_names: List[str],
    celltype_names: List[str],
    top_n_keep: int,
    celltype_suffix_allowed: bool,
) -> pd.DataFrame:
    """Score and rank extracted paragraphs with BM25."""
    joint_scores = get_joint_scores(
        corpus,
        gene_names=list(gene_names),
        celltype_names=list(celltype_names),
        celltype_suffix_allowed=celltype_suffix_allowed
    )

    passage_df = pd.DataFrame({
        "text": corpus,
        "jr_score": joint_scores
    })
    passage_df = passage_df.sort_values(by="jr_score", ascending=False)
    passage_df = passage_df.reset_index(drop=True)
    passage_df_filtered = passage_df[passage_df["jr_score"] > 0]

    if passage_df_filtered.shape[0] == 0:
        return passage_df_filtered

    n_passages_to_review = min(passage_df_filtered.shape[0], top_n_keep)
    return passage_df_filtered.iloc[0:n_passages_to_review].copy()


def get_evidence_passages(
    xml_full_text: str,
    gene_names: List[str],
    celltype_names: List[str],
    top_n_keep: int,
    celltype_suffix_allowed: bool = True
) -> Optional[pd.DataFrame]:
    """Extract and rank evidence passages from PMC-style XML."""
    if not isinstance(top_n_keep, int) or top_n_keep <= 0:
        raise ValueError(
            f"top_n_keep must be a positive integer, got {top_n_keep}")

    corpus = extract_paragraphs_from_xml(xml_full_text, upper_limit=500)
    # XML with only one paragraph is treated as abstract-only.
    if len(corpus) < 2:
        return None

    return _rank_paragraphs(
        corpus, gene_names, celltype_names, top_n_keep,
        celltype_suffix_allowed)


def get_evidence_passages_from_text(
    local_text: str,
    gene_names: List[str],
    celltype_names: List[str],
    top_n_keep: int,
    celltype_suffix_allowed: bool = True
) -> Optional[pd.DataFrame]:
    """Extract and rank evidence passages from local .txt/.md text."""
    if not isinstance(top_n_keep, int) or top_n_keep <= 0:
        raise ValueError(
            f"top_n_keep must be a positive integer, got {top_n_keep}")

    corpus = extract_paragraphs_from_text(local_text, upper_limit=500)
    if not corpus:
        return None

    return _rank_paragraphs(
        corpus, gene_names, celltype_names, top_n_keep,
        celltype_suffix_allowed)


def get_evidence_passages_from_source(
    full_text: dict,
    gene_names: List[str],
    celltype_names: List[str],
    top_n_keep: int,
    celltype_suffix_allowed: bool = True
) -> Optional[pd.DataFrame]:
    """Choose the XML or plain-text extractor based on the source format."""
    if full_text.get("source_format") == "xml":
        return get_evidence_passages(
            full_text.get("xml_text", ""), gene_names, celltype_names,
            top_n_keep, celltype_suffix_allowed)
    return get_evidence_passages_from_text(
        full_text.get("xml_text", ""), gene_names, celltype_names,
        top_n_keep, celltype_suffix_allowed)


LOCAL_FULLTEXT_PATTERN = re.compile(
    r"^(PMC\d+)(?:[._-]v?(\d+))?\.(xml|txt|md)$", re.IGNORECASE)
LOCAL_FORMAT_PRIORITY = {"xml": 3, "md": 2, "txt": 1}


def build_local_fulltext_index(local_dir: Path) -> dict[str, Path]:
    """Index local .xml/.txt/.md files by PMCID, preferring richer formats."""
    candidates: dict[str, tuple[tuple, Path]] = {}
    for path in Path(local_dir).rglob("*"):
        if not path.is_file():
            continue
        match = LOCAL_FULLTEXT_PATTERN.match(path.name)
        if not match:
            continue
        pmcid = match.group(1).upper()
        version = int(match.group(2) or 0)
        fmt = match.group(3).lower()
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        rank = (LOCAL_FORMAT_PRIORITY[fmt], version, mtime)
        if pmcid not in candidates or rank > candidates[pmcid][0]:
            candidates[pmcid] = (rank, path)
    return {pmcid: item[1] for pmcid, item in candidates.items()}


def prepare_local_fulltext_index(local_dir) -> dict[str, Path] | None:
    """Validate and build the local full-text index for a run."""
    if local_dir is None:
        return None
    path = Path(local_dir)
    if not path.is_dir():
        raise FileNotFoundError(
            f"Local full-text directory does not exist: {path}")
    index = build_local_fulltext_index(path)
    logger.info(
        "retrieve: indexed %d local full-text files from %s",
        len(index), path)
    if not index:
        logger.warning("retrieve: local full-text folder is empty: %s", path)
    return index


def load_local_fulltext(pmcid: str, local_index: dict[str, Path]) -> dict:
    """Read a local full text when its PMCID is present in the index."""
    path = local_index.get(pmcid.upper())
    if path is None:
        return {"note": "not found in local folder", "source_format": ""}

    source_format = path.suffix.lower().lstrip(".")
    try:
        content = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        return {
            "note": f"local file read failed ({path.name}): {exc}",
            "source_format": source_format,
        }
    if not content.strip():
        return {
            "note": f"local file is empty ({path.name})",
            "source_format": source_format,
        }
    return {
        "xml_text": content,
        "note": "",
        "source_format": source_format,
    }


def _format_attempts(attempts: list) -> str:
    """Join non-empty failure reasons from full-text attempts."""
    return "; ".join(
        f"{item['source']}: {item['note']}"
        for item in attempts if item.get("note"))


def _save_fulltext(pmcid: str, xml_text: str, save_dir) -> str:
    """Save raw API XML when prerun asks for a persistent copy."""
    if save_dir is None:
        return ""
    path = Path(save_dir) / f"{pmcid}.xml"
    if path.exists():
        logger.debug("retrieve: keeping existing XML for %s at %s", pmcid, path)
        return str(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(xml_text, encoding="utf-8")
    except OSError as exc:
        logger.warning("retrieve: failed to save XML for %s: %s", pmcid, exc)
        return ""
    logger.info("retrieve: saved XML for %s to %s", pmcid, path)
    return str(path)


async def download_paper_xml(pmcid: str, pmc_lock, europepmc_lock,
                             *, local_index=None, save_dir=None) -> dict:
    """Load full text from the local folder first, then Europe PMC and PMC."""
    attempts = []

    if local_index is not None:
        local_result = load_local_fulltext(pmcid, local_index)
        attempts.append({"source": "local", "note": local_result["note"]})
        if local_result["note"] == "":
            logger.info(
                "retrieve: local full text used for %s (%s)",
                pmcid, local_result["source_format"])
            return {
                "xml_text": local_result["xml_text"],
                "note": "",
                "source": "local",
                "source_format": local_result["source_format"],
                "saved_path": "",
                "attempts": attempts,
            }
        logger.debug(
            "retrieve: local full text unavailable for %s: %s",
            pmcid, local_result["note"])

    europepmc_result = await download_europepmc_xml(pmcid, europepmc_lock)
    attempts.append({
        "source": "europepmc",
        "note": europepmc_result["note"].strip(),
    })
    if europepmc_result["note"] == "":
        return {
            "xml_text": europepmc_result["xml_text"],
            "note": "",
            "source": "europepmc",
            "source_format": "xml",
            "saved_path": _save_fulltext(
                pmcid, europepmc_result["xml_text"], save_dir),
            "attempts": attempts,
        }

    logger.debug(
        "retrieve: Europe PMC full text unavailable for %s: %s",
        pmcid, europepmc_result["note"].strip())

    pmc_result = await download_pmc_xml(pmcid, pmc_lock)
    attempts.append({"source": "pmc", "note": pmc_result["note"].strip()})
    if pmc_result["note"] == "":
        logger.debug("retrieve: PMC full text fallback succeeded for %s", pmcid)
        return {
            "xml_text": pmc_result["xml_text"],
            "note": "",
            "source": "pmc",
            "source_format": "xml",
            "saved_path": _save_fulltext(
                pmcid, pmc_result["xml_text"], save_dir),
            "attempts": attempts,
        }

    logger.debug(
        "retrieve: PMC full text failure for %s: %s",
        pmcid, pmc_result["note"].strip())

    suffix = ("local, Europe PMC, and PMC failed"
              if local_index is not None else "Europe PMC + PMC failed")
    logger.warning(
        "retrieve: full text unavailable for %s (%s)", pmcid, suffix)
    return {
        "xml_text": pmc_result["xml_text"],
        "note": pmc_result["note"],
        "source": "",
        "source_format": "",
        "saved_path": "",
        "attempts": attempts,
    }


async def retrieve_passages_from_papers(
        paper_list: list, max_papers: int, max_passages: int, g_names: list,
        ct_names: list, pmc_lock, europepmc_lock,
        celltype_suffix_allowed=True, local_index=None,
        attempt_log=None, save_dir=None):
    """Retrieve evidence passages for up to max_papers papers."""
    n_paper_reviewed = 0
    papers_to_review = []
    passage_df_list = []
    attempts = attempt_log if attempt_log is not None else []

    for paper in paper_list:
        if n_paper_reviewed >= max_papers:
            logger.debug(
                "retrieve: already retrieved %d full text papers", max_papers)
            break

        attempt = {"pmid": paper["pmid"], "pmcid": paper["pmcid"],
                   "source": "", "note": "", "passages": 0,
                   "saved_path": ""}
        full_text = await download_paper_xml(
            paper["pmcid"], pmc_lock, europepmc_lock,
            local_index=local_index, save_dir=save_dir)
        if full_text["note"] != "":
            attempt.update({
                "status": "full_text_failed",
                "note": _format_attempts(full_text.get("attempts", [])),
            })
            attempts.append(attempt)
            continue

        try:
            passage_df = get_evidence_passages_from_source(
                full_text,
                gene_names=g_names,
                celltype_names=ct_names,
                top_n_keep=max_passages,
                celltype_suffix_allowed=celltype_suffix_allowed
            )
        except Exception as exc:
            log_exception(
                logger,
                f"retrieve: extraction failed for PMID {paper['pmid']}", exc)
            attempt.update({
                "status": "extraction_failed",
                "source": full_text.get("source", ""),
                "note": str(exc),
                "saved_path": full_text.get("saved_path", ""),
            })
            attempts.append(attempt)
            continue

        if passage_df is None:
            attempt.update({
                "status": "no_paragraphs",
                "source": full_text.get("source", ""),
                "saved_path": full_text.get("saved_path", ""),
            })
            attempts.append(attempt)
            logger.warning(
                "retrieve: no paragraphs extracted from PMID %s",
                paper["pmid"])
            continue

        attempt.update({
            "status": "ok" if len(passage_df) else "no_relevant_passages",
            "source": full_text.get("source", ""),
            "passages": len(passage_df),
            "saved_path": full_text.get("saved_path", ""),
        })
        attempts.append(attempt)

        n_paper_reviewed += 1
        # Assign sequential internal ID for citation reference.
        paper["id"] = n_paper_reviewed
        papers_to_review.append(paper)
        passage_df_list.append(passage_df)
        logger.info(
            "retrieve: paper %d PMID %s ready",
            n_paper_reviewed, paper["pmid"])

    return {
        "papers_to_review": papers_to_review,
        "passage_df_list": passage_df_list,
        "attempts": attempts,
    }


if __name__ == "__main__":
    """
    Example usage and basic tests for the retriever module.

    This demonstrates how to use the passage retrieval functions with
    synthetic data that doesn't require external API calls.
    """
    print("=" * 70)
    print("Example 1: Simple synthetic passage retrieval")
    print("=" * 70)

    # Synthetic test corpus
    test_corpus = [
        "FOXP3 is a transcription factor that plays a key role in Treg development.",
        "Random text about something else without gene or cell mentions.",
        "Regulatory T cells express FOXP3 as their master regulator.",
        "Another passage discussing T cells but not FOXP3.",
        "Treg cells are crucial for immune tolerance and express FOXP3.",
        "FOXP3 mutations cause IPEX syndrome in humans.",
    ]

    gene_names = ["FOXP3"]
    celltype_names = ["Treg", "regulatory T cell"]

    try:
        scores = get_joint_scores(
            test_corpus,
            gene_names=gene_names,
            celltype_names=celltype_names,
            celltype_suffix_allowed=True
        )

        print(f"\nCorpus size: {len(test_corpus)} passages")
        print(f"Gene names: {gene_names}")
        print(f"Context names: {celltype_names}\n")

        for i, (text, score) in enumerate(zip(test_corpus, scores)):
            relevance = "✓ Relevant" if score > 0 else "✗ Not relevant"
            print(f"[{relevance}] Score: {score:.4f}")
            print(f"    Text: {text[:70]}...\n")

    except Exception as e:
        print(f"Error: {e}")

    # Example 2: Demonstrating custom_splitter
    print("\n" + "=" * 70)
    print("Example 2: Custom tokenization")
    print("=" * 70)

    sample_text = "FOXP3 regulates Treg function and Treg-mediated suppression."
    tokens = custom_splitter(
        sample_text,
        keyword_list_1=["FOXP3"],
        keyword_list_2=["Treg"],
        k2_suffix_allowed=True
    )
    print(f"\nInput: {sample_text}")
    print(f"Tokens: {tokens}")

    # Example 3: Error handling demonstration
    print("\n" + "=" * 70)
    print("Example 3: Error handling")
    print("=" * 70)

    try:
        # This should raise ValueError
        get_joint_scores([], ["FOXP3"], ["Treg"])
    except ValueError as e:
        print(f"\nExpected error caught: {e}")

    try:
        # This should also raise ValueError
        get_evidence_passages("<xml></xml>", ["FOXP3"], ["Treg"], top_n_keep=0)
    except ValueError as e:
        print(f"Expected error caught: {e}")

    print("\n" + "=" * 70)
    print("Phase 1 improvements complete!")
    print("=" * 70)
