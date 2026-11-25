import re
from bs4 import BeautifulSoup
import lxml
import csv

from geneknow.core.logging import get_logger

logger = get_logger(__name__)


def read_in_gene_list(file_path):
    g_list = []
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                stripped = line.strip()
                if stripped:
                    g_list.append(stripped)
    except FileNotFoundError:
        logger.error("input: gene file not found: %s", file_path)

    g_list = list(dict.fromkeys(g_list))

    return (g_list)


def generate_query(g_primary_name, g_secondary_names, ct_all_names):
    if len(g_secondary_names) == 0:
        gene_query = "\"" + g_primary_name + "\""
    else:
        g_all_names = [g_primary_name] + g_secondary_names
        g_all_names = ["\""+i+"\"" for i in g_all_names]
        gene_query = "(" + " OR ".join(g_all_names) + ")"

    # Process context names: strip whitespace, quote multi-word terms
    ct_all_names = [name.strip() for name in ct_all_names]
    ct_all_names = [
        f'"{name}"' if len(name.split()) > 1 else name
        for name in ct_all_names
    ]

    if len(ct_all_names) == 1:
        ct_query = ct_all_names[0]
    else:
        ct_query = "(" + " OR ".join(ct_all_names) + ")"

    query_string = gene_query + " AND " + ct_query
    return (query_string)


def generate_prompt_insert(g_primary_name, g_secondary_names, ct_all_names):
    if len(g_secondary_names) == 0:
        g_insert = g_primary_name
    else:
        g_insert = g_primary_name + " (" + "aliases: " + \
            ", ".join(g_secondary_names) + ")"

    if len(ct_all_names) == 1:
        ct_insert = ct_all_names[0]
    else:
        ct_insert = ct_all_names[0] + \
            " (" + "aliases: " + ", ".join(ct_all_names[1:]) + ")"

    return ({"g_insert": g_insert, "ct_insert": ct_insert})


def clean_xml(text):
    # Remove XML headers
    clean = re.sub(r"<\?xml.*?\?>", "", text)
    # Remove tags like <collection>, <document>, <passage>, <infon>, etc.
    clean = re.sub(r"<[^>]+>", "", clean)
    # Collapse multiple newlines
    clean = re.sub(r"\n\s*\n", "\n\n", clean)
    return clean.strip()


def _basic_tokenize(text: str):
    """
    Lowercase + trim punctuation at word edges; keeps hyphens/apostrophes when inside a token.
    Returns a list of tokens.
    """
    tokens = []
    for t in re.split(r"[\/|\s;,]+", text):
        cleaned = re.sub(r"^\W+|\W+$", "", t).lower()
        if cleaned:
            tokens.append(cleaned)
    return tokens


def count_words(text: str):
    return (len(_basic_tokenize(text)))


def extract_paragraphs_from_xml(xml_text, tags=("p", "sec", "abstract", "title"), upper_limit=500, lower_limit=20):
    # Section markers for content filtering (local variables)
    start_markers = {"introduction", "background", "abstract", "summary", "results", "results and discussion",
                     "results and interpretation", "findings", "main findings", "discussion", "conclusions"}
    stop_markers = {
        "methods", "experimental procedures", "materials and methods", "references",
        "acknowledgements", "acknowledgments", "additional information",
        "supplementary information", "supplementary data",
        "supplementary materials", "data availability", "code availability", "footnotes"
    }

    # State constants
    EXTRACTING = 1
    SKIPPING = 2

    soft_cap = 1.1
    soup = BeautifulSoup(xml_text, "lxml-xml")
    paragraphs = []

    elements = soup.find_all(tags)

    # Pre-scan: check if any start_marker exists in the document
    has_start_marker = any(
        e.get_text(" ", strip=True).lower() in start_markers for e in elements
    )
    # If no start markers found, extract from beginning; otherwise wait for first start marker
    state = SKIPPING if has_start_marker else EXTRACTING

    # Process elements in document order (not tag-by-tag)
    # This ensures we encounter section headers before their content
    for element in elements:
        # Get element text for marker checking
        element_text = element.get_text(" ", strip=True).lower()

        # Check for start markers - resume/start extraction
        if element_text in start_markers:
            state = EXTRACTING
            continue  # Skip the header itself

        # Check for stop markers - pause extraction
        if state == EXTRACTING and element_text in stop_markers:
            state = SKIPPING
            continue  # Skip the header itself

        # Skip content when not extracting
        if state != EXTRACTING:
            continue

        # skip this element if it is inside any <fig> container
        if element.find_parent("fig") is not None:
            continue

        # Check if this element has any *descendant* that is ALSO in `tags`.
        # If yes, then this element is a container (not a leaf); skip it.
        # NOTE: descendants nested inside <fig>, <table-wrap>, or
        # <supplementary-material> are treated as embedded objects,
        # not structural children, so they are ignored here.
        EMBEDDED_TAGS = ("fig", "table-wrap", "supplementary-material")
        has_paragraph_descendant = False
        for child in element.find_all():
            # skip self
            if child is element:
                continue
            if child.name in tags:
                # Skip descendants inside embedded objects — they are not
                # structural children of the outer paragraph.
                if child.find_parent(EMBEDDED_TAGS) is not None:
                    continue
                has_paragraph_descendant = True
                break

        if has_paragraph_descendant:
            continue  # not a bottom-layer paragraph

        # Otherwise, this element is a "leaf paragraph": extract its text.
        # Exclude text from embedded objects (figures, tables, etc.)
        text_parts = []
        for node in element.descendants:
            if isinstance(node, str):
                excluded = False
                for parent in node.parents:
                    if parent is element:
                        break
                    if parent.name in EMBEDDED_TAGS:
                        excluded = True
                        break
                if not excluded:
                    text_parts.append(node)
        para = " ".join(text_parts).strip()
        if para:
            paragraph_size = count_words(para)
            if paragraph_size <= upper_limit and paragraph_size >= lower_limit:
                paragraphs.append(para)
            elif paragraph_size > upper_limit:
                target_Nchunk = paragraph_size//upper_limit + 1
                target_chunk_size = paragraph_size//target_Nchunk
                max_chunk_size = int(target_chunk_size * soft_cap)
                paragraphs += _split_into_chunks(para, max_chunk_size)

    return paragraphs


def _split_into_sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]


def _split_into_chunks(text: str, max_chunk_size: int):
    chunks = []
    sentences = _split_into_sentences(text)

    # If there is any sentence longer than max_chunk_size, split them by words first.
    oversized_sentences = []
    for i, sen in enumerate(sentences):
        sen_size = count_words(sen)
        if sen_size > max_chunk_size:
            oversized_sentences.append(i)
            words = _basic_tokenize(sen)
            for j in range(0, sen_size, max_chunk_size):
                split_sen = " ".join(words[j:min(j+max_chunk_size, sen_size)])
                chunks.append(split_sen)

    sentences = [x for i, x in enumerate(
        sentences) if i not in oversized_sentences]

    # Find best chunks by concatenating sentences
    while sentences:
        chunk_size = 0
        chunk_text = ""
        for i, sen in enumerate(sentences):
            chunk_size += count_words(sen)
            if chunk_size > max_chunk_size:
                sentences = sentences[i:]
                chunks.append(chunk_text)
                break
            else:
                if len(chunk_text) != 0:
                    chunk_text = chunk_text + " " + sen
                else:
                    chunk_text = sen

            if i == len(sentences)-1:
                sentences = []
                chunks.append(chunk_text)
                break

    return chunks


def multi_replace(text: str, mapping: dict) -> str:
    '''
    mapping is a dictionary with keys as targets and values as replacements
    '''
    # Longer first to avoid partial matches (e.g., replace "cell type" before "cell")
    pattern = re.compile(
        "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))))
    # Single pass; inserted text is NOT re-processed
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def reformat_citation(citation: str) -> str:
    c_indices = [int(i) for i in re.findall("\\[([0-9]+)\\]", citation)]

    c_indices = list(set(c_indices))  # remove duplicates
    c_indices.sort()  # sort list

    c_elements = []
    group_to_clear = []

    def clear_group(group: list, c_elements: list):
        '''
        group: a list of consecutive integer
        c_elements: a list of strings that are used for final citation (e.g. 1, 1-3)
        '''
        if len(group) == 0:
            return
        elif len(group) == 1:
            tmp = str(group[0])
        elif len(group) == 2:
            tmp = str(group[0]) + "," + str(group[1])
        else:
            tmp = str(group[0]) + "-" + str(group[-1])

        return (c_elements.append(tmp))

    for i in range(0, len(c_indices)):
        if i == 0:
            group_to_clear.append(c_indices[i])
        if i > 0:
            if c_indices[i] == c_indices[i-1] + 1:
                group_to_clear.append(c_indices[i])
            if c_indices[i] != c_indices[i-1] + 1:
                clear_group(group_to_clear, c_elements)
                group_to_clear = [c_indices[i]]
        if i == len(c_indices) - 1:
            # always clear the group at last element
            clear_group(group_to_clear, c_elements)

    return ("[" + ",".join(c_elements) + "]")


def format_synopsis(synopsis: str, papers_to_cite: list):
    """
    Format a synopsis by renumbering citations and generating bibliography.

    Steps:
    1. Renumber citations sequentially (1, 2, 3...) based on first occurrence in text
    2. Reformat multi-citation blocks (e.g., [1][2] -> [1, 2])
    3. Generate bibliography sorted by citation order and extract PMIDs

    Args:
        synopsis: The synopsis text containing in-text citations in square brackets
        papers_to_cite: List of paper dicts with 'id' (internal ID), 'pmid', and 'citation' fields

    Returns:
        Dict with formatted 'synopsis', 'bibliography' (APA format with IDs), and 'pmids' list
    """
    # re-sort the citations
    citation_indices = re.findall("\\[([0-9]+)\\]", synopsis)
    citation_indices = [int(i) for i in citation_indices]

    c_indices_by_occurrence = []
    for i in citation_indices:
        if i not in c_indices_by_occurrence:
            c_indices_by_occurrence.append(i)

    new_indices = list(range(1, len(c_indices_by_occurrence) + 1))

    # map old indices to new indices
    index_mapper = dict(zip(c_indices_by_occurrence, new_indices))
    if c_indices_by_occurrence != new_indices:
        string_mapper = {f'[{k}]': f'[{v}]' for k, v in index_mapper.items()}
        synopsis = multi_replace(synopsis, string_mapper)

    # reformat citation blocks
    blocks_to_reformat = re.findall('(?:\\[[0-9]+\\]){2,}', synopsis)
    if blocks_to_reformat:
        blocks_reformatted = list(map(reformat_citation, blocks_to_reformat))
        string_mapper = dict(zip(blocks_to_reformat, blocks_reformatted))
        synopsis = multi_replace(synopsis, string_mapper)

    # sort the papers
    papers_sorted = [papers_to_cite[i-1] for i in list(index_mapper.keys())]

    bibliography = ""
    for i in range(len(papers_sorted)):
        bibliography += "[" + str(i+1) + "] " + \
            papers_sorted[i]["citation"] + "\n"

    # Extract PMIDs in the same order as bibliography
    pmids = [paper["pmid"] for paper in papers_sorted]

    return ({"synopsis": synopsis, "bibliography": bibliography, "pmids": pmids})


def jaccard_similarity(sentence1: str, sentence2: str) -> float:
    """
    Calculate Jaccard similarity between two sentences.

    Args:
        sentence1: First sentence
        sentence2: Second sentence

    Returns:
        Jaccard similarity score between 0 and 1
    """
    # Tokenize sentences using existing tokenizer
    tokens1 = set(_basic_tokenize(sentence1))
    tokens2 = set(_basic_tokenize(sentence2))

    # Handle edge case: both sentences empty
    if not tokens1 and not tokens2:
        return 1.0

    # Calculate Jaccard similarity: |A ∩ B| / |A ∪ B|
    intersection = len(tokens1 & tokens2)
    union = len(tokens1 | tokens2)

    return intersection / union if union > 0 else 0.0


if __name__ == "__main__":
    pass
