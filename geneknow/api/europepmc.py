import requests
import asyncio
import re

from geneknow.core.http import (
    FULLTEXT_RETRY_DELAYS, SEARCH_RETRY_DELAYS, get_with_retries,
)
from geneknow.core.logging import get_logger

logger = get_logger(__name__)


# Retry delays (seconds) for transient Europe PMC metadata failures.
# Two retries means at most three attempts total.
EUROPEPMC_RETRY_DELAYS = (5, 10)
EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
METADATA_BATCH_SIZE = 50


# Comprehensive surname prefix list for APA formatting
# These prefixes should be treated as part of the last name
SURNAME_PREFIXES = {
    # French
    'de', 'du', 'des', 'le', 'la', 'les', 'd\'', 'l\'',
    # Dutch/Flemish
    'van', 'der', 'den', 'ten', 'ter', 'van\'t', 'vander',
    # German
    'von', 'zu', 'vom', 'zur', 'zum',
    # Italian
    'di', 'da', 'del', 'della', 'degli', 'delle', 'dal', 'd\'',
    # Spanish/Portuguese
    'dos', 'do', 'das', 'y', 'e', 'san', 'santa',
    # English/Irish/Scottish
    'st', 'st.', 'mac', 'mc', 'o\'', 'fitz', 'm\'', 'm-',
    # Arabic
    'ben', 'ibn', 'abd', 'al', 'el', 'al-', 'el-',
}

# Multi-word surname prefixes (prefix, following_word)
MULTI_WORD_PREFIXES = [
    # Spanish
    ('de', 'la'), ('de', 'los'), ('de', 'las'),
    ('de', 'el'),  # sometimes written as "del"
    # Dutch
    ('van', 'der'), ('van', 'den'), ('van', 'de'), ('van', 'het'),
    ('van\'t', None),  # special case: van't is one word
    # German
    ('von', 'der'), ('von', 'dem'),
    # French
    ('de', 'le'), ('de', 'la'), ('de', 'les'),
    # Italian
    ('d\'', None),  # d' followed by anything
]


def _is_surname_prefix(word):
    """
    Check if a word is a surname prefix (case-insensitive).
    Also handles hyphenated and apostrophe cases.
    """
    if not word:
        return False

    # Normalize: lowercase and handle special characters
    normalized = word.lower()

    # Check exact match
    if normalized in SURNAME_PREFIXES:
        return True

    # Check hyphenated prefixes (e.g., "al-", "el-")
    if '-' in normalized:
        prefix_part = normalized.split('-')[0]
        if prefix_part in SURNAME_PREFIXES:
            return True

    # Check apostrophe prefixes (e.g., "d'", "l'")
    if "'" in normalized:
        prefix_part = normalized.split("'")[0]
        if f"{prefix_part}'" in SURNAME_PREFIXES:
            return True

    return False


def _extract_last_name(parts):
    """
    Extract the complete last name from name parts, handling surname prefixes.
    In APA format, prefixes like "De", "van", "von" are part of the last name.

    Europe PMC format: "LastName Initials" where LastName may include prefixes.
    Examples:
        "De Simone G" → ("De Simone", ["G"])  # "De" is prefix, "Simone" is last name
        "van der Waals J" → ("van der Waals", ["J"])  # "van der" are prefixes, "Waals" is last name
        "D'Angelo M" → ("D'Angelo", ["M"])  # "D'" is prefix attached to "Angelo"
        "Smith J" → ("Smith", ["J"])  # No prefix

    Args:
        parts: List of name parts (e.g., ['De', 'Simone', 'G'] or ['Smith', 'J'])

    Returns:
        Tuple of (last_name, first_initials_parts)
    """
    if not parts:
        return "", []

    if len(parts) == 1:
        return parts[0], []

    # Check if the first word contains an attached prefix (e.g., D'Angelo, O'Brien, al-Rashid)
    # These are single words where prefix is attached to the name
    first_word = parts[0]
    has_attached_prefix = False

    # Check for apostrophe patterns: D'Angelo, O'Brien, etc.
    if "'" in first_word:
        prefix_part = first_word.split("'")[0].lower()
        if f"{prefix_part}'" in SURNAME_PREFIXES:
            has_attached_prefix = True

    # Check for hyphen patterns: al-Rashid, etc.
    if "-" in first_word:
        prefix_part = first_word.split("-")[0].lower()
        if f"{prefix_part}-" in SURNAME_PREFIXES or prefix_part in SURNAME_PREFIXES:
            has_attached_prefix = True

    if has_attached_prefix:
        # Attached prefix case: the whole first word is the last name
        # Example: D'Angelo M → last_name="D'Angelo", initials=["M"]
        return parts[0], parts[1:]

    # Check if first word is a standalone prefix (e.g., "De", "van", "von")
    # Only treat as prefix when there are 3+ parts (e.g., "De Simone G", not "De S")
    if not _is_surname_prefix(parts[0]) or len(parts) < 3:
        # No prefix OR not enough parts - simple case: first word is last name, rest are initials
        return parts[0], parts[1:]

    # First word is a standalone prefix - build compound last name
    # Pattern: (prefix )+ main_name
    # Must leave at least one part for initials
    last_name_parts = []
    idx = 0

    # First, collect all consecutive prefix words
    while idx < len(parts) and _is_surname_prefix(parts[idx]):
        last_name_parts.append(parts[idx])
        idx += 1

    # Now add the main name part (first non-prefix word)
    # This must exist since we need at least one part for initials
    if idx < len(parts):
        last_name_parts.append(parts[idx])
        idx += 1

    last_name = ' '.join(last_name_parts)
    initials_parts = parts[idx:]

    return last_name, initials_parts


async def search_europepmc(query, pubmed_lock, europepmc_lock, max_results=50, **kwargs):
    """
    Search papers via Europe PMC RESTful API and return a list of metadata dicts:
    [
        {
            "pmid": str,
            "pmcid": str,       # "" if not available
            "title": str,
        },
        ...
    ]
    """

    # By default, Europe PMC sort search results by relevance
    base_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": query,
        "format": "json",
        "pageSize": max_results,
    }

    try:
        resp = await get_with_retries(
            base_url,
            lock=europepmc_lock,
            delays=SEARCH_RETRY_DELAYS,
            label="Europe PMC search",
            params=params,
            timeout=(5, 10),
        )
        await asyncio.sleep(0.1)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        logger.exception("search: Europe PMC request failed")
        raise

    results = data.get("resultList", {}).get("result", [])
    details = []

    for doc in results:
        # Europe PMC returns many sources; PubMed records have source == "MED"
        if doc.get("source") != "MED":
            continue

        pmid = doc.get("id", "")
        pmcid = doc.get("pmcid", "") or ""

        title = doc.get("title")
        num_citations = doc.get("citedByCount", "")

        details.append({
            "pmid": pmid,
            "pmcid": pmcid,
            "title": title,
            "num_citations": num_citations,
            "europepmc_metadata": [doc],
        })

    sort = kwargs.get("sort", "relevance")
    if sort == "cited":
        details.sort(
            key=lambda x: int(x.get("num_citations", 0) or 0),
            reverse=True
        )

    return details


async def download_europepmc_xml(pmcid, europepmc_lock):
    """
    Retrieve full text of an open access paper from Europe PMC using PMID.

    Args:
        pmid (str): PubMed ID of the article

    Returns:
        str: Full text content if available, otherwise a message
    """
    # Europe PMC Full Text Article API endpoint
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

    try:
        response = await get_with_retries(
            url,
            lock=europepmc_lock,
            delays=FULLTEXT_RETRY_DELAYS,
            label=f"Europe PMC full text {pmcid}",
            timeout=(5, 10),
        )
        await asyncio.sleep(0.1)
    except requests.exceptions.RequestException as e:
        return {"xml_text": f"Request full text failed for {pmcid}:{e}", "note": f"Request full text failed for {pmcid}:{e}\n"}

    if response.status_code == 200 and response.text.strip():
        return {"xml_text": response.text, "note": ""}
    else:
        return {"xml_text": f"No full text available for {pmcid}.", "note": f"No full text available for {pmcid}.\n"}


async def get_metadata_for_pmids(
        europepmc_lock, pmids: list[str],
        batch_size: int = METADATA_BATCH_SIZE) -> dict[str, list]:
    """Fetch metadata for many PMIDs with batched Europe PMC queries."""
    unique_pmids = list(dict.fromkeys(pmid for pmid in pmids if pmid))
    metadata_map = {pmid: [] for pmid in unique_pmids}

    for start in range(0, len(unique_pmids), batch_size):
        batch = unique_pmids[start:start + batch_size]
        query = " OR ".join(f"EXT_ID:{pmid}" for pmid in batch)
        params = {
            "query": f"({query}) AND SRC:MED",
            "format": "json",
            "pageSize": len(batch),
        }
        try:
            response = await get_with_retries(
                EUROPEPMC_SEARCH_URL,
                lock=europepmc_lock,
                delays=SEARCH_RETRY_DELAYS,
                label=f"Europe PMC metadata batch ({len(batch)})",
                params=params,
                timeout=(5, 10),
            )
            await asyncio.sleep(0.1)
            response.raise_for_status()
            results = response.json().get("resultList", {}).get("result", [])
        except Exception as exc:
            logger.warning(
                "metadata: batch lookup failed for %d PMIDs: %s; "
                "using per-PMID fallback", len(batch), exc)
            for pmid in batch:
                try:
                    metadata_map[pmid] = await get_metadata_from_europepmc(
                        europepmc_lock, pmid=pmid)
                except Exception as fallback_exc:
                    logger.warning(
                        "metadata: fallback lookup failed for PMID %s: %s",
                        pmid, fallback_exc)
                    metadata_map[pmid] = []
            continue

        for doc in results:
            pmid = str(doc.get("pmid") or doc.get("id") or "")
            if pmid in metadata_map:
                metadata_map[pmid] = [doc]

        missing = [pmid for pmid in batch if not metadata_map[pmid]]
        if missing:
            logger.debug(
                "metadata: batch returned no record for %d PMIDs",
                len(missing))

    return metadata_map


async def get_metadata_from_europepmc(europepmc_lock, pmid: str = None, pmcid: str = None):
    """
    Retrieve article metadata from Europe PMC using pmid or pmcid.
    """
    if pmid is not None:
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:{pmid}%20AND%20SRC:MED&format=json"
    elif pmcid is not None:
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:{pmcid}&format=json"
    else:
        logger.error("metadata: at least one of PMID and PMCID is required")
        return ""

    for attempt in range(len(EUROPEPMC_RETRY_DELAYS) + 1):
        try:
            async with europepmc_lock:
                r = await asyncio.to_thread(
                    requests.get, url, timeout=(5, 10))
                await asyncio.sleep(0.1)
        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError):
            if attempt == len(EUROPEPMC_RETRY_DELAYS):
                raise
            await asyncio.sleep(EUROPEPMC_RETRY_DELAYS[attempt])
            continue

        if r.status_code == 200:
            return r.json()['resultList']['result']

        if r.status_code == 429 or 500 <= r.status_code < 600:
            if attempt == len(EUROPEPMC_RETRY_DELAYS):
                return ""
            await asyncio.sleep(EUROPEPMC_RETRY_DELAYS[attempt])
            continue

        return ""


def format_apa_from_europepmc(json_data):
    """
    Format an APA 7th edition reference from Europe PMC JSON data.
    Assumes one article in resultList.
    """
    result = json_data[0]

    # Authors (convert from "Vong KI, Leung CK, ..." → "Vong, K. I., & Leung, C. K., ...")
    # Handles surname prefixes correctly: "De Simone G" → "De Simone, G."
    authors = result.get("authorString", "")
    authors_split = [a.strip().rstrip(".") for a in authors.split(",")]
    author_fmt = []
    for a in authors_split:
        parts = a.split()
        if len(parts) > 1:
            last, initials_parts = _extract_last_name(parts)
            # Flatten initials: split multi-character initials into individual characters
            flat_initials = [char for part in initials_parts for char in part]
            initials = ". ".join(flat_initials) + "."
            author_fmt.append(f"{last}, {initials}")
        else:
            author_fmt.append(parts[0])
    # Add ampersand before last author if there are 2+ authors
    # Truncate to first 19 authors + ellipsis + last author if more than 20 authors
    if len(author_fmt) > 20:
        authors_str = ", ".join(author_fmt[:19]) + ", … " + author_fmt[-1]
    elif len(author_fmt) > 1:
        authors_str = ", ".join(author_fmt[:-1]) + ", & " + author_fmt[-1]
    elif len(author_fmt) == 1:
        authors_str = author_fmt[0]
    else:
        authors_str = ""

    # Remove trailing periods from authors_str to prevent double periods (handles multiple periods)
    # authors_str = re.sub(r'\.+$', '', authors_str)

    year = result.get("pubYear", "")
    title = result.get("title", "")
    # Remove trailing period from title to prevent double periods
    title = title.rstrip(".") if title else title
    journal = result.get("journalTitle", "")
    volume = result.get("journalVolume", "")
    issue = result.get("issue", "")
    pages = result.get("pageInfo", "")
    doi = result.get("doi", "")
    pmid = result.get("pmid", "")

    # Format issue number if available
    issue_str = f"({issue})" if issue else ""

    # Prefer the DOI, but fall back to a PubMed link when no DOI exists.
    locator = ""
    if doi:
        locator = f"https://doi.org/{doi}"
    elif pmid:
        locator = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

    # Build APA citation with period after title and a conditional locator.
    # Volume and issue are italicized together (Option B)
    apa_ref = f"{authors_str} ({year}). {title}. <i>{journal}</i>, <i>{volume}{issue_str}</i>, {pages}."
    if locator:
        apa_ref += f" {locator}"

    return apa_ref
