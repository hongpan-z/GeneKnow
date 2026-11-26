import requests
from typing import Iterable, Optional, Dict, Any, List
import asyncio

from geneknow.core.config import CONFIG
from geneknow.core.logging import get_logger

logger = get_logger(__name__)

BASE = "https://api.ncbi.nlm.nih.gov/datasets/v2"


async def get_gene_metadata_by_symbol(
    ncbi_lock,
    symbols: Iterable[str],
    taxon: str = "human",            # you can also use NCBI taxid like "9606"
    api_key: Optional[str] = None,
    timeout: int = 30
) -> Dict[str, Any]:
    """
    Fetch NCBI Datasets v2 'gene dataset report' JSON for one or more symbols.
    Returns the raw JSON payload (a dict) from the API.
    """
    # Symbols are comma-separated in the path
    symbol_str = ",".join(s.strip() for s in symbols if s and s.strip())
    if not symbol_str:
        raise ValueError("No valid gene symbols provided.")

    url = f"{BASE}/gene/symbol/{symbol_str}/taxon/{taxon}/dataset_report"
    headers = {"Accept": "application/json"}
    params = {}
    if api_key:
        # You can also send it as a header: headers["api-key"] = api_key
        params["api_key"] = api_key

    async with ncbi_lock:
        try:
            r = await asyncio.to_thread(
                requests.get, url,
                headers=headers, params=params, timeout=timeout)
            await asyncio.sleep(0.1)
        except requests.exceptions.RequestException as exc:
            logger.warning(
                "alias: NCBI lookup failed for %s: %s; skipping alias expansion",
                symbol_str, exc)
            await asyncio.sleep(0.1)
            return (None)
        except Exception:
            logger.exception(
                "alias: NCBI lookup failed for %s; skipping alias expansion",
                symbol_str)
            await asyncio.sleep(0.1)
            return (None)
    # Helpful error raise with API message
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        msg = ""
        try:
            msg = r.json().get("error", "")
        except Exception:
            pass
        raise RuntimeError(
            f"NCBI API error {r.status_code}: {msg or r.text}") from e

    return r.json()


def flatten_basic_fields(report_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Flatten a few commonly used fields from the dataset report:
    - symbol, geneId, description, synonyms, ensemblGeneIds, commonName
    - one representative genomic location (assembly name + chr:start-end:strand) if present
    Returns a list of rows (one per gene record).
    """
    rows = []
    # Newer dataset_report responses are typically shaped with a top-level "reports" list
    # where each entry contains the gene metadata according to the "Gene report" schema.
    # (See NCBI's Gene report schema docs.)
    reports = report_json.get("reports") or report_json.get("genes") or []
    for rec in reports:
        # Some responses put the main descriptor directly; others nest under "gene"
        gene = rec.get("gene") or rec

        symbol = gene.get("symbol")
        gene_id = gene.get("geneId")
        desc = gene.get("description")
        synonyms = ";".join(gene.get("synonyms", [])) if isinstance(
            gene.get("synonyms"), list) else ""
        ensembl_ids = ";".join(gene.get("ensemblGeneIds", [])) if isinstance(
            gene.get("ensemblGeneIds"), list) else ""
        common_name = gene.get("commonName")

        # Try to pull a representative genomic location from the first annotation block
        locus_str = ""
        ann = (gene.get("annotations") or [])[:1]
        if ann and isinstance(ann, list):
            ann0 = ann[0]
            asm = ann0.get("assemblyName")
            glocs = (ann0.get("genomicLocations") or [])[:1]
            if glocs:
                g0 = glocs[0]
                chrom = g0.get("sequenceName")
                rng = g0.get("genomicRange") or {}
                begin = rng.get("begin")
                end = rng.get("end")
                strand = rng.get("orientation")
                locus_parts = [p for p in [
                    asm, chrom, begin, end, strand] if p]
                if locus_parts:
                    # e.g., "GRCh38.p14|19|58345183-58353492|-"
                    locus_str = f"{asm}|{chrom}|{begin}-{end}|{strand}"

        rows.append({
            "symbol": symbol,
            "gene_id": gene_id,
            "description": desc,
            "synonyms": synonyms,
            "ensembl_gene_ids": ensembl_ids,
            "common_name": common_name,
            "locus": locus_str
        })
    return rows


# species: you can also use NCBI taxid like "9606"
async def get_gene_aliases(ncbi_lock, query_gene: str, species: str = "human",
                           max_aliases: int = CONFIG.DEFAULT_MAX_GENE_ALIASES,
                           min_pure_alpha_len: int = CONFIG.ALIAS_MIN_PURE_ALPHA_LEN,
                           return_dropped: bool = False) -> List[str] | tuple[List[str], List[str]]:
    # test example: IL21
    data = await get_gene_metadata_by_symbol(
        ncbi_lock, [query_gene], taxon=species, api_key=None)

    # Extract alias
    rows = flatten_basic_fields(data)
    # If there returned multiple rows, extract the matched one
    if len(rows) > 1:
        rows = [x for x in rows if x.get("symbol") == query_gene]

    if len(rows) != 1 or max_aliases <= 0:
        # 1) no exact matched gene, 2) no alias requested
        return ([], []) if return_dropped else []

    official_symbol = rows[0].get("symbol")
    synonyms = rows[0].get("synonyms").split(";")

    # Keep the official NCBI symbol first; it is exempt from filtering. If it
    # equals the query, it is already passed downstream as the primary gene
    # name, so it is skipped to avoid duplication.
    aliases = []
    dropped = []
    seen = set()
    if official_symbol and official_symbol != query_gene:
        aliases.append(official_symbol)
        seen.add(official_symbol.casefold())

    for name in synonyms:
        name = name.strip()
        key = name.casefold()
        if not name or key == query_gene.casefold() or key in seen:
            continue
        # Short pure-alphabetic aliases (e.g. AN, AT, CO, GS) match ordinary
        # words during retrieval and are too ambiguous to be useful.
        if name.isalpha() and len(name) < min_pure_alpha_len:
            dropped.append(name)
            continue
        aliases.append(name)
        seen.add(key)
        if len(aliases) >= max_aliases:
            break

    return (aliases, dropped) if return_dropped else aliases


if __name__ == "__main__":
    # Example: fetch TP53 and BRCA1 for human
    query_gene = "IL-21"
    data = get_gene_metadata_by_symbol(
        [query_gene], taxon="human", api_key=None)  # test example: IL21
    # Peek at raw keys
    print(data.keys())

    # Extract alias
    rows = flatten_basic_fields(data)
    # If there returned multiple rows, extract the matched one
    if len(rows) > 1:
        rows = [x for x in rows if x.get("symbol") == query_gene]

    if len(rows) == 1:
        all_aliases = [rows[0].get("symbol")] + \
            rows[0].get("synonyms").split(";")
        if query_gene in all_aliases:
            all_aliases.remove(query_gene)
    elif len(rows) == 0:
        all_aliases = []
    # if len(all_alis) == 0, 1) no exact matched gene 2) no alias
