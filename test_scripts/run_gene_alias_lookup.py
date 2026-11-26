"""Look up NCBI gene aliases for a gene list and save the results as CSV."""

import asyncio
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geneknow.services.gene_lookup import get_gene_aliases

INPUT = Path(r"C:\projects_update\RAG_project\GBM_case_study\GBM_118_signature_DEG.txt")
OUTPUT = Path(r"C:\projects_update\RAG_project\GBM_case_study\GBM_118_gene_aliases_max2.csv")
MAX_ALIASES = 2
SPECIES = "human"


def read_genes(path: Path) -> list[str]:
    genes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            gene = line.strip()
            if gene:
                genes.append(gene)
    return genes


async def fetch_aliases(lock, gene, attempts: int = 4):
    """Retry transient NCBI errors with a short backoff."""
    for attempt in range(attempts):
        try:
            return await get_gene_aliases(
                lock, gene, SPECIES, MAX_ALIASES, return_dropped=True)
        except Exception as e:
            if attempt == attempts - 1:
                raise
            await asyncio.sleep(1.5 * (attempt + 1))


async def main() -> None:
    genes = read_genes(INPUT)
    lock = asyncio.Lock()
    rows = []

    for i, gene in enumerate(genes, 1):
        try:
            aliases, dropped = await fetch_aliases(lock, gene)
            note = ""
        except Exception as e:  # keep going if a single lookup fails
            aliases, dropped = [], []
            note = f"{type(e).__name__}: {e}"

        rows.append({
            "Gene": gene,
            "Alias_Count": len(aliases),
            "Aliases": "; ".join(aliases),
            "Dropped_Aliases": "; ".join(dropped),
            "Note": note,
        })
        suffix = f"  dropped={dropped}" if dropped else ""
        suffix += f"  ({note})" if note else ""
        print(f"[{i}/{len(genes)}] {gene}: {aliases}{suffix}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Gene", "Alias_Count", "Aliases",
                           "Dropped_Aliases", "Note"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    asyncio.run(main())
