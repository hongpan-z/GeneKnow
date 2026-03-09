"""
Unit test for extract_paragraphs_from_xml with PMC12109222 and PMC8123787

This test:
1. Fetches full text XML for both PMCIDs from Europe PMC
2. Extracts paragraphs using extract_paragraphs_from_xml()
3. Lists total number of paragraphs extracted, top two, and bottom two
"""

import asyncio
import sys
sys.path.insert(0, '/mnt/d/projects/RAG_project/GeneKnow')

from geneknow.api.europepmc import get_fulltext_from_europepmc
from geneknow.processing.text import extract_paragraphs_from_xml


class DummyLock:
    """Dummy async lock for testing"""
    async def __aenter__(self):
        return self
    async def __aexit__(self, *args):
        pass


async def test_pmcid(pmcid: str, europepmc_lock):
    """Test paragraph extraction for a single PMCID"""
    print(f"\n{'='*80}")
    print(f"TESTING PMCID: {pmcid}")
    print('='*80)
    
    # Get full text XML
    result = await get_fulltext_from_europepmc(pmcid, europepmc_lock)
    xml_text = result["xml_text"]
    note = result["note"]
    
    if note:
        print(f"Note: {note}")
    
    if not xml_text or xml_text.startswith("No full text") or xml_text.startswith("Request full text failed"):
        print(f"Failed to retrieve XML: {xml_text}")
        return None
    
    print(f"XML retrieved: {len(xml_text)} characters")
    
    # Extract paragraphs
    paragraphs = extract_paragraphs_from_xml(xml_text)
    
    # Display results
    print(f"\nTotal paragraphs extracted: {len(paragraphs)}")
    
    if len(paragraphs) >= 2:
        print("\n" + "-"*80)
        print("TOP TWO PARAGRAPHS:")
        print("-"*80)
        for i, para in enumerate(paragraphs[:2], 1):
            word_count = len(para.split())
            print(f"\n[Paragraph {i}] ({word_count} words)")
            print(para[:500] + "..." if len(para) > 500 else para)
    
    if len(paragraphs) >= 4:
        print("\n" + "-"*80)
        print("BOTTOM TWO PARAGRAPHS:")
        print("-"*80)
        for i, para in enumerate(paragraphs[-2:], len(paragraphs) - 1):
            word_count = len(para.split())
            print(f"\n[Paragraph {i}] ({word_count} words)")
            print(para[:500] + "..." if len(para) > 500 else para)
    elif len(paragraphs) > 2:
        print("\n" + "-"*80)
        print("REMAINING PARAGRAPHS:")
        print("-"*80)
        for i, para in enumerate(paragraphs[2:], 3):
            word_count = len(para.split())
            print(f"\n[Paragraph {i}] ({word_count} words)")
            print(para[:500] + "..." if len(para) > 500 else para)
    
    return len(paragraphs)


async def main():
    """Run tests for both PMCIDs"""
    europepmc_lock = DummyLock()
    
    # Test PMCIDs
    pmcids = ["PMC7824777", "PMC12639169"]
    results = {}
    
    for pmcid in pmcids:
        count = await test_pmcid(pmcid, europepmc_lock)
        results[pmcid] = count
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    for pmcid, count in results.items():
        if count is not None:
            print(f"{pmcid}: {count} paragraphs extracted")
        else:
            print(f"{pmcid}: FAILED")
    print("="*80)


if __name__ == "__main__":
    asyncio.run(main())
