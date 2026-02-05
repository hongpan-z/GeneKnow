import asyncio
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.europepmc import get_metadata_from_europepmc, format_apa_from_europepmc

async def test_get_metadata_from_europepmc():
    """Test get_metadata_from_europepmc with PMID 39271753."""
    europepmc_lock = asyncio.Lock()

    # Test with PMID 39271753
    pmid = "23583981"
    result = await get_metadata_from_europepmc(europepmc_lock, pmid=pmid)

    # Assertions
    assert result != "", "Result should not be empty"
    assert isinstance(result, list), "Result should be a list"
    assert len(result) > 0, "Result list should not be empty"

    # Check first result has expected fields
    first_result = result[0]
    assert "id" in first_result or "pmid" in first_result, "Result should have id or pmid field"
    assert "title" in first_result, "Result should have title field"

    # Print the full result for inspection
    print("\n" + "="*60)
    print(f"Europe PMC Metadata for PMID {pmid}:")
    print("="*60)
    import json
    print(json.dumps(result, indent=2))
    print("="*60 + "\n")

    return result


async def test_format_apa_from_europepmc(metadata):
    """Test format_apa_from_europepmc with the metadata from Europe PMC."""
    print("="*60)
    print("APA 7th Edition Citation:")
    print("="*60)

    # Format the APA citation
    apa_citation = format_apa_from_europepmc(metadata)

    # Print the APA citation
    print(apa_citation)
    print("="*60 + "\n")

    # Basic assertions
    assert apa_citation, "APA citation should not be empty"
    assert "(" in apa_citation and ")" in apa_citation, "APA citation should have year in parentheses"
    assert "." in apa_citation, "APA citation should have periods"

    return apa_citation


async def main():
    """Run all tests."""
    # Test 1: Get metadata from Europe PMC
    print("\n" + "#"*60)
    print("# TEST 1: get_metadata_from_europepmc()")
    print("#"*60)
    metadata = await test_get_metadata_from_europepmc()
    print("\nTest 1 completed successfully!")
    print(f"Number of results: {len(metadata)}")
    if metadata:
        print(f"First result title: {metadata[0].get('title', 'N/A')}")

    # Test 2: Format APA citation
    print("\n" + "#"*60)
    print("# TEST 2: format_apa_from_europepmc()")
    print("#"*60)
    apa_citation = await test_format_apa_from_europepmc(metadata)
    print("\nTest 2 completed successfully!")

    return metadata, apa_citation


if __name__ == "__main__":
    # Run all tests
    metadata, apa_citation = asyncio.run(main())
