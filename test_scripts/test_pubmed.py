import asyncio
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.pubmed import search_pubmed


async def test_search_pubmed():
    """Test search_pubmed with PAK3 pancreatic cancer query."""
    pubmed_lock = asyncio.Lock()
    europepmc_lock = asyncio.Lock()
    
    # Test query for PAK3 and pancreatic cancer
    query = "(PAK3) AND ((pancreatic cancer) OR (PDAC) OR (Pancreatic ductal adenocarcinoma) OR (Pancreatic adenocarcinoma))"
    
    print("\n" + "#"*60)
    print("# TEST: search_pubmed()")
    print("#"*60)
    print(f"\nQuery: {query}\n")
    
    # Call the search function
    result = await search_pubmed(
        query=query,
        pubmed_lock=pubmed_lock,
        europepmc_lock=europepmc_lock,
        max_results=20
    )
    
    # Assertions
    assert result is not None, "Result should not be None"
    assert isinstance(result, list), "Result should be a list"
    
    print(f"Number of results found: {len(result)}")
    print("\n" + "="*60)
    print("Full Results:")
    print("="*60)
    print(json.dumps(result, indent=2))
    print("="*60 + "\n")
    
    # If results exist, check their structure
    if result:
        for i, paper in enumerate(result):
            assert isinstance(paper, dict), f"Result {i} should be a dictionary"
            assert "pmid" in paper, f"Result {i} should have 'pmid' field"
            assert "pmcid" in paper, f"Result {i} should have 'pmcid' field"
            assert "title" in paper, f"Result {i} should have 'title' field"
            
            print(f"\nPaper {i+1}:")
            print(f"  PMID: {paper.get('pmid', 'N/A')}")
            print(f"  PMCID: {paper.get('pmcid', 'N/A')}")
            print(f"  Title: {paper.get('title', 'N/A')}")
    else:
        print("No results found for this query.")
    
    return result


async def main():
    """Run the test."""
    try:
        result = await test_search_pubmed()
        print("\n" + "#"*60)
        print("# TEST PASSED: search_pubmed()")
        print("#"*60)
        print(f"\nTotal papers found: {len(result)}")
        return result
    except AssertionError as e:
        print(f"\n" + "#"*60)
        print("# TEST FAILED: search_pubmed()")
        print("#"*60)
        print(f"Assertion error: {e}")
        raise
    except Exception as e:
        print(f"\n" + "#"*60)
        print("# TEST ERROR: search_pubmed()")
        print("#"*60)
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    # Run the test
    result = asyncio.run(main())
