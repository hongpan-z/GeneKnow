#!/usr/bin/env python3
"""
Test script for download_pmc_xml() function.

Usage:
    python test_pmc_xml.py [PMCID]
    
If no PMCID is provided, defaults to PMC6661172.
"""

import asyncio
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geneknow.api.pmc import download_pmc_xml


async def test_download_pmc_xml(pmcid: str = "PMC6661172"):
    """Test download_pmc_xml with the specified PMCID."""
    pmc_lock = asyncio.Lock()
    
    print("\n" + "#"*60)
    print("# TEST: download_pmc_xml()")
    print("#"*60)
    print(f"\nPMCID: {pmcid}\n")
    
    # Call the download function
    result = await download_pmc_xml(
        pmcid=pmcid,
        pmc_lock=pmc_lock,
        timeout=10
    )
    
    # Assertions
    assert result is not None, "Result should not be None"
    assert isinstance(result, dict), "Result should be a dictionary"
    assert "xml_text" in result, "Result should have 'xml_text' field"
    assert "note" in result, "Result should have 'note' field"
    
    # Display results
    print("="*60)
    print("Result Summary:")
    print("="*60)
    
    if result["note"]:
        print(f"Note/Error: {result['note']}")
        print("\n" + "="*60)
        print("XML Content (Error message):")
        print("="*60)
        print(result["xml_text"])
    else:
        print("Status: SUCCESS")
        print(f"Note: {result['note']}")
        print("\n" + "="*60)
        print("XML Content (first 1000 characters):")
        print("="*60)
        xml_preview = result["xml_text"][:1000]
        print(xml_preview)
        if len(result["xml_text"]) > 1000:
            print(f"\n... [truncated - total length: {len(result['xml_text'])} characters]")
    
    print("="*60 + "\n")
    
    return result


async def main():
    """Run the test with optional PMCID from command line."""
    # Get PMCID from command line or use default
    pmcid = sys.argv[1] if len(sys.argv) > 1 else "PMC6661172"
    
    try:
        result = await test_download_pmc_xml(pmcid)
        
        # Check if successful
        if result["note"]:
            print("\n" + "#"*60)
            print("# TEST FAILED: download_pmc_xml()")
            print("#"*60)
            print(f"Error note: {result['note']}")
            return 1
        else:
            print("\n" + "#"*60)
            print("# TEST PASSED: download_pmc_xml()")
            print("#"*60)
            print(f"XML content length: {len(result['xml_text'])} characters")
            return 0
            
    except AssertionError as e:
        print(f"\n" + "#"*60)
        print("# TEST FAILED: download_pmc_xml()")
        print("#"*60)
        print(f"Assertion error: {e}")
        raise
    except Exception as e:
        print(f"\n" + "#"*60)
        print("# TEST ERROR: download_pmc_xml()")
        print("#"*60)
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    # Run the test
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
