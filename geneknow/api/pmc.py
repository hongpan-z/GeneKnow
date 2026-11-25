#!/usr/bin/env python3
"""
PMC Article XML Downloader

Downloads the latest version of a paper's XML from PMC Open Access via HTTPS.
Can be used as a module or from the command line.

Example usage:
    python pmc.py PMC12855588
    
As a module:
    from geneknow.api.pmc import download_pmc_xml
    import asyncio
    pmc_lock = asyncio.Lock()
    result = await download_pmc_xml("PMC12855588", pmc_lock)
    xml_content = result["xml_text"]
"""

import sys
import re
import requests
import asyncio

from geneknow.core.http import (
    FULLTEXT_RETRY_DELAYS, get_with_retries, head_with_retries,
)


def validate_pmcid(pmcid: str) -> str:
    """
    Validate PMCID format.

    Args:
        pmcid: The PMCID to validate (e.g., "PMC12855588")

    Returns:
        The validated PMCID string

    Raises:
        ValueError: If PMCID format is invalid
    """
    if not isinstance(pmcid, str):
        raise ValueError(f"PMCID must be a string, got {type(pmcid).__name__}")

    pmcid = pmcid.strip()

    if not pmcid.startswith("PMC"):
        raise ValueError(f"PMCID must start with 'PMC', got: {pmcid}")

    # Check format: PMC followed by digits
    if not re.match(r'^PMC\d+$', pmcid):
        raise ValueError(
            f"Invalid PMCID format. Expected 'PMC' followed by digits, got: {pmcid}")

    return pmcid


async def get_latest_version(pmcid: str, pmc_lock, timeout: int = 10) -> int:
    """
    Discover the latest available version for a PMCID by checking sequentially.

    Args:
        pmcid: Validated PMCID (e.g., "PMC12855588")
        pmc_lock: Async lock for concurrency control
        timeout: HTTP timeout in seconds

    Returns:
        The latest version number (1, 2, 3, etc.)

    Raises:
        Exception: If no versions exist for this PMCID or network error occurs
    """
    base_url = "https://pmc-oa-opendata.s3.amazonaws.com"

    version = 1
    latest_found = None

    while True:
        url = f"{base_url}/{pmcid}.{version}/{pmcid}.{version}.xml"

        try:
            response = await head_with_retries(
                url,
                lock=pmc_lock,
                delays=FULLTEXT_RETRY_DELAYS,
                label=f"PMC version {pmcid}.{version}",
                timeout=timeout,
                allow_redirects=True,
            )
            await asyncio.sleep(0.05)

            if response.status_code == 200:
                # Version exists, continue checking
                latest_found = version
                version += 1
            elif response.status_code == 404:
                # Version doesn't exist
                if latest_found is None and version == 1:
                    # No versions found at all
                    raise Exception(
                        f"Article {pmcid} not found in PMC Open Access dataset"
                    )
                else:
                    # We've found all available versions
                    break
            else:
                # Other HTTP error
                if latest_found is not None:
                    return latest_found
                raise Exception(
                    f"HTTP {response.status_code} error checking version {version} for {pmcid}"
                )

        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.RequestException) as e:
            if latest_found is not None:
                return latest_found
            raise Exception(
                f"Error checking version {version} for {pmcid}: {e}")

    return latest_found


async def download_pmc_xml(pmcid: str, pmc_lock, timeout: int = 10) -> dict:
    """
    Download the latest version of a paper's XML from PMC Open Access.

    Args:
        pmcid: The PMCID (e.g., "PMC12855588"). Must start with "PMC".
        pmc_lock: Async lock for concurrency control
        timeout: HTTP timeout in seconds (default: 10)

    Returns:
        Dict with keys:
            - "xml_text": The XML content or error message
            - "note": Empty string on success, error message on failure

    Example:
        >>> pmc_lock = asyncio.Lock()
        >>> result = await download_pmc_xml("PMC12855588", pmc_lock)
        >>> print(result["xml_text"][:100])  # Print first 100 characters
    """
    # Validate PMCID
    validated_pmcid = validate_pmcid(pmcid)

    # Discover latest version
    try:
        latest_version = await get_latest_version(validated_pmcid, pmc_lock, timeout)
    except Exception as e:
        error_msg = f"Request full text failed for {validated_pmcid}:{e}"
        return {"xml_text": error_msg, "note": error_msg + "\n"}

    # Construct download URL
    base_url = "https://pmc-oa-opendata.s3.amazonaws.com"
    download_url = f"{base_url}/{validated_pmcid}.{latest_version}/{validated_pmcid}.{latest_version}.xml"

    # Download XML
    try:
        response = await get_with_retries(
            download_url,
            lock=pmc_lock,
            delays=FULLTEXT_RETRY_DELAYS,
            label=f"PMC full text {validated_pmcid}",
            timeout=timeout,
        )
        await asyncio.sleep(0.05)

        if response.status_code == 200 and response.text.strip():
            return {"xml_text": response.text, "note": ""}
        else:
            return {
                "xml_text": f"No full text available for {validated_pmcid}.",
                "note": f"No full text available for {validated_pmcid}.\n"
            }

    except requests.exceptions.RequestException as e:
        error_msg = f"Request full text failed for {validated_pmcid}:{e}"
        return {"xml_text": error_msg, "note": error_msg + "\n"}


def main():
    """Command-line interface for downloading PMC XML."""
    if len(sys.argv) != 2:
        print("Usage: python pmc.py <PMCID>", file=sys.stderr)
        print("Example: python pmc.py PMC12855588", file=sys.stderr)
        sys.exit(1)

    pmcid = sys.argv[1]

    # Create a lock for CLI usage
    pmc_lock = asyncio.Lock()

    try:
        result = asyncio.run(download_pmc_xml(pmcid, pmc_lock))

        if result["note"]:
            print(f"Error: {result['note']}", file=sys.stderr)
            sys.exit(1)

        print(result["xml_text"])

    except Exception as e:
        # Catch validation and version discovery errors
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
