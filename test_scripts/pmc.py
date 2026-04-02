#!/usr/bin/env python3
"""
PMC Article XML Downloader

Downloads the latest version of a paper's XML from PMC Open Access via HTTPS.
Can be used as a module or from the command line.

Example usage:
    python pmc_downloader.py PMC12855588
    
As a module:
    from pmc_downloader import download_pmc_xml
    xml_content = download_pmc_xml("PMC12855588")
"""

import sys
import re
import requests
from typing import Optional


class PMCDownloadError(Exception):
    """Base exception for PMC download errors."""
    pass


class InvalidPMCIDError(PMCDownloadError):
    """Raised when PMCID format is invalid."""
    pass


class ArticleNotFoundError(PMCDownloadError):
    """Raised when article is not found on PMC."""
    pass


class DownloadError(PMCDownloadError):
    """Raised when download fails due to network or server error."""
    pass


def validate_pmcid(pmcid: str) -> str:
    """
    Validate PMCID format.
    
    Args:
        pmcid: The PMCID to validate (e.g., "PMC12855588")
        
    Returns:
        The validated PMCID string
        
    Raises:
        InvalidPMCIDError: If PMCID format is invalid
    """
    if not isinstance(pmcid, str):
        raise InvalidPMCIDError(f"PMCID must be a string, got {type(pmcid).__name__}")
    
    pmcid = pmcid.strip()
    
    if not pmcid.startswith("PMC"):
        raise InvalidPMCIDError(f"PMCID must start with 'PMC', got: {pmcid}")
    
    # Check format: PMC followed by digits
    if not re.match(r'^PMC\d+$', pmcid):
        raise InvalidPMCIDError(f"Invalid PMCID format. Expected 'PMC' followed by digits, got: {pmcid}")
    
    return pmcid


def get_latest_version(pmcid: str, timeout: int = 10) -> int:
    """
    Discover the latest available version for a PMCID by checking sequentially.
    
    Args:
        pmcid: Validated PMCID (e.g., "PMC12855588")
        timeout: HTTP timeout in seconds
        
    Returns:
        The latest version number (1, 2, 3, etc.)
        
    Raises:
        ArticleNotFoundError: If no versions exist for this PMCID
        DownloadError: If network or server error occurs
    """
    base_url = "https://pmc-oa-opendata.s3.amazonaws.com"
    
    version = 1
    latest_found = None
    
    while True:
        url = f"{base_url}/{pmcid}.{version}/{pmcid}.{version}.xml"
        
        try:
            response = requests.head(url, timeout=timeout, allow_redirects=True)
            
            if response.status_code == 200:
                # Version exists, continue checking
                latest_found = version
                version += 1
            elif response.status_code == 404:
                # Version doesn't exist
                if latest_found is None and version == 1:
                    # No versions found at all
                    raise ArticleNotFoundError(
                        f"Article {pmcid} not found in PMC Open Access dataset"
                    )
                else:
                    # We've found all available versions
                    break
            else:
                # Other HTTP error
                raise DownloadError(
                    f"HTTP {response.status_code} error checking version {version} for {pmcid}"
                )
                
        except requests.exceptions.Timeout:
            raise DownloadError(f"Timeout ({timeout}s) checking version {version} for {pmcid}")
        except requests.exceptions.ConnectionError as e:
            raise DownloadError(f"Connection error checking version {version} for {pmcid}: {e}")
        except requests.exceptions.RequestException as e:
            raise DownloadError(f"Request error checking version {version} for {pmcid}: {e}")
    
    return latest_found


def download_pmc_xml(pmcid: str, timeout: int = 10) -> str:
    """
    Download the latest version of a paper's XML from PMC Open Access.
    
    Args:
        pmcid: The PMCID (e.g., "PMC12855588"). Must start with "PMC".
        timeout: HTTP timeout in seconds (default: 10)
        
    Returns:
        Raw XML content as a string
        
    Raises:
        InvalidPMCIDError: If PMCID format is invalid
        ArticleNotFoundError: If article not found on PMC
        DownloadError: If download fails due to network/server error
        
    Example:
        >>> xml_content = download_pmc_xml("PMC12855588")
        >>> print(xml_content[:100])  # Print first 100 characters
    """
    # Validate PMCID
    validated_pmcid = validate_pmcid(pmcid)
    
    # Discover latest version
    latest_version = get_latest_version(validated_pmcid, timeout)
    
    # Construct download URL
    base_url = "https://pmc-oa-opendata.s3.amazonaws.com"
    download_url = f"{base_url}/{validated_pmcid}.{latest_version}/{validated_pmcid}.{latest_version}.xml"
    
    # Download XML
    try:
        response = requests.get(download_url, timeout=timeout)
        response.raise_for_status()
        return response.text
        
    except requests.exceptions.Timeout:
        raise DownloadError(f"Timeout ({timeout}s) downloading {validated_pmcid} version {latest_version}")
    except requests.exceptions.HTTPError as e:
        raise DownloadError(f"HTTP error downloading {validated_pmcid}: {e}")
    except requests.exceptions.ConnectionError as e:
        raise DownloadError(f"Connection error downloading {validated_pmcid}: {e}")
    except requests.exceptions.RequestException as e:
        raise DownloadError(f"Download failed for {validated_pmcid}: {e}")


def main():
    """Command-line interface for downloading PMC XML."""
    if len(sys.argv) != 2:
        print("Usage: python pmc_downloader.py <PMCID>", file=sys.stderr)
        print("Example: python pmc_downloader.py PMC12855588", file=sys.stderr)
        sys.exit(1)
    
    pmcid = sys.argv[1]
    
    try:
        xml_content = download_pmc_xml(pmcid)
        print(xml_content)
    except InvalidPMCIDError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ArticleNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except DownloadError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
